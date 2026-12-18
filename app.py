# -*- coding: utf-8 -*-
"""
INTERFACE WEB (Flask) : point d'entrée de la pipeline. Lancement : python app.py
================================================================================
Ouvre http://127.0.0.1:5000/LBIRE2234 (templates/index.html, static/script.js, static/style.css).

- /stocker  : enregistre la vidéo et ses réglages dans la liste d'attente ; la vidéo, le CSV GPS
              et le profil de gabarit sont copiés dans videos_stockees/. Le CSV GPS est vérifié
              tout de suite (utils.lire_gps_csv) : un fichier qui n'est pas un GPS est refusé.
- /analyser : pour chaque vidéo de la liste, la convertit à la résolution choisie (<nom>_proc.mp4),
              écrit les réglages dans donnees.json puis exécute main.main() dans un fil séparé.
- /statut   : avancement, lien vers le dernier rapport.
- /resultats, /tuiles_osm, /frontiere : servent les rapports, les fonds de carte et la frontière
              du pays (mis en cache dans tuiles_cache/).

main.py est importé une seule fois : relancer app.py après toute modification du code.
"""

import csv
import json
import os
import re
import threading
import traceback
import unicodedata
import urllib.request
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

import config
import main as pipeline_main
from utils import lire_gps_csv, resume_gps

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
FICHIER_DONNEES = BASE_DIR / "donnees.json"

DOSSIER_STOCKAGE = BASE_DIR / "videos_stockees"
DOSSIER_STOCKAGE.mkdir(parents=True, exist_ok=True)

DOSSIER_CACHE_TUILES = BASE_DIR / "tuiles_cache"
DOSSIER_CACHE_TUILES.mkdir(parents=True, exist_ok=True)

_LOCK_RUN = threading.Lock()
videos_enregistrees = []
dossier_sortie_choisi = str(getattr(pipeline_main, "RESULTATS", BASE_DIR / "resultats_main").resolve())

etat_analyse = {
    "en_cours": False,
    "message": "En attente",
    "dernier_rapport": None,
    "dernier_rapport_url": None,
    "dossier_output": dossier_sortie_choisi,
}


# =============================================================================
# 1. LECTURE DU CSV DES STANDARDS FERROVIAIRES (+ BELGIQUE)
# =============================================================================
def charger_standards_ferroviaires():
    chemin_csv = BASE_DIR / "standard_ferroviaire_Afrique.csv"
    standards_par_iso3 = {
        "BEL": ["Standard gauge (1435 mm)", "Metric / Tramway (1000 mm)"],
    }
    if not chemin_csv.exists():
        return standards_par_iso3

    with open(chemin_csv, mode="r", encoding="utf-8-sig") as f:
        sep = ";" if ";" in f.readline() else ","
        f.seek(0)
        lecteur = csv.reader(f, delimiter=sep)
        next(lecteur, None)
        for ligne in lecteur:
            if len(ligne) >= 4:
                iso3 = ligne[1].strip().upper()
                nb = int(ligne[3].strip()) if ligne[3].strip().isdigit() else 0
                standards = []
                for i in range(nb):
                    if len(ligne) > 5 + i * 2:
                        mm, typ = ligne[4 + i * 2].strip(), ligne[5 + i * 2].strip()
                        if mm and typ:
                            standards.append(f"{typ} ({mm} mm)")
                standards_par_iso3[iso3] = standards

    if "BEL" not in standards_par_iso3:
        standards_par_iso3["BEL"] = ["Standard gauge (1435 mm)", "Metric / Tramway (1000 mm)"]
    return standards_par_iso3


STANDARDS_AFRIQUE = charger_standards_ferroviaires()


# =============================================================================
# 2. CONVERSION DES PARAMÈTRES WEB -> donnees.json -> main.py
# =============================================================================
def _extraire_ecartement_mm(standard_str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", str(standard_str or ""))
    return float(m.group(1)) if m else 1435.0


def _parse_bool(val, defaut=True):
    if val is None:
        return defaut
    return str(val).strip().lower() in ("1", "true", "on", "yes")


def _parse_float(val, defaut):
    try:
        if val is None or str(val).strip() == "":
            return defaut
        return float(val)
    except (ValueError, TypeError):
        return defaut


def _parse_liste_json(val):
    if not val:
        return []
    try:
        data = json.loads(val)
        return data if isinstance(data, list) else []
    except Exception:
        return [x.strip() for x in str(val).split(",") if x.strip()]


def _preparer_video_redimensionnee(chemin_src, chemin_dst, res_str):
    if not res_str or "original" in str(res_str).lower():
        return str(chemin_src)
    m = re.search(r"(\d+)\s*x\s*(\d+)", str(res_str))
    if not m:
        return str(chemin_src)
    target_w, target_h = int(m.group(1)), int(m.group(2))

    cap = cv2.VideoCapture(str(chemin_src))
    if not cap.isOpened():
        return str(chemin_src)
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if (w_orig, h_orig) == (target_w, target_h):
        cap.release()
        return str(chemin_src)

    writer = cv2.VideoWriter(
        str(chemin_dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (target_w, target_h)
    )
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA))
    cap.release()
    writer.release()
    return str(chemin_dst)


def _construire_profil_gabarit(gabarit_cfg):
    if not gabarit_cfg:
        return None

    mode = gabarit_cfg.get("mode", "Par défaut")
    if mode in ("Custom dimensions", "Dimensions personnalisées"):
        p = config.PROFIL_GABARIT_DEFAUT.astype(float).copy()
        p[:, 0] *= _parse_float(gabarit_cfg.get("multiplicateur_largeur"), 1.0)
        p[:, 1] *= _parse_float(gabarit_cfg.get("multiplicateur_hauteur"), 1.0)
        return p.tolist()

    if mode in ("Custom profile", "Profil CSV") and gabarit_cfg.get("chemin_csv"):
        with open(gabarit_cfg["chemin_csv"], mode="r", encoding="utf-8-sig") as f:
            sep = ";" if ";" in f.readline() else ","
        # Virgule décimale seulement avec le séparateur ";" (format Excel français) ; sinon point décimal
        df = pd.read_csv(gabarit_cfg["chemin_csv"], sep=sep, decimal="," if sep == ";" else ".")
        cols = df.select_dtypes(include=[np.number]).columns[:2]
        if len(cols) >= 2:
            pts = df[cols].dropna().values.astype(float)
            col0_name = str(cols[0]).lower()
            if "haut" in col0_name or "height" in col0_name or "y" in col0_name:
                pts = pts[:, [1, 0]]
            if len(pts) > 0 and np.all(pts[:, 0] >= -1e-6):
                gauche = pts[::-1].copy()
                gauche[:, 0] = -gauche[:, 0]
                pts = np.vstack([pts, gauche])
            return pts.tolist()
    return None


def _sauvegarder_donnees_json(nouvelles_valeurs):
    """Met à jour donnees.json sur disque avant d'appeler main.py."""
    config = dict(getattr(pipeline_main, "REGLAGES", {}))
    if FICHIER_DONNEES.is_file():
        try:
            config.update(json.loads(FICHIER_DONNEES.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"[WARN] Impossible de lire {FICHIER_DONNEES.name} : {exc}")
    config.update(nouvelles_valeurs)
    FICHIER_DONNEES.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


# =============================================================================
# 3. ROUTES FLASK (UI + SÉLECTION DOSSIER + RÉSULTATS + TUILES OSM + FRONTIÈRE)
# =============================================================================
@app.route("/")
@app.route("/LBIRE2234")
def page_accueil():
    return render_template(
        "index.html",
        standards_json=json.dumps(STANDARDS_AFRIQUE),
        default_output_dir=dossier_sortie_choisi,
    )


@app.route("/choisir_dossier", methods=["POST"])
def choisir_dossier():
    """Ouvre l'explorateur natif du système pour sélectionner le dossier d'enregistrement des outputs."""
    global dossier_sortie_choisi
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        dossier = filedialog.askdirectory(
            title="Sélectionner le dossier d'enregistrement des résultats",
            initialdir=dossier_sortie_choisi if os.path.isdir(dossier_sortie_choisi) else str(BASE_DIR),
        )
        root.destroy()

        if dossier:
            dossier_norm = str(Path(dossier).resolve())
            dossier_sortie_choisi = dossier_norm
            etat_analyse["dossier_output"] = dossier_norm
            _sauvegarder_donnees_json({"dossier_resultats": dossier_norm})
            return jsonify({"dossier_output": dossier_norm, "annule": False})
        return jsonify({"dossier_output": dossier_sortie_choisi, "annule": True})
    except Exception as exc:
        return jsonify({"erreur": f"Impossible d'ouvrir l'explorateur : {exc}"}), 500


@app.route("/resultats/<path:subpath>")
def servir_resultats(subpath):
    """Sert les rapports HTML, images annotées et graphiques via HTTP."""
    base_res = Path(dossier_sortie_choisi).resolve()
    return send_from_directory(str(base_res), subpath)


@app.route("/tuiles_osm/<int:z>/<int:x>/<int:y>.png")
def proxy_tuiles_osm(z, x, y):
    fichier_cache = DOSSIER_CACHE_TUILES / f"osm_{z}_{x}_{y}.png"
    if fichier_cache.is_file() and fichier_cache.stat().st_size > 100:
        return Response(fichier_cache.read_bytes(), mimetype="image/png")

    url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    headers = {
        "User-Agent": "LBIRE2234-RailwayGaugeMonitor/1.0 (Academic Research Project; contact: admin@localhost)",
        "Accept": "image/png,image/*;q=0.8,*/*;q=0.5",
        "Referer": "http://127.0.0.1:5000/",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = resp.read()
            if data and len(data) > 100:
                fichier_cache.write_bytes(data)
                return Response(data, mimetype="image/png")
    except Exception:
        pass

    return Response(status=204)


@app.route("/frontiere/<iso3>.geojson")
def frontiere_pays_geojson(iso3):
    code = re.sub(r"[^A-Z]", "", str(iso3).upper())[:3]
    if len(code) != 3:
        return Response(status=400)

    fichier_cache = DOSSIER_CACHE_TUILES / f"frontiere_{code}.geojson"
    if fichier_cache.is_file() and fichier_cache.stat().st_size > 100:
        return Response(fichier_cache.read_bytes(), mimetype="application/geo+json")

    headers = {"User-Agent": "LBIRE2234-RailwayGaugeMonitor/1.0"}
    api_url = f"https://www.geoboundaries.org/api/current/gbOpen/{code}/ADM0/"
    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            if isinstance(meta, list) and meta:
                meta = meta[0]
            gj_url = meta.get("simplifiedGeometryGeoJSON") or meta.get("gjDownloadURL")
            if gj_url:
                req_gj = urllib.request.Request(gj_url, headers=headers)
                with urllib.request.urlopen(req_gj, timeout=12) as resp_gj:
                    gj_bytes = resp_gj.read()
                    if gj_bytes and len(gj_bytes) > 100:
                        fichier_cache.write_bytes(gj_bytes)
                        return Response(gj_bytes, mimetype="application/geo+json")
    except Exception as exc:
        print(f"[WARN] Frontière {code} indisponible : {exc}")

    return Response(status=204)


@app.route("/stocker", methods=["POST"])
def stocker():
    global dossier_sortie_choisi

    video = request.files.get("video")
    fichier_gps_csv = request.files.get("gps_csv")
    nom_choisi = request.form.get("nom", "").strip()
    pays_selectionne = request.form.get("pays")
    standard_rail = request.form.get("standard_rail")
    resolution = request.form.get("resolution")

    # Dossier de sortie choisi par l'utilisateur (Explorateur ou champ texte)
    dossier_out_req = request.form.get("dossier_output", "").strip()
    if dossier_out_req:
        dossier_sortie_choisi = str(Path(dossier_out_req).resolve())
    nom_dossier_output = request.form.get("nom_dossier_output", "").strip() or None

    # Paramètres de détection d'objets (Par défaut ou Personnalisé : YOLO26-COCO + YOLOE)
    mode_detection = request.form.get("detection_mode", "Par défaut")
    yolo26_classes = _parse_liste_json(request.form.get("yolo26_classes") or request.form.get("classes_coco", "[]"))
    yolo26_conf_raw = request.form.get("yolo26_confiance_pct") or request.form.get("confiance_pct")
    yolo26_confiance = round(_parse_float(yolo26_conf_raw, 60.0) / 100.0, 4)

    yoloe_mots = _parse_liste_json(
        request.form.get("yoloe_mots")
        or request.form.get("detection_mots")
        or request.form.get("objets_extra", "[]")
    )
    yoloe_conf_raw = request.form.get("yoloe_confiance_pct")
    yoloe_confiance = round(_parse_float(yoloe_conf_raw, 40.0) / 100.0, 4)

    # Paramètres du gabarit
    mode_gabarit = request.form.get("gabarit_mode", "Par défaut")
    facteur_largeur = _parse_float(request.form.get("gabarit_largeur"), 1.0)
    facteur_hauteur = _parse_float(request.form.get("gabarit_hauteur"), 1.0)
    fichier_gabarit_csv = request.files.get("gabarit_csv")

    # Échantillonnage des frames
    frame_sampling = request.form.get("frame_sampling", "1/1")

    # Cases à cocher : modules et profondeur d'analyse du pipeline
    activer_rails = _parse_bool(request.form.get("activer_detection_rails"), True)
    rails_yolo = _parse_bool(request.form.get("methode_rails_yolo"), True)
    rails_deeplab = _parse_bool(request.form.get("methode_rails_deeplab"), True)

    activer_objets = _parse_bool(request.form.get("activer_detection_objets"), True)
    activer_yoloe = _parse_bool(request.form.get("yoloe"), True)

    activer_segformer = _parse_bool(request.form.get("segformer"), True)
    masque_vegetation = _parse_bool(request.form.get("masque_vegetation"), True)
    masque_habitation = _parse_bool(request.form.get("masque_habitation"), True)
    masque_infrastructure = _parse_bool(request.form.get("masque_infrastructure"), True)

    cartes_profondeur = _parse_bool(request.form.get("cartes_profondeur"), True)
    utiliser_3d = _parse_bool(request.form.get("utiliser_3d"), True)
    gabarit_2d_sol = _parse_bool(request.form.get("gabarit_2d_sol"), True)
    evolution_temporelle = _parse_bool(request.form.get("evolution_temporelle"), True)
    generer_video = _parse_bool(request.form.get("generer_video"), True)

    options_analyse = {
        "activer_detection_rails": activer_rails,
        "methode_rails_yolo": rails_yolo if activer_rails else False,
        "methode_rails_deeplab": rails_deeplab if activer_rails else False,
        "activer_detection_objets": activer_objets,
        "yoloe": activer_yoloe if activer_objets else False,
        "segformer": activer_segformer,
        "masque_vegetation": masque_vegetation if activer_segformer else False,
        "masque_habitation": masque_habitation if activer_segformer else False,
        "masque_infrastructure": masque_infrastructure if activer_segformer else False,
        "cartes_profondeur": cartes_profondeur,
        "utiliser_3d": utiliser_3d,
        "gabarit_2d_sol": gabarit_2d_sol,
        "evolution_temporelle": evolution_temporelle,
        "generer_video": generer_video,
        "conserver_historique": evolution_temporelle,
    }

    nouveau_nom = ""
    info_gps = ""
    avertissement_gps = ""
    if video and video.filename:
        ext = os.path.splitext(video.filename)[1]
        if not nom_choisi:
            nom_choisi = os.path.splitext(video.filename)[0]
        nouveau_nom = f"{nom_choisi}{ext}"
        chemin_complet = DOSSIER_STOCKAGE / nouveau_nom
        video.save(str(chemin_complet))

        chemin_gps_sauve = None
        if fichier_gps_csv and fichier_gps_csv.filename:
            chemin_gps_sauve = str((DOSSIER_STOCKAGE / f"{nom_choisi}_gps.csv").resolve())
            fichier_gps_csv.save(chemin_gps_sauve)
            # Vérification immédiate : un fichier qui n'est pas un GPS est refusé (la vidéo reste ajoutée)
            try:
                info_gps = f"GPS accepté : {resume_gps(lire_gps_csv(chemin_gps_sauve))}."
            except Exception as exc:
                motif = str(exc).replace(Path(chemin_gps_sauve).name, fichier_gps_csv.filename)
                avertissement_gps = f"GPS refusé : {motif} La vidéo sera analysée sans géolocalisation."
                os.remove(chemin_gps_sauve)
                chemin_gps_sauve = None

        info_gabarit = {"mode": mode_gabarit}
        if mode_gabarit in ("Custom dimensions", "Dimensions personnalisées"):
            info_gabarit["multiplicateur_largeur"] = facteur_largeur
            info_gabarit["multiplicateur_hauteur"] = facteur_hauteur
        elif mode_gabarit in ("Custom profile", "Profil CSV") and fichier_gabarit_csv and fichier_gabarit_csv.filename:
            chemin_csv = DOSSIER_STOCKAGE / f"{nom_choisi}_gabarit.csv"
            fichier_gabarit_csv.save(str(chemin_csv))
            info_gabarit["chemin_csv"] = str(chemin_csv)

        is_custom_det = mode_detection in ("Personnalisé", "Custom")
        videos_enregistrees.append({
            "nom": nouveau_nom,
            "nom_analyse": nom_choisi,
            "pays": pays_selectionne,
            "standard_ferroviaire": standard_rail,
            "ecartement_mm": _extraire_ecartement_mm(standard_rail),
            "resolution": resolution,
            "chemin": str(chemin_complet),
            "dossier_resultats": dossier_sortie_choisi,
            "nom_dossier_output": nom_dossier_output,
            "gps_csv": chemin_gps_sauve,
            "detection": mode_detection,
            "classes_coco": yolo26_classes if is_custom_det else [],
            "mots_cles": yoloe_mots if is_custom_det else [],
            "confiance": yolo26_confiance,
            "confiance_extra": yoloe_confiance,
            "gabarit": info_gabarit,
            "frame_sampling": frame_sampling,
            "options_analyse": options_analyse,
        })

    noms_en_attente = [v["nom"] for v in videos_enregistrees]
    dossier_prevu = str(Path(dossier_sortie_choisi) / f"{nom_choisi or 'run'}_<horodatage>")
    return jsonify({
        "statut": f"Vidéo '{nouveau_nom}' ajoutée à la liste !" + (f" {info_gps}" if info_gps else ""),
        "avertissement": avertissement_gps,
        "dossier_output": dossier_prevu,
        "videos_en_attente": noms_en_attente,
    })


def _lancer_main_py_worker(liste_videos):
    with _LOCK_RUN:
        etat_analyse["en_cours"] = True
        etat_analyse["dernier_rapport"] = None
        etat_analyse["dernier_rapport_url"] = None

        try:
            for idx, v in enumerate(liste_videos, start=1):
                etat_analyse["message"] = f"[{idx}/{len(liste_videos)}] Exécution de main.py sur {v['nom']}..."
                print(f"\n[APP] {etat_analyse['message']}", flush=True)

                nom_clean = unicodedata.normalize("NFKD", v["nom_analyse"])
                nom_clean = re.sub(r"[^A-Za-z0-9.\-]+", "_", nom_clean.encode("ascii", "ignore").decode()).strip("_") or "analyse"

                video_proc = _preparer_video_redimensionnee(
                    v["chemin"], DOSSIER_STOCKAGE / f"{nom_clean}_proc.mp4", v.get("resolution")
                )

                part_div = str(v.get("frame_sampling", "1/1")).split("/")[-1].strip()
                pas_extraction = max(1, int(part_div)) if part_div.isdigit() else None
                opts = dict(v.get("options_analyse", {}))

                is_custom_det = v.get("detection") in ("Personnalisé", "Custom")
                classes_coco = v.get("classes_coco") if (is_custom_det and v.get("classes_coco")) else None
                objets_extra = v.get("mots_cles") if (is_custom_det and v.get("mots_cles")) else None
                if is_custom_det and objets_extra and opts.get("activer_detection_objets", True):
                    opts["yoloe"] = True

                dossier_base_run = Path(v.get("dossier_resultats") or dossier_sortie_choisi).resolve()
                dossier_base_run.mkdir(parents=True, exist_ok=True)
                pipeline_main.RESULTATS = dossier_base_run

                _sauvegarder_donnees_json({
                    "video": video_proc,
                    "dossier_resultats": str(dossier_base_run),
                    # Toujours transmis (même vide) : sinon le nom saisi pour une vidéo resterait pour la suivante
                    "nom_dossier_output": v.get("nom_dossier_output"),
                    "gps_csv": v.get("gps_csv"),
                    "nom_analyse": nom_clean,
                    "pays": v.get("pays"),
                    "ecartement_mm": v["ecartement_mm"],
                    "conf": v["confiance"],
                    "conf_extra": v.get("confiance_extra", min(0.40, v["confiance"])),
                    "classes_coco": classes_coco,
                    "objets_extra": objets_extra,
                    "pas_extraction": pas_extraction,
                    "profil_gabarit": _construire_profil_gabarit(v.get("gabarit")),
                    **opts,
                })

                dossier_run = pipeline_main.main()
                if dossier_run is None:
                    candidats_dossiers = sorted(dossier_base_run.glob(f"{nom_clean}*"), key=lambda p: p.stat().st_mtime, reverse=True)
                    dossier_run = candidats_dossiers[0] if candidats_dossiers else dossier_base_run

                dossier_run = Path(dossier_run).resolve()
                etat_analyse["dossier_output"] = str(dossier_run)

                for candidat in [
                    dossier_run / "output" / "trace_interactif_3d.html",
                    dossier_run / "output" / "rapport_unifie.html",
                ]:
                    if candidat.exists():
                        etat_analyse["dernier_rapport"] = str(candidat)
                        try:
                            rel_url = candidat.relative_to(dossier_base_run).as_posix()
                            etat_analyse["dernier_rapport_url"] = f"http://127.0.0.1:5000/resultats/{rel_url}"
                        except ValueError:
                            etat_analyse["dernier_rapport_url"] = candidat.as_uri()
                        break

            etat_analyse["message"] = f"Terminé pour {len(liste_videos)} vidéo(s) !"
            url_cible = etat_analyse["dernier_rapport_url"] or (
                Path(etat_analyse["dernier_rapport"]).resolve().as_uri() if etat_analyse["dernier_rapport"] else None
            )
            if url_cible:
                try:
                    webbrowser.open(url_cible)
                except Exception as exc:
                    print(f"[WARN] Ouverture navigateur impossible : {exc}")

        except BaseException as e:
            traceback.print_exc()
            etat_analyse["message"] = f"Erreur dans main.py : {e}"
        finally:
            etat_analyse["en_cours"] = False


@app.route("/analyser", methods=["POST"])
def analyser():
    if etat_analyse["en_cours"]:
        return jsonify({"erreur": "Une analyse est déjà en cours."})
    if not videos_enregistrees:
        return jsonify({"erreur": "Aucune vidéo dans la liste."})

    lot = list(videos_enregistrees)
    videos_enregistrees.clear()
    threading.Thread(target=_lancer_main_py_worker, args=(lot,), daemon=True).start()
    return jsonify({"statut": f"Lancement de main.py pour {len(lot)} vidéo(s) !"})


@app.route("/statut", methods=["GET"])
def statut():
    return jsonify(etat_analyse)


if __name__ == "__main__":
    threading.Timer(0.6, lambda: webbrowser.open("http://127.0.0.1:5000/LBIRE2234")).start()
    app.run(port=5000, debug=False)
