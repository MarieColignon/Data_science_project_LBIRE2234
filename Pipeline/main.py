# -*- coding: utf-8 -*-
"""
main.py : Lanceur unique depuis une vidéo vierge jusqu'aux rapports 2D/3D et SIG.
Regroupe tous les outputs intermédiaires dans <run>/intermediaires/ et chronomètre chaque étape
(y compris la subdivision Profondeur / Gabarit 3D / Gabarit 2D sol / SIG & Dashboard).
"""
import argparse
import csv
import datetime
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
DEPOT = Path(__file__).resolve().parent
if str(DEPOT) not in sys.path:
    sys.path.insert(0, str(DEPOT))

FICHIER_DONNEES = DEPOT / "donnees.json"

REGLAGES = {
    "video": r"video/03383_Vides of track 1_MOV_0071_20170102ok.avi",
    "dossier_resultats": None,
    "nom_dossier_output": None,
    "modele_rails": r"runs/semantic/train/weights/best.pt",
    "checkpoint_rails_deeplab": r"models/rails_ego_tsv.pt",
    "conf_rails": 0.6,
    "min_score_deeplab": 0.55,
    "rails_csv": None,
    "gps_csv": None,
    "pays": None,
    "nom_analyse": None,
    "max_images": None,
    "pas_extraction": None,

    # --- Cases à cocher : Profondeur & Vidéo ---
    "cartes_profondeur": True,
    "generer_video": True,

    # --- Cases à cocher : Détection des rails ---
    "activer_detection_rails": True,
    "methode_rails_yolo": True,
    "methode_rails_deeplab": True,

    # --- Cases à cocher : Détection d'objets ---
    "activer_detection_objets": True,
    "classes_coco": None,
    "yoloe": True,
    "objets_extra": None,
    "modele_objets": "yolo26m.pt",
    "conf": 0.5,
    "conf_extra": 0.35,
    "imgsz": None,

    "modele_seg_instances": r"models/yolo26s-seg.pt",
    "modele_seg_dechets": r"models/dechets.pt",

    "ecartement_mm": None,
    "vitesse_kmh": 30.0,
    "pk_depart_km": 10.0,
    "profil_gabarit": None,

    # --- Cases à cocher : Segmentation, 2D/3D et Évolution temporelle ---
    "utiliser_3d": True,
    "gabarit_2d_sol": True,
    "segformer": True,
    "masque_vegetation": True,
    "masque_habitation": True,
    "masque_infrastructure": True,
    "evolution_temporelle": True,
    "fps_video": 2.0,
    "conserver_historique": True,
}

RESULTATS = DEPOT / "resultats_main"
ATTENDU_APP = [
    "traiter_donnees", "exporter_png_rectiligne", "exporter_dashboard_interactif",
    "construire_zones_risque", "VITESSE_KMH", "VITESSE_MS", "PK_DEPART_KM",
    "ECARTEMENT_RAILS_M", "PROFIL_HEXAGONE", "ZONES_GABARIT_INVISIBLES",
]


def resoudre_ecartement_par_pays(pays_iso3):
    """Déduit automatiquement l'écartement nominal (en mm) depuis standard_ferroviaire_Afrique.csv."""
    if not pays_iso3:
        return 1435.0
    code = str(pays_iso3).strip().upper()
    if code == "BEL":
        return 1435.0

    chemin_csv = DEPOT / "standard_ferroviaire_Afrique.csv"
    if not chemin_csv.is_file():
        return 1435.0

    try:
        with open(chemin_csv, mode="r", encoding="utf-8-sig") as f:
            sep = ";" if ";" in f.readline() else ","
            f.seek(0)
            lecteur = csv.reader(f, delimiter=sep)
            next(lecteur, None)
            for ligne in lecteur:
                if len(ligne) >= 5 and ligne[1].strip().upper() == code:
                    mm_str = ligne[4].strip()
                    if mm_str:
                        return float(mm_str)
    except Exception as exc:
        print(f"[AVERTISSEMENT] Lecture CSV standards impossible pour {code} : {exc}")
    return 1435.0


def charger_donnees_config():
    if FICHIER_DONNEES.is_file():
        try:
            contenu = json.loads(FICHIER_DONNEES.read_text(encoding="utf-8"))
            REGLAGES.update(contenu)
            print(f"[CONFIG] Paramètres chargés depuis {FICHIER_DONNEES.name}")
        except Exception as e:
            print(f"[AVERTISSEMENT] Impossible de lire {FICHIER_DONNEES.name} : {e}")

    auto_poids = {
        "checkpoint_rails_deeplab": "models/rails_ego_tsv.pt",
        "modele_seg_instances": "models/yolo26s-seg.pt",
        "modele_seg_dechets": "models/dechets.pt",
    }
    for cle, rel_path in auto_poids.items():
        if not REGLAGES.get(cle) and (DEPOT / rel_path).is_file():
            REGLAGES[cle] = rel_path


def etape(numero, titre):
    print(f"\n{'=' * 70}\n {numero}. {titre}\n{'=' * 70}", flush=True)


def charger_script(chemin, nom):
    chargeur = importlib.machinery.SourceFileLoader(nom, str(chemin))
    spec = importlib.util.spec_from_loader(nom, chargeur)
    module = importlib.util.module_from_spec(spec)
    chargeur.exec_module(module)
    return module


def exiger(module, noms):
    manquants = [n for n in noms if not hasattr(module, n)]
    if manquants:
        raise SystemExit(f"{Path(module.__file__).name} ne contient pas : {', '.join(manquants)}")


def regler(module, nom, valeur):
    exiger(module, [nom])
    setattr(module, nom, valeur)


def regler_si_existe(module, nom, valeur):
    if hasattr(module, nom):
        setattr(module, nom, valeur)


def lancer_script(chemin, arguments, dossier):
    commande = [sys.executable, str(chemin)] + [str(a) for a in arguments]
    print("  >", Path(chemin).name, " ".join(str(a) for a in arguments), flush=True)
    if subprocess.run(commande, cwd=dossier).returncode != 0:
        raise SystemExit(f"Échec de {Path(chemin).name}")


@contextmanager
def dans_dossier(dossier):
    avant = os.getcwd()
    os.chdir(dossier)
    try:
        yield
    finally:
        os.chdir(avant)


def chemin_depot(chemin):
    p = Path(chemin)
    return p if p.is_absolute() else DEPOT / p


def resoudre_fichier_gps_depot():
    """Cherche le CSV GPS en priorité dans le dossier de base (DEPOT) avant chdir."""
    if REGLAGES.get("gps_csv"):
        cand = chemin_depot(REGLAGES["gps_csv"])
        if cand.is_file():
            return cand.resolve()

    for nom_gps in ("donnees_gps_video.csv", "donnees_video_180_secondes.csv"):
        for dossier_cand in (DEPOT, DEPOT / "data", DEPOT / "input", DEPOT / "video"):
            p_cand = dossier_cand / nom_gps
            if p_cand.is_file():
                return p_cand.resolve()
    return None


def extraire_images(video, nom_dataset, max_images):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        raise SystemExit(f"Impossible de lire la vidéo : {video}")

    pas = REGLAGES["pas_extraction"] if REGLAGES["pas_extraction"] else max(1, round(fps))

    lancer_script(
        DEPOT / "extract_format.py",
        ["--video", video, "--out", nom_dataset, "--step", pas, "--overwrite"],
        DEPOT,
    )

    dossier = DEPOT / "datasets" / nom_dataset
    infos = pd.read_csv(dossier / "frames_info.csv", sep=";")
    images = sorted((dossier / "images").glob("frame_*"))
    if max_images and len(images) > max_images:
        for chemin in images[max_images:]:
            chemin.unlink()
        images = images[:max_images]
        infos = infos[infos["frame"].isin([p.stem for p in images])]
        infos.to_csv(dossier / "frames_info.csv", sep=";", index=False)
        print(f"  Test rapide : {max_images} premières images gardées")
    return dossier, images


def detecter_objets(nom_dataset):
    arguments = ["--dataset", nom_dataset]
    if REGLAGES["classes_coco"]:
        arguments += ["--classes", *REGLAGES["classes_coco"]]
    if not REGLAGES["yoloe"]:
        arguments.append("--no-extra")
    elif REGLAGES["objets_extra"]:
        arguments += ["--extra", *REGLAGES["objets_extra"]]
    for cle, option in [
        ("modele_objets", "--model"),
        ("conf", "--conf"),
        ("conf_extra", "--conf-extra"),
        ("imgsz", "--imgsz"),
    ]:
        if REGLAGES[cle] is not None:
            arguments += [option, REGLAGES[cle]]
    lancer_script(DEPOT / "object_label.py", arguments, DEPOT)


def segmenter_scene(segformer, images, dossier_seg):
    modele = segformer.SceneSegmenter()
    print(f"  Modèle : {segformer.MODEL_NAME} | calcul sur : {modele.device} | FP16={modele.use_fp16}")
    batch = 8 if modele.use_fp16 else 2
    modele.detect_and_save_batch(images, str(dossier_seg), batch_size=batch)

    masques_options = [
        ("masque_vegetation", "masks_vegetation"),
        ("masque_habitation", "masks_constructions"),
        ("masque_infrastructure", "masks_infrastructure"),
    ]
    for cle, sous_dossier in masques_options:
        if not REGLAGES.get(cle, True):
            cible = dossier_seg / sous_dossier
            if cible.exists():
                shutil.rmtree(cible, ignore_errors=True)
                print(f"  [OPTION] Masque ignoré (décoché) : {sous_dossier}")


def assembler_dossier_intermediaires(dossier_run, dossier_dataset):
    inter = dossier_run / "intermediaires"
    inter.mkdir(parents=True, exist_ok=True)

    d_ext = inter / "01_extraction_video"
    if (dossier_dataset / "images").exists():
        shutil.copytree(dossier_dataset / "images", d_ext / "images", dirs_exist_ok=True)
    for f_meta in ("frames_info.csv", "extraction.json"):
        if (dossier_dataset / f_meta).is_file():
            shutil.copy2(dossier_dataset / f_meta, d_ext / f_meta)

    d_rails = inter / "02_rails"
    d_rails.mkdir(parents=True, exist_ok=True)
    for f_rail_name in (
        "trajectoire_rails_auto.csv",
        "rails_1_yolo.csv",
        "rails_2_deeplab.csv",
        "comparaison_yolo_vs_deeplab.png",
    ):
        src_r = dossier_run / "output_profondeur" / f_rail_name
        if src_r.is_file():
            shutil.copy2(src_r, d_rails / src_r.name)
    src_rendus_rails = dossier_run / "output_profondeur" / "rendus_rails"
    if src_rendus_rails.is_dir():
        shutil.copytree(src_rendus_rails, d_rails / "rendus_rails", dirs_exist_ok=True)

    d_obj = inter / "03_detections_objets"
    d_obj.mkdir(parents=True, exist_ok=True)
    for sub in ("labels", "labels_conf"):
        if (dossier_dataset / sub).is_dir():
            shutil.copytree(dossier_dataset / sub, d_obj / sub, dirs_exist_ok=True)
    for f_obj in ("classes.txt", "detection_params.json"):
        if (dossier_dataset / f_obj).is_file():
            shutil.copy2(dossier_dataset / f_obj, d_obj / f_obj)

    src_seg = dossier_run / "output_profondeur" / "segmentation_scene"
    if src_seg.is_dir():
        shutil.copytree(src_seg, inter / "04_segmentation_scene", dirs_exist_ok=True)

    src_prof = dossier_run / "output_profondeur" / "cartes_profondeur"
    if src_prof.is_dir():
        shutil.copytree(src_prof, inter / "05_profondeur", dirs_exist_ok=True)

    d_gab = inter / "06_gabarit_2d_et_3d"
    d_gab.mkdir(parents=True, exist_ok=True)
    for csv_name in ("gabarit_2d.csv", "frames_resultats_3d.csv", "trajectoires_objets_3d.csv"):
        p_csv = dossier_run / "output_profondeur" / csv_name
        if p_csv.is_file():
            shutil.copy2(p_csv, d_gab / csv_name)
    src_vis_2d = dossier_run / "output_profondeur" / "visuels_gabarit_2d"
    if src_vis_2d.is_dir():
        shutil.copytree(src_vis_2d, d_gab / "visuels_gabarit_2d", dirs_exist_ok=True)
    src_annot = dossier_run / "sorties_analyse_profondeur"
    if src_annot.is_dir():
        shutil.copytree(src_annot, d_gab / "frames_annotees_3d", dirs_exist_ok=True)

    return inter


def generer_listing_outputs(dossier_run, dossier_inter, temps_etapes, segformer_actif, utiliser_3d, duree_s):
    gab_2d_actif = bool(REGLAGES.get("gabarit_2d_sol", True))
    prof_actif = bool(REGLAGES.get("cartes_profondeur", True))
    video_actif = bool(REGLAGES.get("generer_video", True))

    sections = [
        ("1. Extraction vidéo (extract_format.py)", dossier_inter / "01_extraction_video", [
            "images/*.jpg", "frames_info.csv", "extraction.json"
        ]),
    ]
    if REGLAGES.get("activer_detection_rails", True) or REGLAGES.get("rails_csv"):
        sections.append((
            "1b. Détection & fusion des rails (fusion_rails.py)", dossier_inter / "02_rails", [
                "rails_1_yolo.csv", "rails_2_deeplab.csv", "trajectoire_rails_auto.csv",
                "comparaison_yolo_vs_deeplab.png", "rendus_rails/rails_*.jpg",
            ]
        ))
    if REGLAGES.get("activer_detection_objets", True):
        sections.append((
            "2. Détection objets (object_label.py)", dossier_inter / "03_detections_objets", [
                "labels/*.txt", "labels_conf/*.txt", "classes.txt", "detection_params.json"
            ]
        ))
    if segformer_actif:
        masques_motifs = []
        if REGLAGES.get("masque_vegetation", True):
            masques_motifs.append("masks_vegetation/*.png")
        if REGLAGES.get("masque_infrastructure", True):
            masques_motifs.append("masks_infrastructure/*.png")
        if REGLAGES.get("masque_habitation", True):
            masques_motifs.append("masks_constructions/*.png")
        masques_motifs.extend(["zones/*.png", "zones.csv"])
        sections.append((
            "3. Segmentation scène (scene_segmentation.py)",
            dossier_inter / "04_segmentation_scene",
            masques_motifs,
        ))
    if utiliser_3d:
        motifs_4b = [
            "frames_annotees_3d/resultat_3d_*.jpg",
            "frames_resultats_3d.csv",
            "trajectoires_objets_3d.csv",
        ]
        if gab_2d_actif:
            motifs_4b = ["visuels_gabarit_2d/gabarit_2d_*.jpg", "gabarit_2d.csv"] + motifs_4b

        if prof_actif:
            sections.append((
                "4a. Cartes & Matrices de Profondeur (depth_estimator.py)", dossier_inter / "05_profondeur", [
                    "profondeur_*.npy", "profondeur_*.jpg"
                ]
            ))
        sections.extend([
            ("4b. Analyse 3D + Gabarit 2D sol (app_profondeur.py)", dossier_inter / "06_gabarit_2d_et_3d", motifs_4b),
            ("4c. Cartographie SIG avant HTML (recalage_osm.py + export_sig_3D.py)", dossier_run / "output", [
                "trajet_recale_osm.shp",
                "shapefiles/*.shp",
                "shapefiles_train_et_intrusions_3d.zip",
            ]),
            ("4d. Dashboard HTML 3D + Carte Leaflet (rapport_html_3D.py)", dossier_run / "output", ["trace_interactif_3d.html"]),
        ])
        if REGLAGES.get("evolution_temporelle", True):
            sections.append((
                "4e. Graphe rapprochement/éloignement (graphe_evolution_objet.py)", dossier_run / "output", [
                    "evolution_objets_3d.html", "bilan_rapprochement_objets.csv"
                ]
            ))
    else:
        sections.append((
            "4. Analyse 2D (app_corrige.py + rapport_html.py + export_sig.py)", dossier_run, [
                "sorties_analyse/resultat_*.jpg", "output/rapport_unifie.html", "output/shapefiles_train_et_intrusions.zip"
            ],
        ))
    if video_actif:
        sections.append(("5. Montage vidéo final (main.py)", dossier_run / "output", ["video_analyse_3d.mp4"]))

    lignes = [
        "=" * 78,
        f"LISTING DES ÉTAPES, TEMPS DE CALCUL & OUTPUTS — {dossier_run.name}",
        f"Date : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Durée totale : {duree_s:.2f} s",
        f"Profondeur : {'ACTIF' if prof_actif else 'DÉSACTIVÉ'} | Gabarit 2D (sol) : {'ACTIF' if gab_2d_actif else 'DÉSACTIVÉ'} | Vidéo MP4 : {'ACTIF' if video_actif else 'DÉSACTIVÉ'} | Pays : {REGLAGES.get('pays') or 'AUTO'} | Écartement : {REGLAGES.get('ecartement_mm')} mm",
        f"Dossier centralisé des intermédiaires : {dossier_inter}",
        "=" * 78,
        "\n[CHRONOMÉTRAGE PAR ÉTAPE]",
    ]
    for nom_etape, dt in temps_etapes:
        pct = (dt / duree_s * 100.0) if duree_s > 0 else 0.0
        lignes.append(f"  - {nom_etape:<56} : {dt:7.2f} s ({pct:5.1f} %)")

    for titre, base_dir, motifs in sections:
        lignes.append(f"\n[{titre}]")
        lignes.append(f"  Dossier : {base_dir}")
        for m in motifs:
            trouves = sorted(base_dir.glob(m)) if base_dir.exists() else []
            if not trouves:
                lignes.append(f"  - {m} : (aucun fichier généré)")
            elif len(trouves) == 1:
                lignes.append(f"  - {trouves[0].name}  ->  {trouves[0]}")
            else:
                lignes.append(f"  - {m} : {len(trouves)} fichiers (ex: {trouves[0].name} ... {trouves[-1].name})")

    rapport_txt = "\n".join(lignes)
    chemin_listing = dossier_run / "listing.txt"
    chemin_listing.write_text(rapport_txt, encoding="utf-8")
    print("\n" + rapport_txt)
    print(f"\n[INFO] Listing sauvegardé dans : {chemin_listing}")
    return dossier_run


def main():
    charger_donnees_config()

    parser = argparse.ArgumentParser(description="Pipeline complet depuis une vidéo vierge.")
    parser.add_argument("--video", help="Chemin de la vidéo source")
    parser.add_argument("--rails", help="Chemin optionnel d'un CSV de rails pré-calculé")
    parser.add_argument("--gps", help="Chemin optionnel du CSV GPS (donnees_gps_video.csv)")
    parser.add_argument("--pays", help="Code ISO3 du pays (ex: NGA, ZAF, MAR, KEN, COD)")
    parser.add_argument("--ecartement", type=float, help="Écartement des rails en mm (prioritaire sur --pays)")
    parser.add_argument("--modele-rails", help="Chemin vers les poids YOLO de segmentation des rails (best.pt)")
    parser.add_argument("--deeplab-rails", help="Chemin vers les poids DeepLabV3+ des rails (rails_ego_tsv.pt)")
    parser.add_argument("--max-images", type=int, help="Limiter aux N premières frames")
    parser.add_argument("--nom", help="Nom de base de l'analyse")
    parser.add_argument("--dossier-output", help="Dossier parent de destination des résultats")
    parser.add_argument("--nom-dossier-output", help="Nom exact du sous-dossier de sortie à créer")
    parser.add_argument("--no-gabarit-2d", action="store_true", help="Désactiver le gabarit 2D au sol")
    parser.add_argument("--no-profondeur", action="store_true", help="Désactiver le calcul Depth Anything V2")
    parser.add_argument("--no-video", action="store_true", help="Ne pas générer la vidéo finale MP4")
    a = parser.parse_args()

    if a.video:
        REGLAGES["video"] = a.video
    if a.rails:
        REGLAGES["rails_csv"] = a.rails
    if a.gps:
        REGLAGES["gps_csv"] = a.gps
    if a.pays:
        REGLAGES["pays"] = a.pays.upper()
    if a.ecartement is not None:
        REGLAGES["ecartement_mm"] = float(a.ecartement)
    if a.modele_rails:
        REGLAGES["modele_rails"] = a.modele_rails
    if a.deeplab_rails:
        REGLAGES["checkpoint_rails_deeplab"] = a.deeplab_rails
    if a.max_images:
        REGLAGES["max_images"] = a.max_images
    if a.nom:
        REGLAGES["nom_analyse"] = a.nom
    if a.dossier_output:
        REGLAGES["dossier_resultats"] = a.dossier_output
    if a.nom_dossier_output:
        REGLAGES["nom_dossier_output"] = a.nom_dossier_output
    if a.no_gabarit_2d:
        REGLAGES["gabarit_2d_sol"] = False
    if a.no_profondeur:
        REGLAGES["cartes_profondeur"] = False
    if a.no_video:
        REGLAGES["generer_video"] = False

    # Résolution automatique de l'écartement selon le pays si non explicitement fourni
    if REGLAGES.get("ecartement_mm") is None:
        REGLAGES["ecartement_mm"] = resoudre_ecartement_par_pays(REGLAGES.get("pays"))
        print(f"[CONFIG] Écartement déduit automatiquement ({REGLAGES.get('pays') or 'UIC défaut'}) : {REGLAGES['ecartement_mm']} mm")

    debut_global = time.perf_counter()
    temps_etapes = []
    video = chemin_depot(REGLAGES["video"])

    etape(0, "Vérification des fichiers")
    if not video.is_file():
        vids = sorted((DEPOT / "video").glob("*.avi")) + sorted((DEPOT / "video").glob("*.mp4"))
        if vids:
            video = vids[0]
            print(f"  [INFO] Vidéo trouvée dans video/ : {video.name}")
        else:
            raise SystemExit(f"Vidéo introuvable : {video}")

    script_analyse = DEPOT / ("app_profondeur.py" if REGLAGES["utiliser_3d"] else "app_corrige.py")
    requis = [DEPOT / "extract_format.py", script_analyse]
    if REGLAGES.get("activer_detection_objets", True):
        requis.append(DEPOT / "object_label.py")
    if not REGLAGES["rails_csv"] and REGLAGES.get("activer_detection_rails", True):
        requis.append(DEPOT / "fusion_rails.py")
        if REGLAGES.get("methode_rails_yolo", True):
            requis.append(DEPOT / "rail_detector.py")
            requis.append(chemin_depot(REGLAGES["modele_rails"]))

    for req in requis:
        if not req.exists():
            raise SystemExit(f"Fichier ou modèle manquant : {req}")

    # Résolution du CSV GPS dans le dossier de base AVANT chdir dans dossier_run
    gps_resolu = resoudre_fichier_gps_depot()
    if gps_resolu:
        REGLAGES["gps_csv"] = str(gps_resolu)
        print(f"  [GPS] Fichier GPS trouvé dans le dossier de base : {gps_resolu}")
    else:
        print("  [GPS] Aucun fichier donnees_gps_video.csv trouvé dans le dossier de base.")

    nom_base = unicodedata.normalize("NFKD", REGLAGES["nom_analyse"] or video.stem)
    nom_base = re.sub(r"[^A-Za-z0-9.\-]+", "_", nom_base.encode("ascii", "ignore").decode()).strip("_")

    nom_dossier_perso = REGLAGES.get("nom_dossier_output")
    conserver = REGLAGES.get("conserver_historique", True) and REGLAGES.get("evolution_temporelle", True)

    if nom_dossier_perso:
        nom_clean_perso = unicodedata.normalize("NFKD", str(nom_dossier_perso))
        nom_run = re.sub(r"[^A-Za-z0-9._\-]+", "_", nom_clean_perso.encode("ascii", "ignore").decode()).strip("_") or nom_base
    elif conserver:
        horodatage = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        nom_run = f"{nom_base}_{horodatage}"
    else:
        nom_run = nom_base

    base_resultats = (
        chemin_depot(REGLAGES["dossier_resultats"])
        if REGLAGES.get("dossier_resultats")
        else RESULTATS
    )
    dossier_run = base_resultats / nom_run
    if not conserver or nom_dossier_perso:
        for ancien in ["output", "output_profondeur", "sorties_analyse", "sorties_analyse_profondeur", "intermediaires"]:
            shutil.rmtree(dossier_run / ancien, ignore_errors=True)
    dossier_run.mkdir(parents=True, exist_ok=True)

    (dossier_run / "donnees_utilisees.json").write_text(
        json.dumps(REGLAGES, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
    )

    with dans_dossier(dossier_run):
        app = charger_script(script_analyse, "depot_app")
    exiger(app, ATTENDU_APP)

    if REGLAGES["ecartement_mm"] is not None:
        regler(app, "ECARTEMENT_RAILS_M", float(REGLAGES["ecartement_mm"]) / 1000.0)
    if REGLAGES["vitesse_kmh"] is not None:
        regler(app, "VITESSE_KMH", float(REGLAGES["vitesse_kmh"]))
        regler(app, "VITESSE_MS", float(REGLAGES["vitesse_kmh"]) / 3.6)
    if REGLAGES["pk_depart_km"] is not None:
        regler(app, "PK_DEPART_KM", float(REGLAGES["pk_depart_km"]))
    if REGLAGES["profil_gabarit"] is not None:
        profil_np = np.array(REGLAGES["profil_gabarit"], dtype=float)
        regler(app, "PROFIL_HEXAGONE", profil_np)
        regler(app, "ZONES_GABARIT_INVISIBLES", app.construire_zones_risque(profil_np))

    regler_si_existe(app, "PAYS_ISO3", REGLAGES.get("pays"))
    if gps_resolu:
        regler_si_existe(app, "CHEMIN_GPS_CSV", str(gps_resolu))
    regler_si_existe(app, "CARTES_PROFONDEUR", bool(REGLAGES.get("cartes_profondeur", True)))
    regler_si_existe(app, "GABARIT_2D_SOL", bool(REGLAGES.get("gabarit_2d_sol", True)))
    regler_si_existe(app, "MASQUE_VEGETATION", bool(REGLAGES.get("masque_vegetation", True)))
    regler_si_existe(app, "MASQUE_HABITATION", bool(REGLAGES.get("masque_habitation", True)))
    regler_si_existe(app, "MASQUE_INFRASTRUCTURE", bool(REGLAGES.get("masque_infrastructure", True)))
    regler_si_existe(app, "EVOLUTION_TEMPORELLE", bool(REGLAGES.get("evolution_temporelle", True)))

    etape(1, "Extraction des images depuis la vidéo (extract_format.py)")
    t0 = time.perf_counter()
    nom_dataset = f"main_{nom_run}"
    dossier_dataset, images = extraire_images(video, nom_dataset, REGLAGES["max_images"])
    dt = time.perf_counter() - t0
    temps_etapes.append(("1. Extraction vidéo", dt))
    print(f"  [TEMPS] Étape 1 terminée en {dt:.2f} s")

    t0 = time.perf_counter()
    if REGLAGES["rails_csv"] and chemin_depot(REGLAGES["rails_csv"]).is_file():
        csv_rails = chemin_depot(REGLAGES["rails_csv"])
        print(f"\n[INFO] Utilisation du CSV rails fourni : {csv_rails}")
    elif not REGLAGES.get("activer_detection_rails", True):
        csv_rails = dossier_run / "output_profondeur" / "trajectoire_rails_auto.csv"
        print("\n[INFO] Détection des rails désactivée (case décochée).")
    else:
        etape("1b", "Détection & fusion sémantique des rails (fusion_rails.py)")
        fusion_mod = charger_script(DEPOT / "fusion_rails.py", "depot_fusion_rails")
        csv_rails = dossier_run / "output_profondeur" / "trajectoire_rails_auto.csv"
        dossier_rendus_rails = dossier_run / "output_profondeur" / "rendus_rails"

        yolo_actif = (
            str(chemin_depot(REGLAGES["modele_rails"]))
            if REGLAGES.get("methode_rails_yolo", True) and REGLAGES.get("modele_rails")
            else None
        )
        ckpt_dl = chemin_depot(REGLAGES["checkpoint_rails_deeplab"]) if REGLAGES.get("checkpoint_rails_deeplab") else None
        deeplab_actif = (
            str(ckpt_dl)
            if (ckpt_dl and ckpt_dl.is_file() and REGLAGES.get("methode_rails_deeplab", True))
            else None
        )

        fusion_mod.fusionner_trajectoires_rails(
            images_paths=images,
            modele_yolo_rails=yolo_actif,
            checkpoint_deeplab=deeplab_actif,
            csv_sortie=str(csv_rails),
            dossier_rendus=str(dossier_rendus_rails),
            conf_yolo=REGLAGES["conf_rails"],
            min_score_deeplab=REGLAGES.get("min_score_deeplab", 0.55),
            ecartement_m=(float(REGLAGES["ecartement_mm"]) / 1000.0) if REGLAGES["ecartement_mm"] else 1.435,
        )
    dt = time.perf_counter() - t0
    temps_etapes.append(("1b. Détection & fusion des rails", dt))
    print(f"  [TEMPS] Étape 1b terminée en {dt:.2f} s")

    if REGLAGES.get("activer_detection_objets", True):
        etape(2, "Détection des objets (object_label.py)")
        t0 = time.perf_counter()
        detecter_objets(nom_dataset)
        dt = time.perf_counter() - t0
        temps_etapes.append(("2. Détection d'objets (YOLO + YOLOE)", dt))
        print(f"  [TEMPS] Étape 2 terminée en {dt:.2f} s")
    else:
        (dossier_dataset / "labels").mkdir(parents=True, exist_ok=True)
        print("\n[INFO] Détection d'objets désactivée (case décochée).")

    dossier_veg = None
    if REGLAGES["segformer"]:
        etape(3, "Segmentation scène SegFormer-B5 (scene_segmentation.py)")
        t0 = time.perf_counter()
        segformer = charger_script(DEPOT / "scene_segmentation.py", "depot_segformer")
        dossier_seg = dossier_run / "output_profondeur" / "segmentation_scene"
        segmenter_scene(segformer, images, dossier_seg)
        dossier_veg = dossier_seg
        dt = time.perf_counter() - t0
        temps_etapes.append(("3. Segmentation scène (SegFormer-B5)", dt))
        print(f"  [TEMPS] Étape 3 terminée en {dt:.2f} s")
    else:
        print("\n[INFO] Segmentation de scène désactivée (case décochée).")

    etape(4, f"Analyse Gabarit 3D & 2D ({script_analyse.name})")
    t0 = time.perf_counter()
    pub_seg = str(chemin_depot(REGLAGES["modele_seg_instances"])) if REGLAGES.get("modele_seg_instances") else None
    lit_seg = str(chemin_depot(REGLAGES["modele_seg_dechets"])) if REGLAGES.get("modele_seg_dechets") else None

    with dans_dossier(dossier_run):
        if REGLAGES["utiliser_3d"]:
            resultat = app.traiter_donnees(
                nom_csv=str(csv_rails),
                dossier_dataset=str(dossier_dataset),
                dossier_veg=str(dossier_veg) if dossier_veg else "vegetation",
                nb_frames_max=len(images),
                public_seg_model=pub_seg,
                litter_seg_model=lit_seg,
            )
        else:
            resultat = app.traiter_donnees(
                nom_csv=str(csv_rails),
                dossier_dataset=str(dossier_dataset),
                dossier_veg=str(dossier_veg) if dossier_veg else "vegetation",
                nb_frames_max=len(images),
            )
        t_exports_0 = time.perf_counter()
        app.exporter_png_rectiligne(resultat)
        if not REGLAGES["utiliser_3d"]:
            app.exporter_dashboard_interactif(resultat)
        dt_sig_dash = time.perf_counter() - t_exports_0

    dt = time.perf_counter() - t0
    temps_etapes.append(("4. Profondeur + Gabarit 2D/3D + Dashboard/SIG (TOTAL)", dt))

    sub_timings = resultat.get("timings", {}) if isinstance(resultat, dict) else {}
    dt_prof = float(sub_timings.get("carte_profondeur_s", 0.0))
    dt_gab3d = float(sub_timings.get("gabarit_3d_s", 0.0))
    dt_gab2d = float(sub_timings.get("gabarit_2d_s", 0.0))
    dt_sig_total = float(sub_timings.get("sig_dashboard_s", 0.0)) + dt_sig_dash

    temps_etapes.append(("   ├── 4a. Carte de profondeur", dt_prof))
    temps_etapes.append(("   ├── 4b. Gabarit 3D", dt_gab3d))
    temps_etapes.append(("   ├── 4c. Gabarit 2D (sol)", dt_gab2d))
    temps_etapes.append(("   └── 4d. SIG & Dashboard HTML", dt_sig_total))

    print(f"  [TEMPS] Étape 4 terminée en {dt:.2f} s :")
    print(f"          ├── 4a. Carte de profondeur : {dt_prof:.2f} s")
    print(f"          ├── 4b. Gabarit 3D          : {dt_gab3d:.2f} s")
    print(f"          ├── 4c. Gabarit 2D (sol)    : {dt_gab2d:.2f} s")
    print(f"          └── 4d. SIG / Dashboard     : {dt_sig_total:.2f} s")

    if REGLAGES.get("generer_video", True):
        etape(5, "Création de la vidéo finale MP4")
        t0 = time.perf_counter()
        dossier_img_annot = dossier_run / ("sorties_analyse_profondeur" if REGLAGES["utiliser_3d"] else "sorties_analyse")
        imgs_rendu = sorted(dossier_img_annot.glob("*.jpg"))
        if imgs_rendu:
            prem = cv2.imdecode(np.fromfile(str(imgs_rendu[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = prem.shape[:2]
            video_out = dossier_run / "output" / "video_analyse_3d.mp4"
            video_out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), REGLAGES["fps_video"], (w, h))
            for p in imgs_rendu:
                im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    if im.shape[:2] != (h, w):
                        im = cv2.resize(im, (w, h))
                    writer.write(im)
            writer.release()
            print(f"  Vidéo créée : {video_out}")
        dt = time.perf_counter() - t0
        temps_etapes.append(("5. Montage vidéo MP4", dt))
        print(f"  [TEMPS] Étape 5 terminée en {dt:.2f} s")
    else:
        print("\n[INFO] Montage vidéo MP4 désactivé (case décochée).")

    etape(6, "Centralisation des outputs intermédiaires (intermediaires/)")
    t0 = time.perf_counter()
    dossier_inter = assembler_dossier_intermediaires(dossier_run, dossier_dataset)
    dt = time.perf_counter() - t0
    temps_etapes.append(("6. Copie & classement intermédiaires", dt))

    duree_totale = time.perf_counter() - debut_global
    generer_listing_outputs(
        dossier_run=dossier_run,
        dossier_inter=dossier_inter,
        temps_etapes=temps_etapes,
        segformer_actif=REGLAGES["segformer"],
        utiliser_3d=REGLAGES["utiliser_3d"],
        duree_s=duree_totale,
    )

    print(f"\n{'=' * 70}\n Terminé en {duree_totale:.2f} s ! Résultats dans : {dossier_run}\n{'=' * 70}")
    return dossier_run


if __name__ == "__main__":
    main()
