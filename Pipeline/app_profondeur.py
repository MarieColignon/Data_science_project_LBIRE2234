# -*- coding: utf-8 -*-
"""
PIPELINE PRINCIPAL 3D (Depth Anything V2 + SegFormer-B5 + Rails + Gabarit 2D + SIG + Leaflet)
===========================================================================================
- Output final (sorties_analyse_profondeur/ -> vidéo MP4) : propre, gabarit 3D rouge vif
- Output intermédiaire (output_profondeur/visuels_gabarit_2d/ -> intermediaires/06_gabarit_2d_et_3d/visuels_gabarit_2d/) :
  couloir 2D bleu-cyan translucide + encadrement mauve vif sur les objets/déchets du Gabarit 2D
- Ordre SIG garanti : génération des Shapefiles (.shp) AVANT le Dashboard HTML Leaflet
- Lecture prioritaire du CSV GPS depuis le dossier de base (BASE_DIR)
- Mesure précise des temps d'exécution par sous-module (`timings`)
"""

import os
import sys
import re
import glob
import json
import time
import cv2
import numpy as np
import pandas as pd
from PIL import Image as PILImage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from labels_config import categoriser_classe
from tracking import DynamicObjectTracker
from app_corrige import (
    ECARTEMENT_RAILS_M,
    VITESSE_KMH,
    VITESSE_MS,
    PK_DEPART_KM,
    PROFIL_HEXAGONE,
    NOM_GABARIT_1,
    MARGES_ZONES_RISQUE,
    ZONES_GABARIT_INVISIBLES,
    SEUIL_VITESSE_MOUVEMENT_MS,
    SEUIL_IOU_MEME_OBJET,
    SEUIL_DIST_PX_MEME_OBJET,
    tri_naturel,
    lire_image_unicode,
    resoudre_chemin_csv,
    resoudre_dossier,
    extraire_points_rail,
    calculer_iou,
    _lire_detections_frame,
    construire_zones_risque,
    exporter_png_rectiligne,
    exporter_dashboard_interactif,
)
from scene_segmentation import (
    SceneSegmenter,
    extraire_masques_binaires,
    sauver_zones,
)
from geometrie_3D import (
    PORTEE_MAX_3D_M,
    charger_carte_disparite,
    calibrer_scene_3d_sur_rails,
    analyser_masque_semantique_3d,
)
from rapport_html_3D import exporter_dashboard_interactif_3d
from export_sig_3D import exporter_png_rectiligne_3d, exporter_shapefiles_gps_3d
from graphe_evolution_objet import generer_graphe_evolution_objets
from gabarit_2d import (
    Gabarit2D,
    ObjectDetector as SegInstanceDetector,
    rail_corridor,
    export_csv as export_gabarit_2d_csv,
)

DOSSIER_SORTIE_PROF = os.path.join(BASE_DIR, "output_profondeur")
DOSSIER_ANALYSE_IMG_PROF = os.path.join(BASE_DIR, "sorties_analyse_profondeur")
DOSSIER_CARTES_EXISTANTES = os.path.join(BASE_DIR, "output", "cartes_profondeur")
DOSSIER_SEGMENTATION = os.path.join(DOSSIER_SORTIE_PROF, "segmentation_scene")

os.makedirs(DOSSIER_SORTIE_PROF, exist_ok=True)
os.makedirs(DOSSIER_ANALYSE_IMG_PROF, exist_ok=True)

# --- Drapeaux et paramètres pilotables dynamiquement par main.py / app.py ---
CARTES_PROFONDEUR = True
GABARIT_2D_SOL = True
MASQUE_VEGETATION = True
MASQUE_HABITATION = True
MASQUE_INFRASTRUCTURE = True
EVOLUTION_TEMPORELLE = True
PAYS_ISO3 = "NGA"
CHEMIN_GPS_CSV = None


def _trouver_fichier_gps(dossier_dataset=""):
    """Recherche le fichier CSV GPS sans jamais lever FileNotFoundError."""
    from pathlib import Path

    dossiers = [
        Path(BASE_DIR),
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    if dossier_dataset:
        p_ds = Path(dossier_dataset).resolve()
        dossiers.extend([p_ds, p_ds.parent, p_ds.parent.parent])

    candidats = []
    if CHEMIN_GPS_CSV:
        candidats.append(Path(CHEMIN_GPS_CSV))

    for d in dossiers:
        for nom in ("donnees_gps_video.csv", "donnees_video_180_secondes.csv"):
            candidats.append(d / nom)
            candidats.append(d / "data" / nom)
            candidats.append(d / "input" / nom)

    for p in candidats:
        try:
            if p and p.is_file():
                return str(p.resolve())
        except OSError:
            continue

    print(f"[DEBUG-GPS] Introuvable. BASE_DIR={BASE_DIR} | CWD={os.getcwd()} | CHEMIN_GPS_CSV={CHEMIN_GPS_CSV}")
    return None


def _charger_manifeste_preprocessing(dossier_dataset):
    """Lit extraction.json et frames_info.csv pour aligner exactement les identifiants Gabarit2D."""
    video_nom = os.path.basename(os.path.abspath(dossier_dataset))
    ext_json = os.path.join(dossier_dataset, "extraction.json")
    if os.path.isfile(ext_json):
        try:
            with open(ext_json, encoding="utf-8") as f:
                meta = json.load(f)
            video_nom = meta.get("video", video_nom)
        except Exception:
            pass

    infos_par_frame = {}
    csv_info = os.path.join(dossier_dataset, "frames_info.csv")
    if os.path.isfile(csv_info):
        try:
            df_inf = pd.read_csv(csv_info, sep=";")
            for _, row in df_inf.iterrows():
                infos_par_frame[str(row["frame"])] = {
                    "video": video_nom,
                    "frame": str(row["frame"]),
                    "frame_video": int(row["frame_video"]),
                    "temps_s": str(row["temps_s"]),
                    "time_basis": "frame_index_divided_by_fps",
                }
        except Exception:
            pass
    return video_nom, infos_par_frame


def _construire_rails_payload_2d(u_centre, v_centre, w_px, W, H, meta_frame):
    """Convertit les points de rail de la frame au format attendu par Gabarit2D.analyze()."""
    ordre = np.argsort(v_centre)
    y_sorted = np.round(v_centre[ordre]).astype(int)
    u_sorted = u_centre[ordre]
    w_sorted = w_px[ordre]

    rows_rails = []
    seen_y = set()
    for y_val, uc, wp in zip(y_sorted, u_sorted, w_sorted):
        if y_val in seen_y or not (0 <= y_val < H):
            continue
        seen_y.add(y_val)
        xg = float(np.clip(uc - 0.5 * wp, 0.0, W - 2.0))
        xd = float(np.clip(uc + 0.5 * wp, xg + 1.0, W - 1.0))
        rows_rails.append({
            "segment_id": 0,
            "y": int(y_val),
            "valid": 1,
            "x_rail_gauche": xg,
            "x_rail_droit": xd,
            "x_centre": 0.5 * (xg + xd),
        })

    return {
        "image_width": int(W),
        "image_height": int(H),
        "metadata": meta_frame,
        "rows": rows_rails,
    }


def _resumer_gabarit_2d(res_2d, nb_objets_yolo=0):
    """Agrège les résultats d'une frame Gabarit2D + somme des objets détectés."""
    corridor_px = int(res_2d["rail_summary"]["corridor_pixel_count"])
    overlap_total = 0
    overlap_veg = 0
    overlap_infra = 0
    overlap_objets = 0
    nb_masques_2d_actifs = 0
    nb_objets_2d_recouvrement = 0
    statuts = set()

    for r in res_2d["rows"]:
        if r.get("duplicate_suppressed"):
            continue
        if r.get("frame_status") != "no_object_observation":
            nb_masques_2d_actifs += 1
        ov = r.get("overlap_pixel_count") or 0
        if ov > 0:
            nb_objets_2d_recouvrement += 1
        overlap_total += int(ov)
        cname = r.get("class_name", "")
        if cname == "vegetation":
            overlap_veg += int(ov)
        elif cname in ("infrastructure", "constructions"):
            overlap_infra += int(ov)
        else:
            overlap_objets += int(ov)
        if r.get("relation_2d"):
            statuts.add(r["relation_2d"])

    if "overlap_observed" in statuts:
        statut_global = "overlap_observed"
    elif "no_overlap_observed" in statuts:
        statut_global = "no_overlap_observed"
    else:
        statut_global = "indeterminate"

    ratio_pct = (overlap_total / float(corridor_px) * 100.0) if corridor_px > 0 else 0.0
    return {
        "g2d_corridor_px": corridor_px,
        "g2d_nb_masques_2d": nb_masques_2d_actifs,
        "g2d_nb_recouvrements": nb_objets_2d_recouvrement,
        "g2d_overlap_total_px": overlap_total,
        "g2d_overlap_veg_px": overlap_veg,
        "g2d_overlap_infra_px": overlap_infra,
        "g2d_overlap_objets_px": overlap_objets,
        "g2d_overlap_ratio_pct": round(ratio_pct, 2),
        "g2d_statut": statut_global,
        "nb_objets_detectes_frame": int(nb_objets_yolo),
    }


def _sauver_visuel_intermediaire_gabarit_2d(
    img_base, corridor_mask_2d, objets_2d, bilan_2d, dossier_visuels_2d, nom_frame
):
    """
    Génère une image de contrôle strictement intermédiaire (jamais dans la vidéo finale) :
    - Couloir 2D des rails teinté en bleu-cyan translucide
    - Cadres et contours MAUVES VIFS (255, 0, 220) autour des objets/déchets détectés par Gabarit2D
    """
    vis = img_base.copy()

    if corridor_mask_2d is not None and np.any(corridor_mask_2d):
        teinte = vis.copy()
        teinte[corridor_mask_2d] = [255, 220, 0]  # Cyan clair en BGR
        cv2.addWeighted(teinte, 0.30, vis, 0.70, 0, vis)
        contours_c, _ = cv2.findContours(
            corridor_mask_2d.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours_c, -1, (255, 200, 0), 2)

    couleur_mauve = (255, 0, 220)  # Mauve vif en BGR

    for obj in objets_2d:
        if obj.get("duplicate_suppressed"):
            continue
        if obj.get("model_source") == "segformer_b5":
            continue

        m_obj = obj["mask"].astype(np.uint8)
        touche_2d = bool(corridor_mask_2d is not None and np.any(obj["mask"] & corridor_mask_2d))

        contours_o, _ = cv2.findContours(m_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours_o, -1, couleur_mauve, 2)

        x_b, y_b, w_b, h_b = cv2.boundingRect(m_obj)
        if w_b > 0 and h_b > 0:
            epaisseur = 3 if touche_2d else 2
            cv2.rectangle(vis, (x_b, y_b), (x_b + w_b, y_b + h_b), couleur_mauve, epaisseur)
            nom_cls = str(obj.get("class_name", "objet"))
            score = obj.get("confidence_score")
            score_txt = f" {score:.2f}" if score is not None else ""
            etat_txt = " [SUR GABARIT 2D]" if touche_2d else " [Hors 2D]"
            cv2.putText(
                vis,
                f"{nom_cls}{score_txt}{etat_txt}",
                (x_b, max(22, y_b - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                couleur_mauve,
                2,
            )

    cv2.putText(
        vis,
        f"GABARIT 2D (Intermediaire) | Statut: {bilan_2d['g2d_statut']} ({bilan_2d['g2d_overlap_ratio_pct']:.1f}%)",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 220, 0),
        2,
    )

    os.makedirs(dossier_visuels_2d, exist_ok=True)
    out_path = os.path.join(dossier_visuels_2d, f"gabarit_2d_{nom_frame}.jpg")
    ok_enc, buf = cv2.imencode(".jpg", vis)
    if ok_enc:
        buf.tofile(out_path)


def traiter_donnees_profondeur(
    nom_csv="trajectoire_video_3min",
    dossier_dataset="dataset",
    dossier_cartes=DOSSIER_CARTES_EXISTANTES,
    nb_frames_max=180,
    mode_detection="yolo_txt",
    intervalle_redetection_dino=5,
    utiliser_segformer_live=True,
    dossier_segmentation=DOSSIER_SEGMENTATION,
    public_seg_model=None,
    litter_seg_model=None,
):
    t_debut_global = time.perf_counter()
    temps_profondeur = 0.0
    temps_segformer = 0.0
    temps_gabarit_3d = 0.0
    temps_gabarit_2d = 0.0
    temps_tracking_yolo = 0.0
    temps_sig_dashboard = 0.0

    chemin_csv = resoudre_chemin_csv(nom_csv)
    if chemin_csv is None:
        raise FileNotFoundError(f"Fichier CSV de trajectoire rails introuvable : {nom_csv}")
    print(f"[INFO-3D] Trajectoire rails chargée depuis : {chemin_csv}")
    df_trajectoire = pd.read_csv(chemin_csv)

    detector = None
    if mode_detection == "grounding_dino":
        from detection import ObjectDetector
        detector = ObjectDetector()

    segmenter = None
    if utiliser_segformer_live:
        segmenter = SceneSegmenter()
        print(f"[INFO-3D] SegFormer-B5 initialisé sur {segmenter.device}")

    analyse_gabarit_2d = Gabarit2D() if GABARIT_2D_SOL else None
    seg_instances_detector = None
    if GABARIT_2D_SOL:
        if public_seg_model and os.path.isfile(public_seg_model):
            litter_valide = litter_seg_model if (litter_seg_model and os.path.isfile(litter_seg_model)) else None
            seg_instances_detector = SegInstanceDetector(public_seg_model, litter_model=litter_valide)
            print(f"[INFO-2D] Détecteur de silhouettes 2D chargé : {public_seg_model} (dechets={litter_valide})")
        else:
            print(f"[INFO-2D] Modèle de segmentation d'instances absent ({public_seg_model}) : Gabarit2D utilisera les masques SegFormer.")
    else:
        print("[INFO-2D] Gabarit 2D désactivé (GABARIT_2D_SOL=False).")

    if not CARTES_PROFONDEUR:
        print("[INFO-3D] Calcul Depth Anything V2 désactivé (CARTES_PROFONDEUR=False) : utilisation d'un gradient vertical calibré sur les rails.")

    depth_fallback = None
    dossier_dataset = resoudre_dossier(dossier_dataset)
    video_nom_manifeste, infos_manifeste = _charger_manifeste_preprocessing(dossier_dataset)
    dir_images = os.path.join(dossier_dataset, "images")
    dir_labels = os.path.join(dossier_dataset, "labels")

    fichiers_img = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        fichiers_img.extend(glob.glob(os.path.join(dir_images, ext)))
    fichiers_img = sorted(fichiers_img, key=tri_naturel)

    nb_total = min(len(fichiers_img), nb_frames_max) if fichiers_img else nb_frames_max
    frames_data = []
    trajectoires_objets_log = []
    resultats_gabarit_2d_stream = []

    previous_tracked_objects = []
    next_global_id = 1
    historique_objets = {}

    optical_tracker = DynamicObjectTracker()
    prev_gray = None

    noms_3_gabarits = [NOM_GABARIT_1] + [z[0] for z in MARGES_ZONES_RISQUE]
    historique_veg_zones = {g: {"frames": [], "secs": [], "pks": [], "pct_max": 0.0} for g in noms_3_gabarits}
    historique_infra_zones = {g: {"frames": [], "secs": [], "pks": [], "pct_max": 0.0} for g in noms_3_gabarits}

    nb_cartes_chargees = 0
    dir_cartes_out = os.path.join("output_profondeur", "cartes_profondeur")
    dir_visuels_2d_inter = os.path.join("output_profondeur", "visuels_gabarit_2d")
    if CARTES_PROFONDEUR:
        os.makedirs(dir_cartes_out, exist_ok=True)
    if GABARIT_2D_SOL:
        os.makedirs(dir_visuels_2d_inter, exist_ok=True)

    for i in range(nb_total):
        sec = i
        dist_m = sec * VITESSE_MS
        pk_km = PK_DEPART_KM + (dist_m / 1000.0)
        pk_str = f"PK {int(pk_km)}+{int(round((pk_km - int(pk_km)) * 1000.0)):03d}"

        if fichiers_img and i < len(fichiers_img):
            img_path = fichiers_img[i]
            nom_frame = os.path.splitext(os.path.basename(img_path))[0]
        else:
            nom_frame = f"frame_{sec:04d}"
            img_path = os.path.join(dir_images, f"{nom_frame}.jpg")

        txt_candidates = glob.glob(os.path.join(dir_labels, f"*{nom_frame}*.txt"))
        label_path = txt_candidates[0] if txt_candidates else os.path.join(dir_labels, f"{nom_frame}.txt")

        chiffres = re.findall(r"\d+", nom_frame)
        sec_id = int(chiffres[-1]) if chiffres else i

        meta_frame_2d = infos_manifeste.get(nom_frame, {
            "video": video_nom_manifeste,
            "frame": nom_frame,
            "frame_video": sec_id,
            "temps_s": f"{float(sec):.3f}",
            "time_basis": "provided_by_pipeline",
        })

        collision = False
        zone_alerte_max = "Dégagé"
        intrusion_pct = 0.0
        nb_personnes = nb_voitures = nb_animaux = 0
        pct_veg_frame = pct_infra_frame = 0.0
        collision_labels = []
        img_annot_path = ""
        current_tracked_objects = []
        bilan_2d = {
            "g2d_corridor_px": 0,
            "g2d_nb_masques_2d": 0,
            "g2d_nb_recouvrements": 0,
            "g2d_overlap_total_px": 0,
            "g2d_overlap_veg_px": 0,
            "g2d_overlap_infra_px": 0,
            "g2d_overlap_objets_px": 0,
            "g2d_overlap_ratio_pct": 0.0,
            "g2d_statut": "indeterminate",
            "nb_objets_detectes_frame": 0,
        }

        img = lire_image_unicode(img_path) if os.path.exists(img_path) else None
        if img is not None:
            img_originale = img.copy()
            H, W = img.shape[:2]
            curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            optical_tracker.set_frame_size(W, H)

            # =================================================================
            # 1. CARTE DE PROFONDEUR (Depth Anything V2 ou repli rapide)
            # =================================================================
            t0_prof = time.perf_counter()
            raw_disp_map = charger_carte_disparite(nom_frame, W, H, dossier_cartes=dossier_cartes)
            if raw_disp_map is not None:
                nb_cartes_chargees += 1
            elif not CARTES_PROFONDEUR:
                y_grid = np.linspace(0.05, 1.0, H, dtype=np.float32)[:, None]
                raw_disp_map = np.repeat(y_grid, W, axis=1)
            else:
                if depth_fallback is None:
                    from depth_estimator import DepthEstimator
                    depth_fallback = DepthEstimator()
                pil_rgb = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                raw_disp_map = depth_fallback.predict(pil_rgb, out_width=W, out_height=H)

            if CARTES_PROFONDEUR:
                npy_out = os.path.join(dir_cartes_out, f"profondeur_{nom_frame}.npy")
                jpg_out = os.path.join(dir_cartes_out, f"profondeur_{nom_frame}.jpg")
                if not os.path.exists(npy_out):
                    np.save(npy_out, raw_disp_map.astype(np.float32))
                if not os.path.exists(jpg_out):
                    disp_norm = cv2.normalize(raw_disp_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_INFERNO)
                    ok_enc, buf_img = cv2.imencode(".jpg", disp_color)
                    if ok_enc:
                        buf_img.tofile(jpg_out)
            temps_profondeur += time.perf_counter() - t0_prof

            pistes_optiques = optical_tracker.update(prev_gray, curr_gray) if (prev_gray is not None and len(optical_tracker.tracks) > 0) else []
            u_centre, v_centre, w_px, focale = extraire_points_rail(df_trajectoire, sec_id, W, H)

            if u_centre is not None and len(u_centre) >= 2:
                # =============================================================
                # 2. CALIBRATION 3D SUR LES RAILS
                # =============================================================
                t0_3d = time.perf_counter()
                scene_3d = calibrer_scene_3d_sur_rails(u_centre, v_centre, w_px, focale, raw_disp_map, W, H)

                echelle_px_m = w_px / ECARTEMENT_RAILS_M
                sections_2d = [
                    np.array([[uc + (u_l * ech), vc - (v_l * ech)] for (u_l, v_l) in PROFIL_HEXAGONE], dtype=np.int32)
                    for uc, vc, ech in zip(u_centre, v_centre, echelle_px_m)
                ]

                overlay = img.copy()
                nb_s = len(sections_2d)

                # Gabarit 3D tracé en ROUGE VIF (BGR : 0, 0, 255)
                for idx_s in range(0, nb_s, max(1, nb_s // 12)):
                    cv2.polylines(overlay, [sections_2d[idx_s]], isClosed=True, color=(0, 0, 255), thickness=2)
                for sommet_idx in [0, 2, 3, 5]:
                    ligne = np.array([sections_2d[k][sommet_idx] for k in range(nb_s)], dtype=np.int32)
                    cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 0, 255), thickness=3)
                temps_gabarit_3d += time.perf_counter() - t0_3d

                # =============================================================
                # 3. SEGMENTATION SEGFORMER (Végétation, Infra, Constructions)
                # =============================================================
                t0_seg = time.perf_counter()
                masques_scene = {}
                if segmenter is not None:
                    pil_rgb = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    zones_seg = segmenter.detect(pil_rgb, target_size=(H, W), depth_map=raw_disp_map)
                    sauver_zones(zones_seg, dossier_segmentation, nom_frame, (H, W))
                    masques_scene = extraire_masques_binaires(zones_seg, (H, W))
                elif dossier_segmentation:
                    for grp in ("vegetation", "infrastructure", "constructions"):
                        m_path = os.path.join(dossier_segmentation, f"masks_{grp}", f"{nom_frame}.png")
                        if os.path.exists(m_path):
                            m_img = lire_image_unicode(m_path, cv2.IMREAD_GRAYSCALE)
                            if m_img is not None:
                                masques_scene[grp] = cv2.resize(m_img, (W, H)) if m_img.shape[:2] != (H, W) else m_img
                temps_segformer += time.perf_counter() - t0_seg

                # =============================================================
                # 3b. ANALYSE GABARIT 2D + VISUEL INTERMÉDIAIRE
                # =============================================================
                if GABARIT_2D_SOL and analyse_gabarit_2d is not None:
                    t0_2d = time.perf_counter()
                    rails_payload_2d = _construire_rails_payload_2d(u_centre, v_centre, w_px, W, H, meta_frame_2d)
                    if len(rails_payload_2d["rows"]) >= 2:
                        corridor_mask_2d, _, _ = rail_corridor(rails_payload_2d)

                        objets_2d = []
                        context_2d = {}
                        if seg_instances_detector is not None:
                            img_rgb_arr = cv2.cvtColor(img_originale, cv2.COLOR_BGR2RGB)
                            det_inst = seg_instances_detector.detect(img_rgb_arr, rails_payload_2d)
                            objets_2d.extend(det_inst["objects"])
                            context_2d = det_inst["context"]

                        for nom_grp, actif_grp in [
                            ("vegetation", MASQUE_VEGETATION),
                            ("infrastructure", MASQUE_INFRASTRUCTURE),
                            ("constructions", MASQUE_HABITATION),
                        ]:
                            if not actif_grp:
                                continue
                            m_grp = masques_scene.get(nom_grp)
                            if m_grp is not None and cv2.countNonZero(m_grp) > 0:
                                objets_2d.append({
                                    "mask": (m_grp > 0),
                                    "class_name": nom_grp,
                                    "model_source": "segformer_b5",
                                })

                        res_2d = analyse_gabarit_2d.analyze(
                            rails_payload_2d,
                            {"objects": objets_2d, "context": context_2d},
                        )
                        resultats_gabarit_2d_stream.append(res_2d)
                        bilan_2d = _resumer_gabarit_2d(res_2d)

                        _sauver_visuel_intermediaire_gabarit_2d(
                            img_originale,
                            corridor_mask_2d,
                            objets_2d,
                            bilan_2d,
                            dir_visuels_2d_inter,
                            nom_frame,
                        )
                    temps_gabarit_2d += time.perf_counter() - t0_2d

                # =============================================================
                # 3c. ÉVALUATION 3D DES MASQUES SÉMANTIQUES
                # =============================================================
                t0_sem_3d = time.perf_counter()
                mask_veg = masques_scene.get("vegetation") if MASQUE_VEGETATION else None
                if mask_veg is not None:
                    pct_veg_frame = (cv2.countNonZero(mask_veg) / float(H * W)) * 100.0
                    col_veg, zone_veg, pct_veg_col, masque_rouge_veg = analyser_masque_semantique_3d(
                        mask_veg, scene_3d, H, W, hauteur_min_m=0.35
                    )
                    overlay[mask_veg > 0] = [0, 200, 0]
                    if cv2.countNonZero(masque_rouge_veg) > 0:
                        overlay[masque_rouge_veg > 0] = [0, 0, 255]

                    if zone_veg is not None:
                        hv = historique_veg_zones[zone_veg]
                        deja_vu_v = (len(hv["frames"]) > 0 and hv["frames"][-1] == i - 1)
                        hv["frames"].append(i); hv["secs"].append(sec); hv["pks"].append(pk_str)
                        hv["pct_max"] = max(hv["pct_max"], pct_veg_col)
                        if col_veg:
                            collision = True
                            zone_alerte_max = NOM_GABARIT_1
                            intrusion_pct = max(intrusion_pct, pct_veg_col)
                            collision_labels.append(f"Végétation{' (suite)' if deja_vu_v else ' (NOUVEAU)'}")
                        elif zone_alerte_max != NOM_GABARIT_1 and (zone_alerte_max == "Dégagé" or "Warning" in zone_veg):
                            zone_alerte_max = zone_veg

                mask_infra = masques_scene.get("infrastructure") if MASQUE_INFRASTRUCTURE else None
                mask_const = masques_scene.get("constructions") if MASQUE_HABITATION else None
                mask_bati_total = None
                if mask_infra is not None and mask_const is not None:
                    mask_bati_total = cv2.bitwise_or(mask_infra, mask_const)
                else:
                    mask_bati_total = mask_infra if mask_infra is not None else mask_const

                if mask_bati_total is not None:
                    pct_infra_frame = (cv2.countNonZero(mask_bati_total) / float(H * W)) * 100.0
                    col_inf, zone_inf, pct_inf_col, masque_rouge_inf = analyser_masque_semantique_3d(
                        mask_bati_total, scene_3d, H, W, hauteur_min_m=0.50
                    )
                    if mask_infra is not None:
                        overlay[mask_infra > 0] = [255, 80, 0]
                    if mask_const is not None:
                        overlay[mask_const > 0] = [0, 140, 255]
                    if cv2.countNonZero(masque_rouge_inf) > 0:
                        overlay[masque_rouge_inf > 0] = [0, 0, 255]

                    if zone_inf is not None:
                        hi = historique_infra_zones[zone_inf]
                        deja_vu_i = (len(hi["frames"]) > 0 and hi["frames"][-1] == i - 1)
                        hi["frames"].append(i); hi["secs"].append(sec); hi["pks"].append(pk_str)
                        hi["pct_max"] = max(hi["pct_max"], pct_inf_col)
                        if col_inf:
                            collision = True
                            zone_alerte_max = NOM_GABARIT_1
                            intrusion_pct = max(intrusion_pct, pct_inf_col)
                            collision_labels.append(f"Infra/Bâti{' (suite)' if deja_vu_i else ' (NOUVEAU)'}")
                        elif zone_alerte_max != NOM_GABARIT_1 and (zone_alerte_max == "Dégagé" or "Warning" in zone_inf):
                            zone_alerte_max = zone_inf

                cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
                temps_gabarit_3d += time.perf_counter() - t0_sem_3d

                # =============================================================
                # 4. DÉTECTION YOLO / DINO + TRACKING + FILTRAGE 3D
                # =============================================================
                t0_trk = time.perf_counter()
                doit_detecter = (
                    (mode_detection == "yolo_txt" and os.path.exists(label_path))
                    or (mode_detection == "grounding_dino" and (i % max(1, intervalle_redetection_dino) == 0 or not pistes_optiques))
                )

                detections_frame = []
                source_det = "OpticalFlow"
                if doit_detecter:
                    detections_frame = _lire_detections_frame(img, label_path, mode_detection=mode_detection, detector=detector)
                    source_det = "DINO" if mode_detection == "grounding_dino" else "YOLO"
                elif pistes_optiques:
                    for tr in pistes_optiques:
                        cls_id = tr.get("cls_id", -1)
                        lbl = tr.get("label", "objet")
                        detections_frame.append({
                            "cls_id": cls_id, "label": lbl,
                            "type_str": categoriser_classe(cls_id=cls_id, label=lbl),
                            "score": tr.get("score", 1.0),
                            "bbox": [int(round(v)) for v in tr["bbox"]],
                            "forced_id": tr.get("id"),
                            "dx": tr.get("dx", 0.0), "dy": tr.get("dy", 0.0), "scale": tr.get("scale", 1.0),
                        })

                if detections_frame:
                    opt_by_id = {tr["id"]: tr for tr in pistes_optiques}
                    m_danger_3d = scene_3d["masques_3d"][NOM_GABARIT_1]

                    for det in detections_frame:
                        type_str = det["type_str"]
                        if type_str == "Personne": nb_personnes += 1
                        elif type_str == "Voiture": nb_voitures += 1
                        elif type_str == "Animal": nb_animaux += 1

                        xmin, ymin, xmax, ymax = det["bbox"]
                        x1c, y1c = max(0, xmin), max(0, ymin)
                        x2c, y2c = min(W, xmax), min(H, ymax)
                        bw, bh = x2c - x1c, y2c - y1c
                        if bw <= 4 or bh <= 4:
                            continue

                        cx1, cx2 = x1c + int(round(0.25 * bw)), max(x1c + 1, x2c - int(round(0.25 * bw)))
                        cy1, cy2 = y1c + int(round(0.25 * bh)), max(y1c + 1, y2c - int(round(0.20 * bh)))

                        Z_m = float(np.median(scene_3d["D_map"][cy1:cy2, cx1:cx2]))
                        X_m = float(np.median(scene_3d["X_3d"][cy1:cy2, cx1:cx2]))

                        D_sub = scene_3d["D_map"][y1c:y2c, x1c:x2c]
                        fg_mask = np.abs(D_sub - Z_m) <= 1.8
                        fg_total_px = max(1, int(np.sum(fg_mask)))

                        in_danger_px = int(np.sum(m_danger_3d[y1c:y2c, x1c:x2c] & fg_mask))
                        pct = (in_danger_px / float(fg_total_px)) * 100.0
                        col_obj = (Z_m <= PORTEE_MAX_3D_M) and (in_danger_px >= 12) and (pct >= 2.0)

                        zone_touchee = None
                        if not col_obj and Z_m <= PORTEE_MAX_3D_M:
                            for nom_zone, _, couleur_zone in ZONES_GABARIT_INVISIBLES:
                                m_z = scene_3d["masques_3d"][nom_zone]
                                in_z_px = int(np.sum(m_z[y1c:y2c, x1c:x2c] & fg_mask))
                                if in_z_px >= 12 and (in_z_px / float(fg_total_px)) >= 0.02:
                                    zone_touchee = (nom_zone, couleur_zone)
                                    break

                        current_tracked_objects.append({
                            "bbox": [x1c, y1c, x2c, y2c],
                            "center": ((x1c + x2c) // 2, (y1c + y2c) // 2),
                            "pos_3d": (X_m, Z_m),
                            "cls_id": det["cls_id"], "label": det["label"], "type_str": type_str,
                            "score": det["score"], "collision": col_obj,
                            "zone": NOM_GABARIT_1 if col_obj else (zone_touchee[0] if zone_touchee else None),
                            "zone_couleur": (0, 0, 255) if col_obj else (zone_touchee[1] if zone_touchee else (0, 255, 0)),
                            "pct": round(min(100.0, pct), 1) if col_obj else 0.0,
                            "assigned_id": det.get("forced_id"),
                            "dx_px": det.get("dx", 0.0), "dy_px": det.get("dy", 0.0), "scale": det.get("scale", 1.0),
                            "source": source_det, "vitesse_reelle_kmh": 0.0, "est_en_mouvement": False,
                        })

                    paires_candidates = []
                    for cur_idx, cur in enumerate(current_tracked_objects):
                        if cur["assigned_id"] is not None:
                            continue
                        for prev_idx, prev in enumerate(previous_tracked_objects):
                            if cur["cls_id"] != prev["cls_id"]:
                                continue
                            prev_id = prev["assigned_id"]
                            ref_bbox = opt_by_id[prev_id]["bbox"] if prev_id in opt_by_id else prev["bbox"]
                            iou = calculer_iou(cur["bbox"], ref_bbox)
                            dist_px = np.hypot(cur["center"][0] - 0.5 * (ref_bbox[0] + ref_bbox[2]),
                                               cur["center"][1] - 0.5 * (ref_bbox[1] + ref_bbox[3]))
                            if iou >= SEUIL_IOU_MEME_OBJET or dist_px <= SEUIL_DIST_PX_MEME_OBJET:
                                paires_candidates.append((iou * 2.0 + max(0.0, 1.0 - dist_px / SEUIL_DIST_PX_MEME_OBJET), cur_idx, prev_idx))

                    paires_candidates.sort(key=lambda x: x[0], reverse=True)
                    cur_associes, prev_associes = set(), set()
                    for _, cur_idx, prev_idx in paires_candidates:
                        if cur_idx in cur_associes or prev_idx in prev_associes:
                            continue
                        cur_associes.add(cur_idx); prev_associes.add(prev_idx)
                        cur, prev = current_tracked_objects[cur_idx], previous_tracked_objects[prev_idx]
                        obj_id = prev["assigned_id"]
                        cur["assigned_id"] = obj_id
                        vitesse_reelle_ms = np.hypot(cur["pos_3d"][0] - prev["pos_3d"][0], (cur["pos_3d"][1] - prev["pos_3d"][1]) + VITESSE_MS)
                        cur["vitesse_reelle_kmh"] = vitesse_reelle_ms * 3.6
                        cur["est_en_mouvement"] = vitesse_reelle_ms >= SEUIL_VITESSE_MOUVEMENT_MS

                    for cur in current_tracked_objects:
                        if cur["assigned_id"] is None:
                            cur["assigned_id"] = next_global_id; next_global_id += 1
                        else:
                            next_global_id = max(next_global_id, int(cur["assigned_id"]) + 1)

                    if doit_detecter:
                        optical_tracker.reset_from_detections(
                            curr_gray,
                            [{"id": o["assigned_id"], "label": o["label"], "cls_id": o["cls_id"], "score": o["score"], "bbox": o["bbox"]} for o in current_tracked_objects],
                            keep_ids=True,
                        )

                    for obj in current_tracked_objects:
                        obj_id = obj["assigned_id"]
                        if obj_id not in historique_objets:
                            historique_objets[obj_id] = {
                                "id": obj_id, "type": obj["type_str"], "label": obj["label"],
                                "frames_vues": [], "pks_vues": [], "zones_touchees": set(),
                                "frames_par_zone": {g: [] for g in noms_3_gabarits},
                                "pks_par_zone": {g: [] for g in noms_3_gabarits},
                                "frames_collision": [], "secs_collision": [], "pks_collision": [],
                                "pct_max": 0.0, "est_mobile": False,
                            }
                        hist = historique_objets[obj_id]
                        hist["frames_vues"].append(i); hist["pks_vues"].append(pk_str)
                        if obj["est_en_mouvement"]: hist["est_mobile"] = True

                        if obj["zone"] is not None:
                            hist["zones_touchees"].add(obj["zone"])
                            hist["frames_par_zone"][obj["zone"]].append(i)
                            hist["pks_par_zone"][obj["zone"]].append(pk_str)

                        if obj["collision"]:
                            deja_vu = len(hist["frames_collision"]) > 0
                            hist["frames_collision"].append(i); hist["secs_collision"].append(sec); hist["pks_collision"].append(pk_str)
                            hist["pct_max"] = max(hist["pct_max"], obj["pct"])
                            collision = True
                            zone_alerte_max = NOM_GABARIT_1
                            intrusion_pct = max(intrusion_pct, obj["pct"])
                            collision_labels.append(f"ID:{obj_id} {obj['type_str']}{' (suite)' if deja_vu else ' (NOUVEAU)'}")
                        elif obj["zone"] is not None and zone_alerte_max != NOM_GABARIT_1 and (zone_alerte_max == "Dégagé" or "Warning" in obj["zone"]):
                            zone_alerte_max = obj["zone"]

                        trajectoires_objets_log.append({
                            "sec_video": sec, "frame": nom_frame, "pk": pk_str, "obj_id": obj_id,
                            "label": obj["label"], "categorie": obj["type_str"], "source": obj["source"],
                            "X_3d_m": round(obj["pos_3d"][0], 2), "Z_3d_m": round(obj["pos_3d"][1], 2),
                            "vitesse_kmh": round(obj["vitesse_reelle_kmh"], 1),
                            "zone_alerte": obj["zone"] if obj["zone"] else "Hors_gabarit",
                            "intrusion_pct": round(obj["pct"], 1),
                        })

                        xmin, ymin, xmax, ymax = [int(round(v)) for v in obj["bbox"]]
                        col_box = tuple(int(c) for c in obj["zone_couleur"])
                        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), col_box, 2)
                        tag = f"ID:{obj_id} {obj['label']} ({obj['pos_3d'][1]:.1f}m)"
                        if obj["collision"]: tag += f" | DANGER 3D {obj['pct']:.0f}%"
                        elif obj["zone"] is not None: tag += f" | {obj['zone'].upper()}"
                        cv2.putText(img, tag, (xmin, max(22, ymin - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_box, 2)

                    previous_tracked_objects = current_tracked_objects
                else:
                    previous_tracked_objects = []
                temps_tracking_yolo += time.perf_counter() - t0_trk

                bilan_2d["nb_objets_detectes_frame"] = len(current_tracked_objects)

                os.makedirs("sorties_analyse_profondeur", exist_ok=True)
                out_img_name = f"resultat_3d_{nom_frame}.jpg"
                out_img_path = os.path.join("sorties_analyse_profondeur", out_img_name)
                ok_enc, buf_out = cv2.imencode(".jpg", img)
                if ok_enc:
                    buf_out.tofile(out_img_path)
                img_annot_path = f"../sorties_analyse_profondeur/{out_img_name}"

            prev_gray = curr_gray

        frames_data.append({
            "sec": sec, "frame_nom": nom_frame, "dist_m": round(dist_m, 1), "pk": pk_str,
            "collision": collision, "zone_alerte": zone_alerte_max,
            "collision_type": " + ".join(collision_labels) if collision else zone_alerte_max,
            "intrusion_pct": round(intrusion_pct, 1),
            "nb_personnes": nb_personnes, "nb_voitures": nb_voitures, "nb_animaux": nb_animaux,
            "pct_vegetation": round(pct_veg_frame, 1),
            "pct_infrastructure": round(pct_infra_frame, 1),
            **bilan_2d,
            "img_path": img_annot_path,
        })

    print(f"[INFO-3D] Cartes de profondeur réutilisées : {nb_cartes_chargees}/{nb_total}")

    os.makedirs("output_profondeur", exist_ok=True)
    df_frames_final = pd.DataFrame(frames_data)
    df_frames_final.to_csv(os.path.join("output_profondeur", "frames_resultats_3d.csv"), index=False, encoding="utf-8-sig")
    if trajectoires_objets_log:
        pd.DataFrame(trajectoires_objets_log).to_csv(os.path.join("output_profondeur", "trajectoires_objets_3d.csv"), index=False, encoding="utf-8-sig")

    somme_objets_video = int(df_frames_final["nb_objets_detectes_frame"].sum()) if "nb_objets_detectes_frame" in df_frames_final else 0
    frames_avec_recouvrement_2d = int((df_frames_final["g2d_statut"] == "overlap_observed").sum()) if "g2d_statut" in df_frames_final else 0
    print(f"[BILAN-GLOBAL] Somme des détections d'objets (cumul frames) : {somme_objets_video} | Objets uniques suivis : {len(historique_objets)}")
    print(f"[BILAN-GABARIT-2D] Frames avec recouvrement 2D observé : {frames_avec_recouvrement_2d}/{nb_total}")

    if GABARIT_2D_SOL and resultats_gabarit_2d_stream:
        csv_g2d = os.path.join("output_profondeur", "gabarit_2d.csv")
        if os.path.exists(csv_g2d):
            os.remove(csv_g2d)
        export_gabarit_2d_csv(resultats_gabarit_2d_stream, csv_g2d, delimiter=";")
        print(f"[SUCCES-2D] Export Gabarit 2D généré : {csv_g2d}")

    intrusions_uniques = []
    for obj_id, hist in sorted(historique_objets.items()):
        f_cols = hist["frames_collision"]
        if not f_cols: continue
        epis_debut = 0
        for idx in range(1, len(f_cols) + 1):
            if idx == len(f_cols) or f_cols[idx] != f_cols[idx - 1] + 1:
                sub_f, sub_s, sub_p = f_cols[epis_debut:idx], hist["secs_collision"][epis_debut:idx], hist["pks_collision"][epis_debut:idx]
                intrusions_uniques.append({
                    "id": f"ID:{obj_id}", "type": hist["type"],
                    "frame_debut": sub_f[0], "frame_fin": sub_f[-1],
                    "sec_debut": sub_s[0], "sec_fin": sub_s[-1],
                    "pk_debut": sub_p[0], "pk_fin": sub_p[-1],
                    "duree_frames": len(sub_f), "intrusion_max_pct": round(hist["pct_max"], 1),
                })
                epis_debut = idx

    def _ajouter_episodes_semantiques(hist_zone, prefixe, label_type):
        ids_crees = []
        v_cols = hist_zone["frames"]
        if v_cols:
            epis_debut, idx_ep = 0, 1
            for idx in range(1, len(v_cols) + 1):
                if idx == len(v_cols) or v_cols[idx] != v_cols[idx - 1] + 1:
                    sub_f, sub_s, sub_p = v_cols[epis_debut:idx], hist_zone["secs"][epis_debut:idx], hist_zone["pks"][epis_debut:idx]
                    uid = f"{prefixe}:{idx_ep}"
                    ids_crees.append(uid)
                    intrusions_uniques.append({
                        "id": uid, "type": label_type,
                        "frame_debut": sub_f[0], "frame_fin": sub_f[-1],
                        "sec_debut": sub_s[0], "sec_fin": sub_s[-1],
                        "pk_debut": sub_p[0], "pk_fin": sub_p[-1],
                        "duree_frames": len(sub_f), "intrusion_max_pct": round(hist_zone["pct_max"], 1),
                    })
                    idx_ep += 1; epis_debut = idx
        return ids_crees

    veg_ids_gab = _ajouter_episodes_semantiques(historique_veg_zones[NOM_GABARIT_1], "VEG", "Végétation")
    inf_ids_gab = _ajouter_episodes_semantiques(historique_infra_zones[NOM_GABARIT_1], "INFRA", "Infra/Bâti")
    intrusions_uniques.sort(key=lambda x: (x["frame_debut"], x["id"]))

    tableau_gabarits = []
    for nom_g in noms_3_gabarits:
        objs_g = [h for h in historique_objets.values() if nom_g in h["zones_touchees"]]
        nb_veg = len(veg_ids_gab) if nom_g == NOM_GABARIT_1 else (1 if historique_veg_zones[nom_g]["frames"] else 0)
        nb_inf = len(inf_ids_gab) if nom_g == NOM_GABARIT_1 else (1 if historique_infra_zones[nom_g]["frames"] else 0)

        frames_touchees = set(historique_veg_zones[nom_g]["frames"]) | set(historique_infra_zones[nom_g]["frames"])
        pks_touches = historique_veg_zones[nom_g]["pks"] + historique_infra_zones[nom_g]["pks"]
        for h in objs_g:
            frames_touchees.update(h["frames_par_zone"][nom_g])
            pks_touches.extend(h["pks_par_zone"][nom_g])

        intr_max = max(
            [h["pct_max"] for h in objs_g] + [historique_veg_zones[nom_g]["pct_max"], historique_infra_zones[nom_g]["pct_max"]],
            default=0.0,
        )
        pks_tries = sorted(set(pks_touches))
        pk_plage = "-" if not pks_tries else (pks_tries[0] if len(pks_tries) == 1 else f"{pks_tries[0]} → {pks_tries[-1]}")

        tableau_gabarits.append({
            "gabarit": nom_g,
            "total_objets": len(objs_g) + nb_veg + nb_inf,
            "nb_personnes": sum(1 for h in objs_g if h["type"] == "Personne"),
            "nb_voitures": sum(1 for h in objs_g if h["type"] == "Voiture"),
            "nb_vegetation": nb_veg,
            "nb_infra": nb_inf,
            "frames_pct": round((len(frames_touchees) / max(1, nb_total)) * 100.0, 1),
            "intrusion_max": round(intr_max, 1),
            "pk_zone": pk_plage,
        })

    temps_total = time.perf_counter() - t_debut_global
    timings = {
        "carte_profondeur_s": round(temps_profondeur, 4),
        "segmentation_scene_s": round(temps_segformer, 4),
        "gabarit_3d_s": round(temps_gabarit_3d, 4),
        "gabarit_2d_s": round(temps_gabarit_2d, 4),
        "tracking_objets_s": round(temps_tracking_yolo, 4),
        "sig_dashboard_s": round(temps_sig_dashboard, 4),
        "total_analyse_s": round(temps_total, 4),
    }

    print(
        f"[CHRONO-3D] Total: {timings['total_analyse_s']:.2f}s | "
        f"Profondeur: {timings['carte_profondeur_s']:.2f}s | "
        f"Gabarit 3D: {timings['gabarit_3d_s']:.2f}s | "
        f"Gabarit 2D: {timings['gabarit_2d_s']:.2f}s | "
        f"Tracking: {timings['tracking_objets_s']:.2f}s"
    )

    return {
        "frames": frames_data,
        "intrusions_uniques": intrusions_uniques,
        "tableau_gabarits": tableau_gabarits,
        "trajectoires_objets": trajectoires_objets_log,
        "dossier_dataset": dossier_dataset,
        "timings": timings,
    }


def _executer_sig_puis_html_leaflet(res, dossier_sortie, gps_valide):
    """
    GARANTIT L'ORDRE STRICT :
      1. Génération des Shapefiles (.shp) en premier (recalage_osm + export_sig_3D)
      2. Vérification de la présence des .shp sur disque
      3. Génération du Dashboard HTML 3D + Carte Leaflet (qui lit le .shp tout juste créé)
      4. Génération du graphe d'évolution 3D si activé
    """
    os.makedirs(dossier_sortie, exist_ok=True)

    # ÉTAPE A : Création des Shapefiles (.shp) AVANT le HTML
    if gps_valide:
        try:
            from recalage_osm import recaler_sur_rails_osm
            res = recaler_sur_rails_osm(
                res,
                chemin_gps_csv=gps_valide,
                dossier_sortie=dossier_sortie,
                sens_inverse=False,
            )
        except Exception as e:
            print(f"[AVERTISSEMENT-OSM] Recalage OSM ignoré ({e}), poursuite avec export_sig_3D.")

        try:
            exporter_shapefiles_gps_3d(res, dossier_sortie=dossier_sortie, chemin_gps_csv=gps_valide)
        except Exception as e:
            print(f"[AVERTISSEMENT-SIG] Export Shapefiles ignoré : {e}")

    # ÉTAPE B : Vérification explicite des .shp créés avant le HTML
    shps_generes = glob.glob(os.path.join(dossier_sortie, "**", "*.shp"), recursive=True)
    if shps_generes:
        print(f"[VERIF-SHP] {len(shps_generes)} Shapefile(s) prêt(s) avant le HTML : {shps_generes[0]}")
    else:
        print("[VERIF-SHP] Aucun .shp trouvé — le 3e onglet Leaflet utilisera le mode tracé local relatif.")

    # ÉTAPE C : Génération du Dashboard HTML 3D + Carte Leaflet (lit le .shp créé aux étapes A/B)
    exporter_dashboard_interactif_3d(
        res,
        dossier_sortie=dossier_sortie,
        nom_fichier="trace_interactif_3d.html",
        chemin_gps_csv=gps_valide,
        pays_iso3=PAYS_ISO3,
    )

    # ÉTAPE D : Graphe rapprochement / éloignement des objets 3D
    if EVOLUTION_TEMPORELLE:
        generer_graphe_evolution_objets(res, dossier_sortie=dossier_sortie, nom_html="evolution_objets_3d.html")

    return res


def traiter_donnees(
    nom_csv="trajectoire_video_3min",
    dossier_dataset="dataset",
    dossier_veg="vegetation",
    nb_frames_max=180,
    public_seg_model=None,
    litter_seg_model=None,
):
    """Appelé par main.py pour exécuter tout le pipeline 3D + Gabarit 2D + SIG (.shp avant HTML) + Leaflet."""
    seg_live = not (dossier_veg and os.path.isdir(dossier_veg))

    res = traiter_donnees_profondeur(
        nom_csv=nom_csv,
        dossier_dataset=dossier_dataset,
        nb_frames_max=nb_frames_max,
        utiliser_segformer_live=seg_live,
        dossier_segmentation=dossier_veg if not seg_live else DOSSIER_SEGMENTATION,
        public_seg_model=public_seg_model,
        litter_seg_model=litter_seg_model,
    )

    t0_sig = time.perf_counter()
    gps_valide = _trouver_fichier_gps(dossier_dataset)
    if gps_valide:
        print(f"[GPS-3D] CSV GPS utilisé pour le recalage et les Shapefiles : {gps_valide}")
    else:
        print("[GPS-3D] Aucun CSV GPS trouvé dans le dossier de base.")

    res = _executer_sig_puis_html_leaflet(res, dossier_sortie="output", gps_valide=gps_valide)

    duree_sig = time.perf_counter() - t0_sig
    if "timings" in res:
        res["timings"]["sig_dashboard_s"] = round(res["timings"].get("sig_dashboard_s", 0.0) + duree_sig, 4)
        res["timings"]["total_analyse_s"] = round(res["timings"].get("total_analyse_s", 0.0) + duree_sig, 4)
        print(f"[CHRONO-SIG] SIG (.shp) + Dashboard Leaflet + Graphes : {duree_sig:.2f}s (Total : {res['timings']['total_analyse_s']:.2f}s)")

    return res


if __name__ == "__main__":
    resultat_3d = traiter_donnees_profondeur(
        nom_csv="trajectoire_video_3min",
        dossier_dataset="dataset",
        dossier_cartes=DOSSIER_CARTES_EXISTANTES,
        nb_frames_max=180,
        utiliser_segformer_live=True,
    )

    t0_exports = time.perf_counter()
    gps_valide = _trouver_fichier_gps("dataset")
    exporter_png_rectiligne_3d(resultat_3d, dossier_sortie=DOSSIER_SORTIE_PROF)
    resultat_3d = _executer_sig_puis_html_leaflet(
        resultat_3d,
        dossier_sortie=DOSSIER_SORTIE_PROF,
        gps_valide=gps_valide,
    )

    duree_exports = time.perf_counter() - t0_exports
    resultat_3d["timings"]["sig_dashboard_s"] = round(resultat_3d["timings"]["sig_dashboard_s"] + duree_exports, 4)
    resultat_3d["timings"]["total_analyse_s"] = round(resultat_3d["timings"]["total_analyse_s"] + duree_exports, 4)
    print(f"[CHRONO-FINAL] Temps total complet (avec exports) : {resultat_3d['timings']['total_analyse_s']:.2f}s")