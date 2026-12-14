# -*- coding: utf-8 -*-
"""
PIPELINE PRINCIPAL : ANALYSE GABARIT FERROVIAIRE, DÉTECTION, TRACKING & EXPORT SIG (SHP)
"""

import os
import re
import glob
import json
import cv2
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from shapely.geometry import Polygon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from labels_config import (
    ALL_CLASSES,
    CLASSES_PIETONS,
    CLASSES_VEHICULES,
    CLASSES_ANIMAUX,
    categoriser_classe,
)
from tracking import DynamicObjectTracker
from rapport_html import exporter_dashboard_unifie
from export_sig import exporter_png_rectiligne, exporter_shapefiles_gps

# =============================================================================
# 1. PARAMÈTRES GÉOMÉTRIQUES, 3 GABARITS DISTINCTS & CINÉMATIQUES
# =============================================================================
ECARTEMENT_RAILS_M = 1.435
VITESSE_KMH = 30.0
VITESSE_MS = VITESSE_KMH / 3.6
PK_DEPART_KM = 10.0
NB_POINTS_IGNORE = 3

SEUIL_VITESSE_MOUVEMENT_MS = 1.2
SEUIL_IOU_MEME_OBJET = 0.25
SEUIL_DIST_PX_MEME_OBJET = 90.0

DOSSIER_SORTIE = "output"
DOSSIER_ANALYSE_IMG = "sorties_analyse"
os.makedirs(DOSSIER_SORTIE, exist_ok=True)
os.makedirs(DOSSIER_ANALYSE_IMG, exist_ok=True)

PROFIL_HEXAGONE = np.array([
    [ 1.5, 0.0],
    [ 1.5, 2.2],
    [ 0.8, 3.2],
    [-0.8, 3.2],
    [-1.5, 2.2],
    [-1.5, 0.0]
])

NOM_GABARIT_1 = "Gabarit normal / Danger (+0.0 m)"

MARGES_ZONES_RISQUE = [
    ("Warning zone (+1.0 m)", 1.0, (0, 165, 255)),
    ("Vigilance zone (+2.5 m)", 2.5, (0, 220, 255)),
]


def elargir_profil(profil_2d, marge):
    n = len(profil_2d)
    centre = profil_2d.mean(axis=0)
    normales, decalages = [], []
    for i in range(n):
        p, q = profil_2d[i], profil_2d[(i + 1) % n]
        d = q - p
        normale = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if np.dot(normale, (p + q) / 2 - centre) < 0:
            normale = -normale
        normales.append(normale)
        au_sol = abs(p[1]) < 1e-9 and abs(q[1]) < 1e-9
        decalages.append(0.0 if au_sol else marge)

    nouveau = []
    for i in range(n):
        A = np.array([normales[i - 1], normales[i]])
        b = np.array([normales[i - 1] @ profil_2d[i] + decalages[i - 1],
                      normales[i] @ profil_2d[i] + decalages[i]])
        if abs(np.linalg.det(A)) < 1e-9:
            nouveau.append(profil_2d[i] + normales[i] * decalages[i])
        else:
            nouveau.append(np.linalg.solve(A, b))
    return np.array(nouveau)


def construire_zones_risque(profil_2d):
    return [(nom, elargir_profil(profil_2d, marge), couleur)
            for nom, marge, couleur in MARGES_ZONES_RISQUE]


ZONES_GABARIT_INVISIBLES = construire_zones_risque(PROFIL_HEXAGONE)


def lire_image_unicode(chemin, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(chemin):
        return None
    try:
        buf = np.fromfile(chemin, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return cv2.imread(chemin, flags)


def tri_naturel(chaine):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', chaine)]


def resoudre_chemin_csv(nom_base):
    """Recherche récursive dans tout le projet, y compris 'projet_ferroviaire_organise/video/'."""
    nom_csv = nom_base if nom_base.endswith(".csv") else f"{nom_base}.csv"
    candidats = [
        nom_csv,
        os.path.join("projet_ferroviaire_organise", "video", nom_csv),
        os.path.join("projet_ferroviaire_organise", nom_csv),
        os.path.join("video", nom_csv),
        os.path.join("dataset", nom_csv),
    ]
    for c in candidats:
        if os.path.exists(c):
            return c

    trouves = glob.glob(f"**/*{nom_base}*.csv", recursive=True)
    if trouves:
        return trouves[0]

    raise FileNotFoundError(
        f"CSV '{nom_base}' introuvable.\nCSV disponibles : {glob.glob('**/*.csv', recursive=True)}"
    )


def resoudre_dossier(nom_dossier):
    """Localise un dossier (ex: 'dataset', 'vegetation') à la racine ou dans 'projet_ferroviaire_organise/'."""
    candidats = [
        nom_dossier,
        os.path.join("projet_ferroviaire_organise", nom_dossier),
        os.path.join("video", nom_dossier),
    ]
    for c in candidats:
        if os.path.isdir(c):
            return c
    trouves = [p for p in glob.glob(f"**/{nom_dossier}", recursive=True) if os.path.isdir(p)]
    return trouves[0] if trouves else nom_dossier


# =============================================================================
# 2. LOCALISATION DU DOSSIER VÉGÉTATION
# =============================================================================
def localiser_dossier_vegetation(racine="vegetation"):
    racine = resoudre_dossier(racine)

    dossiers_masques = glob.glob(os.path.join(racine, "*masque*")) + glob.glob(os.path.join(racine, "*mask*"))
    dir_masques = dossiers_masques[0] if dossiers_masques else os.path.join(racine, "masques")

    dossiers_labels = glob.glob(os.path.join(racine, "*label*"))
    dir_labels = dossiers_labels[0] if dossiers_labels else os.path.join(racine, "labels")

    csv_candidats = glob.glob(os.path.join(racine, "*.csv"))
    chemin_csv_veg = csv_candidats[0] if csv_candidats else None

    df_vegetation = None
    if chemin_csv_veg and os.path.exists(chemin_csv_veg):
        try:
            df_vegetation = pd.read_csv(chemin_csv_veg)
        except Exception:
            df_vegetation = None

    return {
        "dir_masques": dir_masques,
        "dir_labels": dir_labels,
        "df_veg": df_vegetation
    }


# =============================================================================
# 3. EXTRACTION DU VECTEUR DE RAIL
# =============================================================================
def extraire_points_rail(df_trajectoire, sec_id, W, H):
    if "axis_segments_json" in df_trajectoire.columns:
        row = df_trajectoire.iloc[sec_id] if sec_id < len(df_trajectoire) else df_trajectoire.iloc[-1]
        data_json = row["axis_segments_json"]
        if pd.isna(data_json):
            return None, None, None, None

        segments = json.loads(data_json)
        if not segments or len(segments[0]) < 2:
            return None, None, None, None

        pts = np.array(segments[0], dtype=np.float64)
        pts = pts[np.argsort(-pts[:, 1])]
        if len(pts) > NB_POINTS_IGNORE + 5:
            pts = pts[NB_POINTS_IGNORE:]

        u_centre = pts[:, 0]
        v_centre = pts[:, 1]
        ref_w = float(row.get("image_width_px", 1920))
        ref_h = float(row.get("image_height_px", 1080))

        v_horizon = np.min(v_centre) - 10.0
        pente_perspective = 360.0 / (1072.0 - 235.0)
        w_px = np.maximum(5.0, (v_centre - v_horizon) * pente_perspective)

        if W != ref_w or H != ref_h:
            u_centre = u_centre * (W / ref_w)
            v_centre = v_centre * (H / ref_h)
            w_px = w_px * (W / ref_w)

        return u_centre, v_centre, w_px, float(W)

    col_sec = next((c for c in ["second", "seconds", "frame_index", "frame"] if c in df_trajectoire.columns), None)
    if col_sec is not None:
        secondes_dispo = df_trajectoire[col_sec].unique()
        if sec_id in secondes_dispo:
            df_frame = df_trajectoire[df_trajectoire[col_sec] == sec_id].copy()
        else:
            idx_proche = np.argmin(np.abs(secondes_dispo - sec_id))
            df_frame = df_trajectoire[df_trajectoire[col_sec] == secondes_dispo[idx_proche]].copy()
    else:
        df_frame = df_trajectoire.copy()

    col_u = next((c for c in ["center_x_smoothed_px", "center_x_px", "x_centre"] if c in df_frame.columns), None)
    col_v = next((c for c in ["y_px", "y_centre", "y"] if c in df_frame.columns), None)
    col_w = next((c for c in ["width_smoothed_px", "apparent_width_px", "largeur_pixels"] if c in df_frame.columns), None)

    if not col_u or not col_v or not col_w:
        return None, None, None, None

    df_sorted = df_frame.sort_values(col_v, ascending=False).query(f"{col_w} > 5.0")
    if len(df_sorted) > NB_POINTS_IGNORE:
        df_sorted = df_sorted.iloc[NB_POINTS_IGNORE:]

    if len(df_sorted) < 2:
        return None, None, None, None

    u_centre = df_sorted[col_u].values.astype(float)
    v_centre = df_sorted[col_v].values.astype(float)
    w_px = df_sorted[col_w].values.astype(float)

    if np.nanmax(u_centre) <= 1280.0 and np.nanmax(v_centre) <= 720.0:
        scale_x = W / 1280.0
        scale_y = H / 720.0
    else:
        scale_x = W / 1920.0
        scale_y = H / 1080.0

    u_centre = u_centre * scale_x
    v_centre = v_centre * scale_y
    w_px = w_px * scale_x
    focale = float(W)

    return u_centre, v_centre, w_px, focale


def calculer_iou(b1, b2):
    xA, yA = max(b1[0], b2[0]), max(b1[1], b2[1])
    xB, yB = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


# =============================================================================
# 4. VÉGÉTATION
# =============================================================================
def analyser_masque_vegetation(mask_bin, sections_principal, zones_sections_invisibles, H, W):
    masque_rouge_intrusion = np.zeros((H, W), dtype=np.uint8)
    if len(sections_principal) < 4:
        return False, None, 0.0, masque_rouge_intrusion

    nb_tranches_utiles = max(2, int(len(sections_principal) * 0.85))
    sections_utiles = sections_principal[:nb_tranches_utiles]

    col_veg = False
    pct_veg_max = 0.0

    for s_locale in sections_utiles:
        masque_tranche = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(masque_tranche, [s_locale], 255)
        aire_tranche = cv2.countNonZero(masque_tranche)
        if aire_tranche < 150:
            continue

        inter_tranche = cv2.bitwise_and(mask_bin, masque_tranche)
        cnt_pix = cv2.countNonZero(inter_tranche)
        ratio = cnt_pix / float(aire_tranche)

        if cnt_pix >= 180 and ratio >= 0.12:
            col_veg = True
            pct_veg_max = max(pct_veg_max, min(100.0, ratio * 100.0))
            masque_rouge_intrusion = cv2.bitwise_or(masque_rouge_intrusion, inter_tranche)

    zone_veg_touchee = NOM_GABARIT_1 if col_veg else None
    if not col_veg:
        for nom_zone, _, sections_zone, _ in zones_sections_invisibles:
            sec_z_utiles = sections_zone[:nb_tranches_utiles]
            for s_z in sec_z_utiles:
                masque_tz = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(masque_tz, [s_z], 255)
                aire_tz = cv2.countNonZero(masque_tz)
                if aire_tz < 150:
                    continue
                inter_tz = cv2.bitwise_and(mask_bin, masque_tz)
                cnt_z = cv2.countNonZero(inter_tz)
                if cnt_z >= 220 and (cnt_z / float(aire_tz)) >= 0.14:
                    zone_veg_touchee = nom_zone
                    break
            if zone_veg_touchee is not None:
                break

    return col_veg, zone_veg_touchee, pct_veg_max, masque_rouge_intrusion


# =============================================================================
# 5. TRAITEMENT GLOBAL, TRACKING DYNAMIQUE & EXPORT CSV DÉTAILLÉ DES IDs
# =============================================================================
def _lire_detections_frame(img_bgr, label_path, mode_detection="yolo_txt", detector=None):
    H, W = img_bgr.shape[:2]
    detections_norm = []

    if mode_detection == "grounding_dino" and detector is not None:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        raw_dets = detector.detect(pil_img, target_size=(H, W))
        for d in raw_dets:
            cls_id = int(d.get("cls_id", -1))
            lbl = d.get("label", ALL_CLASSES.get(cls_id, "objet"))
            type_str = categoriser_classe(cls_id=cls_id, label=lbl)
            detections_norm.append({
                "cls_id": cls_id,
                "label": lbl,
                "type_str": type_str,
                "score": float(d.get("score", 1.0)),
                "bbox": [int(round(v)) for v in d["bbox"]],
            })
        return detections_norm

    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            lignes = [l.strip() for l in f.readlines() if l.strip()]
        for ligne in lignes:
            parts = ligne.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            score = float(parts[5]) if len(parts) >= 6 else 1.0
            xmin = int((xc - bw / 2.0) * W)
            xmax = int((xc + bw / 2.0) * W)
            ymin = int((yc - bh / 2.0) * H)
            ymax = int((yc + bh / 2.0) * H)
            lbl = ALL_CLASSES.get(cls_id, str(cls_id))
            type_str = categoriser_classe(cls_id=cls_id, label=lbl)
            detections_norm.append({
                "cls_id": cls_id,
                "label": lbl,
                "type_str": type_str,
                "score": score,
                "bbox": [xmin, ymin, xmax, ymax],
            })

    return detections_norm


def traiter_donnees(
    nom_csv="trajectoire_video_3min",
    dossier_dataset="dataset",
    dossier_veg="vegetation",
    nb_frames_max=180,
    mode_detection="yolo_txt",
    intervalle_redetection_dino=5,
    utiliser_profondeur=False,
):
    chemin_csv = resoudre_chemin_csv(nom_csv)
    print(f"[INFO] Trajectoire rails chargée depuis : {chemin_csv}")
    df_trajectoire = pd.read_csv(chemin_csv)

    detector = None
    if mode_detection == "grounding_dino":
        from detection import ObjectDetector
        detector = ObjectDetector()
        print(f"[INFO] Détecteur GroundingDINO initialisé sur {detector.device}")

    depth_estimator = None
    dir_profondeur = os.path.join(DOSSIER_SORTIE, "cartes_profondeur")
    if utiliser_profondeur:
        from depth_estimator import DepthEstimator
        depth_estimator = DepthEstimator()
        os.makedirs(dir_profondeur, exist_ok=True)
        print(f"[INFO] Modèle Depth Anything V2 initialisé sur {depth_estimator.device}")

    dossier_dataset = resoudre_dossier(dossier_dataset)
    dir_images = os.path.join(dossier_dataset, "images")
    dir_labels = os.path.join(dossier_dataset, "labels")
    print(f"[INFO] Dossier images : {dir_images} | Dossier labels : {dir_labels}")

    veg_info = localiser_dossier_vegetation(dossier_veg)
    dir_masques_veg = veg_info["dir_masques"]
    df_veg = veg_info["df_veg"]

    fichiers_img = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        fichiers_img.extend(glob.glob(os.path.join(dir_images, ext)))
    fichiers_img = sorted(fichiers_img, key=tri_naturel)

    nb_total = min(len(fichiers_img), nb_frames_max) if fichiers_img else nb_frames_max
    frames_data = []
    trajectoires_objets_log = []

    previous_tracked_objects = []
    next_global_id = 1
    historique_objets = {}

    optical_tracker = DynamicObjectTracker()
    prev_gray = None

    noms_3_gabarits = [NOM_GABARIT_1] + [z[0] for z in MARGES_ZONES_RISQUE]
    historique_veg_zones = {
        nom_g: {"frames": [], "secs": [], "pks": [], "pct_max": 0.0}
        for nom_g in noms_3_gabarits
    }

    for i in range(nb_total):
        sec = i
        dist_m = sec * VITESSE_MS
        pk_km = PK_DEPART_KM + (dist_m / 1000.0)
        km_p = int(pk_km)
        m_p = int(round((pk_km - km_p) * 1000.0))
        pk_str = f"PK {km_p}+{m_p:03d}"

        if fichiers_img and i < len(fichiers_img):
            img_path = fichiers_img[i]
            nom_frame = os.path.splitext(os.path.basename(img_path))[0]
        else:
            nom_frame = f"frame_{sec:04d}"
            img_path = os.path.join(dir_images, f"{nom_frame}.jpg")

        txt_candidates = glob.glob(os.path.join(dir_labels, f"*{nom_frame}*.txt"))
        label_path = txt_candidates[0] if txt_candidates else os.path.join(dir_labels, f"{nom_frame}.txt")

        chiffres = re.findall(r'\d+', nom_frame)
        sec_id = int(chiffres[-1]) if chiffres else i

        collision = False
        zone_alerte_max = "Dégagé"
        intrusion_pct = 0.0
        nb_personnes = 0
        nb_voitures = 0
        nb_animaux = 0
        collision_labels = []
        img_annot_path = ""
        current_tracked_objects = []

        pct_vegetation_frame = 0.0
        if df_veg is not None:
            col_pct = next((c for c in df_veg.columns if "pourcent" in c.lower() or "pct" in c.lower() or "veg" in c.lower()), None)
            if col_pct is not None and sec_id < len(df_veg):
                pct_vegetation_frame = float(df_veg.iloc[sec_id][col_pct])

        img = lire_image_unicode(img_path) if os.path.exists(img_path) else None
        if img is not None:
            H, W = img.shape[:2]
            curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            optical_tracker.set_frame_size(W, H)

            if depth_estimator is not None:
                pil_depth = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                disp_map = depth_estimator.predict(pil_depth, out_width=W, out_height=H)
                depth_estimator.save_depth_visual(
                    disp_map, os.path.join(dir_profondeur, f"depth_{nom_frame}.png")
                )

            pistes_optiques = []
            if prev_gray is not None and len(optical_tracker.tracks) > 0:
                pistes_optiques = optical_tracker.update(prev_gray, curr_gray)

            u_centre, v_centre, w_px, focale = extraire_points_rail(df_trajectoire, sec_id, W, H)

            if u_centre is not None and len(u_centre) >= 2:
                echelle_px_m = w_px / ECARTEMENT_RAILS_M

                def projeter_profil(profil_2d):
                    sections, polys = [], []
                    for uc, vc, ech in zip(u_centre, v_centre, echelle_px_m):
                        pts = [[uc + (u_l * ech), vc - (v_l * ech)] for (u_l, v_l) in profil_2d]
                        sections.append(np.array(pts, dtype=np.int32))
                        polys.append(Polygon(pts))
                    return sections, polys

                sections_2d, polys_tranches = projeter_profil(PROFIL_HEXAGONE)
                valides = [k for k, p in enumerate(polys_tranches) if p.is_valid]
                v_centre = v_centre[valides]
                w_px = w_px[valides]
                sections_2d = [sections_2d[k] for k in valides]
                polys_tranches = [polys_tranches[k] for k in valides]

                zones_invisibles = []
                for nom_zone, profil_zone, couleur_zone in ZONES_GABARIT_INVISIBLES:
                    s_z, p_z = projeter_profil(profil_zone)
                    zones_invisibles.append((
                        nom_zone,
                        couleur_zone,
                        [s_z[k] for k in valides],
                        [p_z[k] for k in valides]
                    ))

                overlay = img.copy()
                nb_s = len(sections_2d)

                for idx_s in range(0, nb_s, max(1, nb_s // 12)):
                    cv2.polylines(overlay, [sections_2d[idx_s]], isClosed=True, color=(255, 0, 255), thickness=1)

                for sommet_idx in [0, 2, 3, 5]:
                    ligne = np.array([sections_2d[k][sommet_idx] for k in range(nb_s)], dtype=np.int32)
                    cv2.polylines(overlay, [ligne], isClosed=False, color=(0, 255, 255), thickness=2)

                mask_candidates = glob.glob(os.path.join(dir_masques_veg, f"*{nom_frame}*"))
                if mask_candidates and os.path.exists(mask_candidates[0]):
                    mask_img = lire_image_unicode(mask_candidates[0], cv2.IMREAD_GRAYSCALE)
                    if mask_img is not None:
                        if mask_img.shape[:2] != (H, W):
                            mask_img = cv2.resize(mask_img, (W, H))

                        mask_bin = (mask_img > 120).astype(np.uint8) * 255
                        col_veg, zone_veg, pct_veg_col, masque_rouge_veg = analyser_masque_vegetation(
                            mask_bin, sections_2d, zones_invisibles, H, W
                        )

                        overlay[mask_bin > 0] = [34, 197, 94]
                        if cv2.countNonZero(masque_rouge_veg) > 0:
                            overlay[masque_rouge_veg > 0] = [0, 0, 255]

                        if zone_veg is not None:
                            hv = historique_veg_zones[zone_veg]
                            deja_vu_v = (len(hv["frames"]) > 0 and hv["frames"][-1] == i - 1)
                            hv["frames"].append(i)
                            hv["secs"].append(sec)
                            hv["pks"].append(pk_str)
                            hv["pct_max"] = max(hv["pct_max"], pct_veg_col)

                            if col_veg:
                                collision = True
                                zone_alerte_max = NOM_GABARIT_1
                                intrusion_pct = max(intrusion_pct, pct_veg_col)
                                suffixe_v = " (suite)" if deja_vu_v else " (NOUVEAU)"
                                collision_labels.append(f"Végétation{suffixe_v}")
                            elif zone_alerte_max != NOM_GABARIT_1:
                                if zone_alerte_max == "Dégagé" or "Warning" in zone_veg:
                                    zone_alerte_max = zone_veg

                cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

                doit_detecter = (
                    (mode_detection == "yolo_txt" and os.path.exists(label_path))
                    or (mode_detection == "grounding_dino" and (i % max(1, intervalle_redetection_dino) == 0 or not pistes_optiques))
                )

                detections_frame = []
                source_det = "OpticalFlow"
                if doit_detecter:
                    detections_frame = _lire_detections_frame(
                        img, label_path, mode_detection=mode_detection, detector=detector
                    )
                    source_det = "DINO" if mode_detection == "grounding_dino" else "YOLO"
                elif pistes_optiques:
                    for tr in pistes_optiques:
                        cls_id = tr.get("cls_id", -1)
                        lbl = tr.get("label", "objet")
                        detections_frame.append({
                            "cls_id": cls_id,
                            "label": lbl,
                            "type_str": categoriser_classe(cls_id=cls_id, label=lbl),
                            "score": tr.get("score", 1.0),
                            "bbox": [int(round(v)) for v in tr["bbox"]],
                            "forced_id": tr.get("id"),
                            "dx": tr.get("dx", 0.0),
                            "dy": tr.get("dy", 0.0),
                            "scale": tr.get("scale", 1.0),
                        })

                if detections_frame:
                    v_sol_max = np.max(v_centre)
                    v_horizon = np.min(v_centre)
                    cx_optique = W / 2.0
                    opt_by_id = {tr["id"]: tr for tr in pistes_optiques}

                    for det in detections_frame:
                        cls_id = det["cls_id"]
                        type_str = det["type_str"]
                        if type_str == "Personne":
                            nb_personnes += 1
                        elif type_str == "Voiture":
                            nb_voitures += 1
                        elif type_str == "Animal":
                            nb_animaux += 1

                        xmin, ymin, xmax, ymax = det["bbox"]
                        cx_box = (xmin + xmax) // 2
                        cy_box = (ymin + ymax) // 2

                        poly_obs = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
                        aire_obs = max(poly_obs.area, 1.0)

                        idx_prof = np.argmin(np.abs(v_centre - ymax))
                        w_rail_local = w_px[idx_prof]
                        Z_m = (focale * ECARTEMENT_RAILS_M) / max(w_rail_local, 5.0)
                        X_m = ((cx_box - cx_optique) * Z_m) / focale

                        zone_touchee = None
                        if ymax > (v_sol_max + 80) or ymax < (v_horizon - 20):
                            col_obj = False
                            pct = 0.0
                        else:
                            tranche = polys_tranches[idx_prof]
                            col_obj = tranche.intersects(poly_obs)
                            pct = (tranche.intersection(poly_obs).area / aire_obs * 100.0) if col_obj else 0.0

                            if not col_obj:
                                for nom_zone, couleur_zone, _, polys_zone in zones_invisibles:
                                    if polys_zone[idx_prof].intersects(poly_obs):
                                        zone_touchee = (nom_zone, couleur_zone)
                                        break

                        current_tracked_objects.append({
                            "bbox": [xmin, ymin, xmax, ymax],
                            "center": (cx_box, cy_box),
                            "pos_3d": (X_m, Z_m),
                            "cls_id": cls_id,
                            "label": det["label"],
                            "type_str": type_str,
                            "score": det["score"],
                            "collision": col_obj,
                            "zone": NOM_GABARIT_1 if col_obj else (zone_touchee[0] if zone_touchee else None),
                            "zone_couleur": (0, 0, 255) if col_obj else (zone_touchee[1] if zone_touchee else (0, 255, 0)),
                            "pct": pct,
                            "assigned_id": det.get("forced_id"),
                            "dx_px": det.get("dx", 0.0),
                            "dy_px": det.get("dy", 0.0),
                            "scale": det.get("scale", 1.0),
                            "source": source_det,
                            "vitesse_reelle_kmh": 0.0,
                            "est_en_mouvement": False,
                            "deja_vu_collision": False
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
                            ref_cx = 0.5 * (ref_bbox[0] + ref_bbox[2])
                            ref_cy = 0.5 * (ref_bbox[1] + ref_bbox[3])
                            dist_px = np.hypot(cur["center"][0] - ref_cx, cur["center"][1] - ref_cy)
                            if iou >= SEUIL_IOU_MEME_OBJET or dist_px <= SEUIL_DIST_PX_MEME_OBJET:
                                score = iou * 2.0 + max(0.0, 1.0 - dist_px / SEUIL_DIST_PX_MEME_OBJET)
                                paires_candidates.append((score, cur_idx, prev_idx))

                    paires_candidates.sort(key=lambda x: x[0], reverse=True)
                    cur_associes = set()
                    prev_associes = set()

                    for score, cur_idx, prev_idx in paires_candidates:
                        if cur_idx in cur_associes or prev_idx in prev_associes:
                            continue
                        cur_associes.add(cur_idx)
                        prev_associes.add(prev_idx)

                        cur = current_tracked_objects[cur_idx]
                        prev = previous_tracked_objects[prev_idx]
                        obj_id = prev["assigned_id"]
                        cur["assigned_id"] = obj_id

                        if obj_id in opt_by_id:
                            cur["dx_px"] = opt_by_id[obj_id]["dx"]
                            cur["dy_px"] = opt_by_id[obj_id]["dy"]
                            cur["scale"] = opt_by_id[obj_id]["scale"]

                        cur_X, cur_Z = cur["pos_3d"]
                        prev_X, prev_Z = prev["pos_3d"]
                        delta_X_reel = cur_X - prev_X
                        delta_Z_reel = (cur_Z - prev_Z) + VITESSE_MS
                        vitesse_reelle_ms = np.hypot(delta_X_reel, delta_Z_reel)
                        cur["vitesse_reelle_kmh"] = vitesse_reelle_ms * 3.6
                        cur["est_en_mouvement"] = vitesse_reelle_ms >= SEUIL_VITESSE_MOUVEMENT_MS

                    for cur_idx, cur in enumerate(current_tracked_objects):
                        if cur["assigned_id"] is None:
                            cur["assigned_id"] = next_global_id
                            next_global_id += 1
                        else:
                            next_global_id = max(next_global_id, int(cur["assigned_id"]) + 1)

                    if doit_detecter:
                        dets_sync = [
                            {
                                "id": obj["assigned_id"],
                                "label": obj["label"],
                                "cls_id": obj["cls_id"],
                                "score": obj["score"],
                                "bbox": obj["bbox"],
                            }
                            for obj in current_tracked_objects
                        ]
                        optical_tracker.reset_from_detections(curr_gray, dets_sync, keep_ids=True)

                    for obj in current_tracked_objects:
                        obj_id = obj["assigned_id"]
                        if obj_id not in historique_objets:
                            historique_objets[obj_id] = {
                                "id": obj_id,
                                "type": obj["type_str"],
                                "label": obj["label"],
                                "frames_vues": [],
                                "pks_vues": [],
                                "zones_touchees": set(),
                                "frames_par_zone": {g: [] for g in noms_3_gabarits},
                                "pks_par_zone": {g: [] for g in noms_3_gabarits},
                                "frames_collision": [],
                                "secs_collision": [],
                                "pks_collision": [],
                                "pct_max": 0.0,
                                "est_mobile": False
                            }

                        hist = historique_objets[obj_id]
                        hist["frames_vues"].append(i)
                        hist["pks_vues"].append(pk_str)
                        if obj["est_en_mouvement"]:
                            hist["est_mobile"] = True

                        if obj["zone"] is not None:
                            hist["zones_touchees"].add(obj["zone"])
                            hist["frames_par_zone"][obj["zone"]].append(i)
                            hist["pks_par_zone"][obj["zone"]].append(pk_str)

                        if obj["collision"]:
                            obj["deja_vu_collision"] = len(hist["frames_collision"]) > 0
                            hist["frames_collision"].append(i)
                            hist["secs_collision"].append(sec)
                            hist["pks_collision"].append(pk_str)
                            hist["pct_max"] = max(hist["pct_max"], obj["pct"])

                            collision = True
                            zone_alerte_max = NOM_GABARIT_1
                            intrusion_pct = max(intrusion_pct, obj["pct"])
                            suffixe = " (suite)" if obj["deja_vu_collision"] else " (NOUVEAU)"
                            collision_labels.append(f"ID:{obj_id} {obj['type_str']}{suffixe}")
                        elif obj["zone"] is not None and zone_alerte_max != NOM_GABARIT_1:
                            if zone_alerte_max == "Dégagé" or "Warning" in obj["zone"]:
                                zone_alerte_max = obj["zone"]

                        trajectoires_objets_log.append({
                            "sec_video": sec,
                            "frame": nom_frame,
                            "pk": pk_str,
                            "obj_id": obj_id,
                            "label": obj["label"],
                            "categorie": obj["type_str"],
                            "source": obj["source"],
                            "xmin": obj["bbox"][0],
                            "ymin": obj["bbox"][1],
                            "xmax": obj["bbox"][2],
                            "ymax": obj["bbox"][3],
                            "dx_px": round(obj["dx_px"], 2),
                            "dy_px": round(obj["dy_px"], 2),
                            "scale": round(obj["scale"], 4),
                            "X_m": round(obj["pos_3d"][0], 2),
                            "Z_m": round(obj["pos_3d"][1], 2),
                            "vitesse_kmh": round(obj["vitesse_reelle_kmh"], 1),
                            "zone_alerte": obj["zone"] if obj["zone"] else "Hors_gabarit",
                            "intrusion_pct": round(obj["pct"], 1),
                        })

                        xmin, ymin, xmax, ymax = obj["bbox"]
                        col_box = obj["zone_couleur"]
                        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), col_box, 2)

                        statut_dyn = f"{obj['vitesse_reelle_kmh']:.0f}km/h" if obj["est_en_mouvement"] else "Fixe"
                        tag = f"ID:{obj_id} {obj['label']} [{statut_dyn}]"
                        if obj["collision"]:
                            tag += f" | DANGER {obj['pct']:.0f}%"
                        elif obj["zone"] is not None:
                            tag += f" | {obj['zone'].upper()}"
                        cv2.putText(img, tag, (xmin, max(22, ymin - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_box, 2)

                    previous_tracked_objects = current_tracked_objects
                else:
                    previous_tracked_objects = []

                out_img_name = f"resultat_{nom_frame}.jpg"
                out_full_path = os.path.join(DOSSIER_ANALYSE_IMG, out_img_name)
                cv2.imwrite(out_full_path, img)
                img_annot_path = f"../{DOSSIER_ANALYSE_IMG}/{out_img_name}".replace("\\", "/")

            prev_gray = curr_gray

        label_col = " + ".join(collision_labels) if collision else zone_alerte_max

        frames_data.append({
            "sec": sec,
            "frame_nom": nom_frame,
            "dist_m": round(dist_m, 1),
            "pk": pk_str,
            "collision": collision,
            "zone_alerte": zone_alerte_max,
            "collision_type": label_col,
            "intrusion_pct": round(intrusion_pct, 1),
            "nb_personnes": nb_personnes,
            "nb_voitures": nb_voitures,
            "nb_animaux": nb_animaux,
            "pct_vegetation": round(pct_vegetation_frame, 1),
            "img_path": img_annot_path
        })

    if trajectoires_objets_log:
        chemin_csv_traj = os.path.join(DOSSIER_SORTIE, "trajectoires_objets_tracking.csv")
        pd.DataFrame(trajectoires_objets_log).to_csv(chemin_csv_traj, index=False, encoding="utf-8-sig")
        print(f"[SUCCES] CSV cinématique du suivi généré : {chemin_csv_traj}")

    intrusions_uniques = []

    for obj_id, hist in sorted(historique_objets.items()):
        f_cols = hist["frames_collision"]
        if not f_cols:
            continue

        epis_debut = 0
        for idx in range(1, len(f_cols) + 1):
            if idx == len(f_cols) or f_cols[idx] != f_cols[idx - 1] + 1:
                sub_frames = f_cols[epis_debut:idx]
                sub_secs = hist["secs_collision"][epis_debut:idx]
                sub_pks = hist["pks_collision"][epis_debut:idx]

                intrusions_uniques.append({
                    "id": f"ID:{obj_id}",
                    "type": hist["type"],
                    "frame_debut": sub_frames[0],
                    "frame_fin": sub_frames[-1],
                    "sec_debut": sub_secs[0],
                    "sec_fin": sub_secs[-1],
                    "pk_debut": sub_pks[0],
                    "pk_fin": sub_pks[-1],
                    "duree_frames": len(sub_frames),
                    "intrusion_max_pct": round(hist["pct_max"], 1)
                })
                epis_debut = idx

    hv_gab = historique_veg_zones[NOM_GABARIT_1]
    v_cols = hv_gab["frames"]
    veg_ids_gabarit = []
    if v_cols:
        epis_debut = 0
        veg_idx = 1
        for idx in range(1, len(v_cols) + 1):
            if idx == len(v_cols) or v_cols[idx] != v_cols[idx - 1] + 1:
                sub_frames = v_cols[epis_debut:idx]
                sub_secs = hv_gab["secs"][epis_debut:idx]
                sub_pks = hv_gab["pks"][epis_debut:idx]
                vid = f"VEG:{veg_idx}"
                veg_ids_gabarit.append(vid)

                intrusions_uniques.append({
                    "id": vid,
                    "type": "Végétation",
                    "frame_debut": sub_frames[0],
                    "frame_fin": sub_frames[-1],
                    "sec_debut": sub_secs[0],
                    "sec_fin": sub_secs[-1],
                    "pk_debut": sub_pks[0],
                    "pk_fin": sub_pks[-1],
                    "duree_frames": len(sub_frames),
                    "intrusion_max_pct": round(hv_gab["pct_max"], 1)
                })
                veg_idx += 1
                epis_debut = idx

    intrusions_uniques.sort(key=lambda x: (x["frame_debut"], x["id"]))

    lignes_csv_ids = []
    for nom_g in noms_3_gabarits:
        for oid, h in sorted(historique_objets.items()):
            if nom_g in h["zones_touchees"]:
                fz = h["frames_par_zone"][nom_g]
                pz = h["pks_par_zone"][nom_g]
                lignes_csv_ids.append({
                    "Type_Gabarit": nom_g,
                    "Index_Objet": f"ID:{oid}",
                    "Categorie": h["type"],
                    "Cinematique": "Mobile" if h["est_mobile"] else "Fixe",
                    "Nb_Frames_Zone": len(fz),
                    "Frame_Debut": fz[0],
                    "Frame_Fin": fz[-1],
                    "Frames_Exactes": ";".join(map(str, fz)),
                    "PK_Debut": pz[0],
                    "PK_Fin": pz[-1],
                    "Intrusion_Max_Pct": round(h["pct_max"], 1) if nom_g == NOM_GABARIT_1 else 0.0
                })

        hv = historique_veg_zones[nom_g]
        if hv["frames"]:
            lignes_csv_ids.append({
                "Type_Gabarit": nom_g,
                "Index_Objet": "VEG",
                "Categorie": "Végétation",
                "Cinematique": "Fixe",
                "Nb_Frames_Zone": len(hv["frames"]),
                "Frame_Debut": hv["frames"][0],
                "Frame_Fin": hv["frames"][-1],
                "Frames_Exactes": ";".join(map(str, hv["frames"])),
                "PK_Debut": hv["pks"][0],
                "PK_Fin": hv["pks"][-1],
                "Intrusion_Max_Pct": round(hv["pct_max"], 1)
            })

    chemin_csv_ids = os.path.join(DOSSIER_SORTIE, "details_index_par_gabarit.csv")
    pd.DataFrame(lignes_csv_ids).to_csv(chemin_csv_ids, index=False, encoding="utf-8-sig")
    print(f"[SUCCES] CSV détaillé des index généré : {chemin_csv_ids}")

    tableau_gabarits = []
    for nom_g in noms_3_gabarits:
        objs_g = [h for h in historique_objets.values() if nom_g in h["zones_touchees"]]
        nb_pietons = sum(1 for h in objs_g if h["type"] == "Personne")
        nb_voitures = sum(1 for h in objs_g if h["type"] == "Voiture")
        nb_mobiles = sum(1 for h in objs_g if h["est_mobile"])
        nb_veg = len(veg_ids_gabarit) if nom_g == NOM_GABARIT_1 else (1 if historique_veg_zones[nom_g]["frames"] else 0)

        frames_touchees = set()
        pks_touches = []
        for h in objs_g:
            frames_touchees.update(h["frames_par_zone"][nom_g])
            pks_touches.extend(h["pks_par_zone"][nom_g])
        frames_touchees.update(historique_veg_zones[nom_g]["frames"])
        pks_touches.extend(historique_veg_zones[nom_g]["pks"])

        pct_trajet = round((len(frames_touchees) / max(1, nb_total)) * 100.0, 1)
        intr_max = max([h["pct_max"] for h in objs_g] + [historique_veg_zones[nom_g]["pct_max"]], default=0.0)

        if pks_touches:
            pks_tries = sorted(set(pks_touches))
            pk_plage = pks_tries[0] if len(pks_tries) == 1 else f"{pks_tries[0]} → {pks_tries[-1]}"
        else:
            pk_plage = "-"

        tableau_gabarits.append({
            "gabarit": nom_g,
            "total_objets": len(objs_g) + nb_veg,
            "nb_personnes": nb_pietons,
            "nb_voitures": nb_voitures,
            "nb_vegetation": nb_veg,
            "nb_mobiles": nb_mobiles,
            "frames_pct": pct_trajet,
            "intrusion_max": round(intr_max, 1),
            "pk_zone": pk_plage
        })

    return {
        "frames": frames_data,
        "intrusions_uniques": intrusions_uniques,
        "tableau_gabarits": tableau_gabarits,
        "trajectoires_objets": trajectoires_objets_log,
    }

# Alias de compatibilité pour main.py
def exporter_dashboard_interactif(resultat, dossier_sortie=DOSSIER_SORTIE, nom_fichier="rapport_unifie.html"):
    return exporter_dashboard_unifie(resultat, dossier_sortie=dossier_sortie, nom_fichier=nom_fichier)
# =============================================================================
# 6. EXÉCUTION DU PIPELINE COMPLET
# =============================================================================
if __name__ == "__main__":
    resultat = traiter_donnees(
        nom_csv="trajectoire_video_3min",
        dossier_dataset="dataset",
        dossier_veg="vegetation",
        nb_frames_max=180
    )

    exporter_png_rectiligne(resultat, dossier_sortie=DOSSIER_SORTIE)

    chemin_gps = resoudre_chemin_csv("donnees_gps_video")
    exporter_shapefiles_gps(resultat, dossier_sortie=DOSSIER_SORTIE, chemin_gps_csv=chemin_gps)

    exporter_dashboard_unifie(resultat, dossier_sortie=DOSSIER_SORTIE, nom_fichier="rapport_unifie.html")