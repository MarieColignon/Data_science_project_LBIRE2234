# -*- coding: utf-8 -*-
"""
rail_detector.py : Détection sémantique des rails et extraction de l'axe par splines cubiques.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
import torch
from ultralytics import YOLO


def _lire_image(img_path):
    buf = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _sauver_rendu(chemin, image):
    ok_enc, buf_out = cv2.imencode(".jpg", image)
    if ok_enc:
        buf_out.tofile(chemin)


def extraire_trajectoire_rails_images(
    images_paths,
    modele_rails_path="runs/semantic/train/weights/best.pt",
    csv_sortie="trajectoire_rails_auto.csv",
    dossier_rendus=None,
    conf=0.6,
    imgsz=640,
    ecartement_m=1.435,
    batch_size=16,
):
    if not os.path.exists(modele_rails_path):
        raise FileNotFoundError(
            f"Poids du modèle de rails introuvables : {modele_rails_path}\n"
            "Vérifiez que best.pt est bien téléchargé depuis GitHub."
        )

    use_cuda = torch.cuda.is_available()
    device_choisi = 0 if use_cuda else "cpu"
    print(f"[INFO-RAILS] Chargement modèle rails ({modele_rails_path}) sur : {device_choisi} | batch={batch_size}")
    model = YOLO(modele_rails_path)

    if dossier_rendus:
        os.makedirs(dossier_rendus, exist_ok=True)

    registre_global = []
    io_futures = []

    with ThreadPoolExecutor(max_workers=4) as io_pool:
        for start_idx in range(0, len(images_paths), batch_size):
            batch_paths = images_paths[start_idx : start_idx + batch_size]
            frames_raw = list(io_pool.map(_lire_image, batch_paths))

            valid_items = [
                (start_idx + offset, p, f)
                for offset, (p, f) in enumerate(zip(batch_paths, frames_raw))
                if f is not None
            ]
            if not valid_items:
                continue

            indices_ok, paths_ok, frames_ok = zip(*valid_items)
            results_batch = model.predict(
                list(frames_ok),
                conf=conf,
                imgsz=imgsz,
                verbose=False,
                device=device_choisi,
                half=use_cuda,
            )

            for sec_idx, img_path, frame, res in zip(indices_ok, paths_ok, frames_ok, results_batch):
                hauteur_f, largeur_f = frame.shape[:2]

                if not hasattr(res, "semantic_mask") or res.semantic_mask is None:
                    continue

                masque_matrice = res.semantic_mask.data.squeeze().cpu().numpy()
                masque_rail = (masque_matrice == 1).astype(np.uint8)

                if masque_rail.shape[:2] != (hauteur_f, largeur_f):
                    masque_rail = cv2.resize(
                        masque_rail, (largeur_f, hauteur_f), interpolation=cv2.INTER_NEAREST
                    )

                nb_labels, labels, stats, _ = cv2.connectedComponentsWithStats(masque_rail)
                if nb_labels > 1:
                    id_principale = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    masque_propre = (labels == id_principale).astype(np.uint8)
                else:
                    masque_propre = masque_rail

                lignes_actives = np.where(masque_propre.any(axis=1))[0]
                if len(lignes_actives) < 20:
                    continue

                y_min, y_max = int(np.min(lignes_actives)), int(np.max(lignes_actives))
                pas = 4
                pts_y, pts_xc, pts_w = [], [], []

                for y in range(y_max, y_min, -pas):
                    indices_x = np.where(masque_propre[y, :] > 0)[0]
                    if len(indices_x) > 0:
                        x_g = float(np.min(indices_x))
                        x_d = float(np.max(indices_x))
                        pts_y.append(y)
                        pts_xc.append((x_g + x_d) / 2.0)
                        pts_w.append(x_d - x_g)

                if len(pts_y) <= 6:
                    continue

                pts_y = np.array(pts_y)
                pts_xc = np.array(pts_xc)
                pts_w = np.array(pts_w)

                try:
                    spline_centre = UnivariateSpline(pts_y[::-1], pts_xc[::-1], k=3, s=len(pts_y) * 4)
                    spline_largeur = UnivariateSpline(pts_y[::-1], pts_w[::-1], k=2, s=len(pts_y) * 8)

                    y_eval = pts_y
                    x_centre_lisse = spline_centre(y_eval)
                    largeur_lisse = np.clip(spline_largeur(y_eval), a_min=2.0, a_max=None)
                    demi_largeur = largeur_lisse / 2.0

                    x_gauche_lisse = x_centre_lisse - demi_largeur
                    x_droit_lisse = x_centre_lisse + demi_largeur

                    _, cov_axe = np.polyfit(pts_y, pts_xc, deg=2, cov=True)
                    M = np.column_stack([y_eval**2, y_eval, np.ones_like(y_eval)])
                    var_pred = np.sum((M @ cov_axe) * M, axis=1)
                    sigma_px = np.sqrt(np.maximum(var_pred, 1e-6))
                    incertitude_cm = (1.96 * sigma_px * (ecartement_m / largeur_lisse)) * 100.0

                    scale_x = 1920.0 / float(largeur_f)
                    scale_y = 1080.0 / float(hauteur_f)

                    for i in range(len(y_eval)):
                        registre_global.append({
                            "second": sec_idx,
                            "frame": sec_idx + 1,
                            "y_px": int(round(y_eval[i] * scale_y)),
                            "center_x_smoothed_px": round(float(x_centre_lisse[i] * scale_x), 2),
                            "x_rail_gauche": round(float(x_gauche_lisse[i] * scale_x), 2),
                            "x_rail_droit": round(float(x_droit_lisse[i] * scale_x), 2),
                            "width_smoothed_px": round(float(largeur_lisse[i] * scale_x), 2),
                            "sigma_px": round(float(sigma_px[i]), 2),
                            "incertitude_95_cm": round(float(incertitude_cm[i]), 2),
                        })

                    if dossier_rendus:
                        img_visu = res.plot()
                        poly_centre = np.column_stack((x_centre_lisse, y_eval)).astype(np.int32)
                        poly_gauche = np.column_stack((x_gauche_lisse, y_eval)).astype(np.int32)
                        poly_droit = np.column_stack((x_droit_lisse, y_eval)).astype(np.int32)

                        cv2.polylines(img_visu, [poly_gauche.reshape((-1, 1, 2))], False, (0, 140, 255), 1, cv2.LINE_AA)
                        cv2.polylines(img_visu, [poly_droit.reshape((-1, 1, 2))], False, (0, 140, 255), 1, cv2.LINE_AA)
                        cv2.polylines(img_visu, [poly_centre.reshape((-1, 1, 2))], False, (255, 220, 0), 2, cv2.LINE_AA)

                        nom_image = os.path.join(dossier_rendus, f"rails_{os.path.basename(img_path)}")
                        io_futures.append(io_pool.submit(_sauver_rendu, nom_image, img_visu))

                except Exception as e:
                    print(f"  [WARN-RAILS] Erreur spline sur frame {sec_idx} : {e}")

            done = min(start_idx + batch_size, len(images_paths))
            if done % 40 == 0 or done == len(images_paths):
                print(f"    {done}/{len(images_paths)} frames analysées pour les rails")

        for f in io_futures:
            f.result()

    if not registre_global:
        raise RuntimeError("Aucune trajectoire de rail n'a pu être extraite sur la vidéo.")

    df_global = pd.DataFrame(registre_global)
    os.makedirs(os.path.dirname(os.path.abspath(csv_sortie)), exist_ok=True)
    df_global.to_csv(csv_sortie, index=False, sep=",", encoding="utf-8-sig")
    print(f"[SUCCES-RAILS] Trajectoire des rails générée : {csv_sortie} ({len(df_global)} points)")
    return csv_sortie