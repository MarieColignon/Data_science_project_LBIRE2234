# -*- coding: utf-8 -*-
"""
fusion_rails.py : Fusion consensus entre le détecteur de rails YOLO (rail_detector.py)
et le détecteur de couloir DeepLabV3+ (detection_rails.py / RailDetector).
Génère :
  - rails_1_yolo.csv
  - rails_2_deeplab.csv
  - trajectoire_rails_auto.csv (fusion)
  - comparaison_yolo_vs_deeplab.png (matrice de confusion + évolution frame par frame)
"""

import os
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

from rail_detector import extraire_trajectoire_rails_images


def _charger_deeplab_si_dispo(checkpoint_deeplab, device="auto", min_score=0.55, row_step=4):
    if not checkpoint_deeplab or not os.path.isfile(checkpoint_deeplab):
        return None
    from detection_rails import RailDetector
    return RailDetector(checkpoint=checkpoint_deeplab, device=device, min_score=min_score, row_step=row_step)


def _extraire_points_deeplab_par_frame(detector, images_paths, csv_deeplab_out=None):
    """Exécute RailDetector (DeepLabV3+), sauve rails_2_deeplab.csv et normalise en 1920x1080."""
    par_frame = {}
    toutes_lignes_csv = []

    for sec_idx, img_path in enumerate(images_paths):
        buf = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        res = detector.detect(bgr, color_space="BGR")

        for r in res["rows"]:
            toutes_lignes_csv.append({
                "second": sec_idx,
                "frame": Path(img_path).stem,
                "image_width": w,
                "image_height": h,
                **r,
            })

        lignes = [r for r in res["rows"] if r["valid"] == 1]
        if len(lignes) < 6:
            continue

        scale_x = 1920.0 / float(w)
        scale_y = 1080.0 / float(h)
        df_f = pd.DataFrame(lignes)
        par_frame[sec_idx] = pd.DataFrame({
            "y_px": np.round(df_f["y"].astype(float) * scale_y).astype(int),
            "x_g_dl": df_f["x_rail_gauche"].astype(float) * scale_x,
            "x_d_dl": df_f["x_rail_droit"].astype(float) * scale_x,
            "x_c_dl": df_f["x_centre"].astype(float) * scale_x,
            "w_dl": df_f["largeur_pixels"].astype(float) * scale_x,
        }).drop_duplicates(subset=["y_px"]).sort_values("y_px")

    if csv_deeplab_out and toutes_lignes_csv:
        pd.DataFrame(toutes_lignes_csv).to_csv(csv_deeplab_out, index=False, sep=";", encoding="utf-8-sig")

    return par_frame


def generer_comparaison_yolo_deeplab(nb_frames_total, yolo_groups, dl_par_frame, df_fusion, dossier_out):
    """
    Génère une planche d'analyse comparative dans dossier_out/comparaison_yolo_vs_deeplab.png :
      1. Matrice de confusion de détection par frame (YOLO vs DeepLabV3+)
      2. Évolution temporelle de l'axe central moyen (px) : YOLO vs DeepLab vs Fusion
      3. Évolution temporelle de l'écartement apparent (px) et de l'écart inter-modèles
    """
    frames_ids = list(range(nb_frames_total))
    y_det = np.array([sec in yolo_groups for sec in frames_ids], dtype=bool)
    d_det = np.array([sec in dl_par_frame for sec in frames_ids], dtype=bool)

    tp = int(np.sum(y_det & d_det))       # Les deux détectent
    fn = int(np.sum(y_det & ~d_det))      # YOLO seul
    fp = int(np.sum(~y_det & d_det))      # DeepLab seul
    tn = int(np.sum(~y_det & ~d_det))     # Aucun des deux
    matrice = np.array([[tp, fn], [fp, tn]], dtype=int)

    xc_yolo_s, xc_dl_s, xc_fus_s = [], [], []
    w_yolo_s, w_dl_s, w_fus_s = [], [], []
    ecart_frame_s = []

    fus_groups = {int(s): g for s, g in df_fusion.groupby("second")} if df_fusion is not None and not df_fusion.empty else {}

    for sec in frames_ids:
        gy = yolo_groups.get(sec)
        gd = dl_par_frame.get(sec)
        gf = fus_groups.get(sec)

        xc_y = float(gy["center_x_smoothed_px"].mean()) if gy is not None else np.nan
        xc_d = float(gd["x_c_dl"].mean()) if gd is not None else np.nan
        xc_f = float(gf["center_x_smoothed_px"].mean()) if gf is not None else np.nan

        w_y = float(gy["width_smoothed_px"].mean()) if gy is not None else np.nan
        w_d = float(gd["w_dl"].mean()) if gd is not None else np.nan
        w_f = float(gf["width_smoothed_px"].mean()) if gf is not None else np.nan

        xc_yolo_s.append(xc_y); xc_dl_s.append(xc_d); xc_fus_s.append(xc_f)
        w_yolo_s.append(w_y); w_dl_s.append(w_d); w_fus_s.append(w_f)

        if gf is not None and "ecart_inter_modeles_px" in gf:
            ec = float(gf["ecart_inter_modeles_px"].mean())
            ecart_frame_s.append(ec if ec > 0 else np.nan)
        else:
            ecart_frame_s.append(np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    fig.suptitle("Comparaison des détecteurs de rails : YOLO vs DeepLabV3+ vs Fusion", fontsize=14, fontweight="bold")

    ax_cm = axes[0, 0]
    im = ax_cm.imshow(matrice, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["DeepLab : OUI", "DeepLab : NON"], fontsize=10, fontweight="bold")
    ax_cm.set_yticklabels(["YOLO : OUI", "YOLO : NON"], fontsize=10, fontweight="bold")
    ax_cm.set_title(f"Matrice de concordance par frame ({nb_frames_total} frames)", fontsize=11)

    labels_cm = [
        [f"Accord (Les 2)\n{tp} frames\n({tp / max(1, nb_frames_total) * 100:.1f}%)",
         f"YOLO seul\n{fn} frames\n({fn / max(1, nb_frames_total) * 100:.1f}%)"],
        [f"DeepLab seul\n{fp} frames\n({fp / max(1, nb_frames_total) * 100:.1f}%)",
         f"Aucune détection\n{tn} frames\n({tn / max(1, nb_frames_total) * 100:.1f}%)"],
    ]
    seuil_couleur = matrice.max() / 2.0 if matrice.max() > 0 else 0
    for r in range(2):
        for c in range(2):
            couleur_txt = "white" if matrice[r, c] > seuil_couleur else "black"
            ax_cm.text(c, r, labels_cm[r][c], ha="center", va="center", color=couleur_txt, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_xc = axes[0, 1]
    ax_xc.plot(frames_ids, xc_yolo_s, label="YOLO (x_centre)", color="#1f77b4", alpha=0.8, linewidth=1.5)
    ax_xc.plot(frames_ids, xc_dl_s, label="DeepLabV3+ (x_centre)", color="#ff7f0e", alpha=0.8, linewidth=1.5)
    ax_xc.plot(frames_ids, xc_fus_s, label="Fusion consensus", color="#2ca02c", linewidth=2.2, linestyle="--")
    ax_xc.set_title("Évolution de l'axe central des rails (repère 1920 px)")
    ax_xc.set_xlabel("Frame (s)")
    ax_xc.set_ylabel("Position X moyenne (px)")
    ax_xc.grid(True, alpha=0.3)
    ax_xc.legend()

    ax_w = axes[1, 0]
    ax_w.plot(frames_ids, w_yolo_s, label="YOLO (largeur)", color="#1f77b4", alpha=0.8, linewidth=1.5)
    ax_w.plot(frames_ids, w_dl_s, label="DeepLabV3+ (largeur)", color="#ff7f0e", alpha=0.8, linewidth=1.5)
    ax_w.plot(frames_ids, w_fus_s, label="Fusion consensus", color="#2ca02c", linewidth=2.2, linestyle="--")
    ax_w.set_title("Évolution de la largeur apparente de la voie (px)")
    ax_w.set_xlabel("Frame (s)")
    ax_w.set_ylabel("Largeur moyenne (px)")
    ax_w.grid(True, alpha=0.3)
    ax_w.legend()

    ax_ec = axes[1, 1]
    ax_ec.bar(frames_ids, np.nan_to_num(ecart_frame_s, nan=0.0), color="#9467bd", alpha=0.75, label="Écart |YOLO - DeepLab| (px)")
    ecarts_valides = [e for e in ecart_frame_s if not np.isnan(e)]
    if ecarts_valides:
        moy_ec = float(np.mean(ecarts_valides))
        ax_ec.axhline(moy_ec, color="red", linestyle="--", linewidth=1.5, label=f"Écart moyen : {moy_ec:.2f} px")
    ax_ec.set_title("Désaccord latéral entre YOLO et DeepLabV3+ par frame")
    ax_ec.set_xlabel("Frame (s)")
    ax_ec.set_ylabel("Écart moyen (px)")
    ax_ec.grid(True, alpha=0.3)
    ax_ec.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    chemin_png = Path(dossier_out) / "comparaison_yolo_vs_deeplab.png"
    plt.savefig(chemin_png)
    plt.close(fig)
    print(f"[GRAPHE-RAILS] Comparaison YOLO vs DeepLab sauvegardée : {chemin_png}")
    return str(chemin_png)


def fusionner_trajectoires_rails(
    images_paths,
    modele_yolo_rails="runs/semantic/train/weights/best.pt",
    checkpoint_deeplab="models/rails_ego_tsv.pt",
    csv_sortie="trajectoire_rails_fusion.csv",
    dossier_rendus=None,
    conf_yolo=0.6,
    min_score_deeplab=0.55,
    ecartement_m=1.435,
    poids_yolo=0.5,
    seuil_desaccord_px=35.0,
):
    dossier_out = Path(csv_sortie).resolve().parent
    dossier_out.mkdir(parents=True, exist_ok=True)

    csv_yolo_path = dossier_out / "rails_1_yolo.csv"
    csv_deeplab_path = dossier_out / "rails_2_deeplab.csv"

    df_yolo = None
    try:
        extraire_trajectoire_rails_images(
            images_paths=images_paths,
            modele_rails_path=modele_yolo_rails,
            csv_sortie=str(csv_yolo_path),
            dossier_rendus=dossier_rendus,
            conf=conf_yolo,
            ecartement_m=ecartement_m,
        )
        if csv_yolo_path.is_file():
            df_yolo = pd.read_csv(csv_yolo_path)
            print(f"[VERIF-RAILS 1/2] CSV YOLO créé : {csv_yolo_path} ({len(df_yolo)} lignes)")
    except Exception as exc:
        print(f"[WARN-FUSION] Détecteur YOLO indisponible ou vide : {exc}")

    dl_detector = _charger_deeplab_si_dispo(checkpoint_deeplab, min_score=min_score_deeplab, row_step=4)
    if dl_detector is not None:
        dl_par_frame = _extraire_points_deeplab_par_frame(
            dl_detector, images_paths, csv_deeplab_out=str(csv_deeplab_path)
        )
        print(f"[VERIF-RAILS 2/2] CSV DeepLabV3+ créé : {csv_deeplab_path} ({len(dl_par_frame)} frames valides)")
    else:
        print(f"[VERIF-RAILS 2/2] CSV DeepLabV3+ NON créé (poids absents : {checkpoint_deeplab})")
        dl_par_frame = {}

    if df_yolo is None and not dl_par_frame:
        raise RuntimeError("Aucun des deux modèles de rails n'a pu extraire de trajectoire.")

    yolo_groups = {int(s): g.sort_values("y_px") for s, g in df_yolo.groupby("second")} if df_yolo is not None else {}

    if not dl_par_frame:
        df_yolo["source_rail"] = "yolo_seul"
        df_yolo["ecart_inter_modeles_px"] = 0.0
        df_yolo.to_csv(csv_sortie, index=False, encoding="utf-8-sig")
        generer_comparaison_yolo_deeplab(len(images_paths), yolo_groups, {}, df_yolo, dossier_out)
        print(f"[BILAN-FUSION] Mode repli YOLO seul -> {csv_sortie}")
        return csv_sortie

    toutes_frames = sorted(set(yolo_groups.keys()) | set(dl_par_frame.keys()))
    poids_dl = 1.0 - poids_yolo
    lignes_fusion = []

    for sec_idx in toutes_frames:
        gy = yolo_groups.get(sec_idx)
        gd = dl_par_frame.get(sec_idx)

        if gy is not None and gd is not None:
            y_min = max(int(gy["y_px"].min()), int(gd["y_px"].min()))
            y_max = min(int(gy["y_px"].max()), int(gd["y_px"].max()))

            if y_max - y_min >= 24:
                y_grid = np.arange(y_max, y_min - 1, -4, dtype=int)
                xc_y = np.interp(y_grid, gy["y_px"], gy["center_x_smoothed_px"])
                w_y = np.interp(y_grid, gy["y_px"], gy["width_smoothed_px"])

                xc_d = np.interp(y_grid, gd["y_px"], gd["x_c_dl"])
                w_d = np.interp(y_grid, gd["y_px"], gd["w_dl"])

                ecart_xc = np.abs(xc_y - xc_d)
                accord = ecart_xc <= seuil_desaccord_px

                xc_mix = np.where(accord, poids_yolo * xc_y + poids_dl * xc_d, xc_y)
                w_mix = np.where(accord, poids_yolo * w_y + poids_dl * w_d, w_y)

                sp_c = UnivariateSpline(y_grid[::-1], xc_mix[::-1], k=3, s=len(y_grid) * 3)
                sp_w = UnivariateSpline(y_grid[::-1], w_mix[::-1], k=2, s=len(y_grid) * 6)
                xc_final = sp_c(y_grid)
                w_final = np.clip(sp_w(y_grid), 2.0, None)

                sigma_px = np.maximum(0.5, 0.5 * ecart_xc)
                incert_cm = (1.96 * sigma_px * (ecartement_m / w_final)) * 100.0

                for i, y_val in enumerate(y_grid):
                    lignes_fusion.append({
                        "second": sec_idx,
                        "frame": sec_idx + 1,
                        "y_px": int(y_val),
                        "center_x_smoothed_px": round(float(xc_final[i]), 2),
                        "x_rail_gauche": round(float(xc_final[i] - w_final[i] / 2.0), 2),
                        "x_rail_droit": round(float(xc_final[i] + w_final[i] / 2.0), 2),
                        "width_smoothed_px": round(float(w_final[i]), 2),
                        "sigma_px": round(float(sigma_px[i]), 2),
                        "incertitude_95_cm": round(float(incert_cm[i]), 2),
                        "source_rail": "consensus" if accord[i] else "yolo_prioritaire",
                        "ecart_inter_modeles_px": round(float(ecart_xc[i]), 2),
                    })
                continue

        if gy is not None:
            sub = gy.copy()
            sub["source_rail"] = "yolo_seul"
            sub["ecart_inter_modeles_px"] = 0.0
            lignes_fusion.extend(sub.to_dict("records"))
        elif gd is not None:
            y_grid = gd["y_px"].to_numpy()
            xc_d = gd["x_c_dl"].to_numpy()
            w_d = np.clip(gd["w_dl"].to_numpy(), 2.0, None)
            k_c = min(3, len(y_grid) - 1)
            k_w = min(2, len(y_grid) - 1)
            if k_c >= 1 and k_w >= 1:
                xc_final = UnivariateSpline(y_grid, xc_d, k=k_c, s=len(y_grid) * 4)(y_grid)
                w_final = np.clip(UnivariateSpline(y_grid, w_d, k=k_w, s=len(y_grid) * 8)(y_grid), 2.0, None)
            else:
                xc_final, w_final = xc_d, w_d
            for i in range(len(y_grid)):
                lignes_fusion.append({
                    "second": sec_idx,
                    "frame": sec_idx + 1,
                    "y_px": int(y_grid[i]),
                    "center_x_smoothed_px": round(float(xc_final[i]), 2),
                    "x_rail_gauche": round(float(xc_final[i] - w_final[i] / 2.0), 2),
                    "x_rail_droit": round(float(xc_final[i] + w_final[i] / 2.0), 2),
                    "width_smoothed_px": round(float(w_final[i]), 2),
                    "sigma_px": 2.0,
                    "incertitude_95_cm": round(float(1.96 * 2.0 * (ecartement_m / w_final[i]) * 100.0), 2),
                    "source_rail": "deeplab_seul",
                    "ecart_inter_modeles_px": 0.0,
                })

    df_out = pd.DataFrame(lignes_fusion)
    df_out.to_csv(csv_sortie, index=False, encoding="utf-8-sig")

    generer_comparaison_yolo_deeplab(len(images_paths), yolo_groups, dl_par_frame, df_out, dossier_out)

    stats = df_out["source_rail"].value_counts().to_dict()
    ecart_moy = df_out.loc[df_out["source_rail"] == "consensus", "ecart_inter_modeles_px"].mean()
    print(f"[BILAN-FUSION] Fusion réussie -> {csv_sortie}")
    print(f"  Répartition des points : {stats} | Écart moyen consensus : {ecart_moy:.2f} px")
    return csv_sortie