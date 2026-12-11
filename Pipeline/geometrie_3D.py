# -*- coding: utf-8 -*-
"""
MODULE DE CALIBRATION 3D & ANALYSE SPATIALE DES GABARITS
"""

import os
import cv2
import numpy as np
from app_corrige import (
    ECARTEMENT_RAILS_M,
    PROFIL_HEXAGONE,
    NOM_GABARIT_1,
    ZONES_GABARIT_INVISIBLES,
    lire_image_unicode,
)

PORTEE_MAX_3D_M = 45.0
MARGE_PENETRATION_LATERALE_M = 0.05


def _construire_lut_inferno():
    rampe = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(rampe, cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32)


_LUT_INFERNO_BGR = _construire_lut_inferno()


def charger_carte_disparite(nom_frame, W, H, dossier_cartes):
    """Charge la carte de disparité (.npy ou .png INFERNO) et la convertit en float32."""
    npy_path = os.path.join(dossier_cartes, f"depth_{nom_frame}.npy")
    if os.path.exists(npy_path):
        disp = np.load(npy_path).astype(np.float32)
        if disp.shape[:2] != (H, W):
            disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_CUBIC)
        return disp

    png_path = os.path.join(dossier_cartes, f"depth_{nom_frame}.png")
    if os.path.exists(png_path):
        bgr = lire_image_unicode(png_path, cv2.IMREAD_COLOR)
        if bgr is not None:
            if bgr.shape[:2] != (H, W):
                bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_NEAREST)
            if not hasattr(charger_carte_disparite, "_inv_grid"):
                grid = np.indices((64, 64, 64), dtype=np.float32).reshape(3, -1).T * 4.0 + 2.0
                diffs = grid[:, None, :] - _LUT_INFERNO_BGR[None, :, :]
                dists = np.sum(diffs * diffs, axis=2)
                charger_carte_disparite._inv_grid = np.argmin(dists, axis=1).astype(np.float32).reshape(64, 64, 64)

            q = (bgr // 4).astype(np.int32)
            return charger_carte_disparite._inv_grid[q[:, :, 0], q[:, :, 1], q[:, :, 2]].astype(np.float32)

    return None


def calibrer_scene_3d_sur_rails(u_centre, v_centre, w_px, focale, raw_disp_map, W, H):
    """Étalonne la profondeur IA sur l'écartement réel des rails (1.435 m) et génère (D_map, X_3d, Z_3d)."""
    ordre_v = np.argsort(v_centre)
    u_s = u_centre[ordre_v]
    v_s = v_centre[ordre_v]
    w_s = np.maximum(5.0, w_px[ordre_v])

    dist_rails = (focale * ECARTEMENT_RAILS_M) / w_s
    true_disp_rails = 1.0 / dist_rails

    yi = np.clip(np.round(v_s).astype(np.int32), 0, H - 1)
    xMi = np.clip(np.round(u_s).astype(np.int32), 0, W - 1)
    xLi = np.clip(np.round(u_s - 0.5 * w_s).astype(np.int32), 0, W - 1)
    xRi = np.clip(np.round(u_s + 0.5 * w_s).astype(np.int32), 0, W - 1)

    mono_samples = np.median(
        np.vstack([raw_disp_map[yi, xLi], raw_disp_map[yi, xMi], raw_disp_map[yi, xRi]]),
        axis=0,
    ).astype(np.float32)

    valid = np.isfinite(mono_samples) & np.isfinite(true_disp_rails)
    if np.sum(valid) >= 4:
        m_fit, t_fit = mono_samples[valid], true_disp_rails[valid]
        a, b = np.polyfit(m_fit, t_fit, deg=1)
        for _ in range(3):
            res = np.abs((a * m_fit + b) - t_fit)
            keep = res <= max(0.004, 1.5 * np.median(res))
            if np.sum(keep) < 4:
                break
            a, b = np.polyfit(m_fit[keep], t_fit[keep], deg=1)
        a = float(max(a, 1e-6))
        b = float(b)
    else:
        a, b = 1e-3, 0.01

    cal_disp_map = np.maximum(1.0 / 200.0, a * raw_disp_map + b).astype(np.float32)
    D_map = (1.0 / cal_disp_map).astype(np.float32)

    ordre_d = np.argsort(dist_rails)
    d_sorted = dist_rails[ordre_d]
    v_sorted = v_s[ordre_d]
    u_sorted = u_s[ordre_d]

    y_star = np.interp(D_map, d_sorted, v_sorted).astype(np.float32)
    xM_star = np.interp(D_map, d_sorted, u_sorted).astype(np.float32)

    uu_grid, vv_grid = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    s_D = (focale / np.maximum(1.0, D_map)).astype(np.float32)
    X_3d = (uu_grid - xM_star) / s_D
    Z_3d = (y_star - vv_grid) / s_D

    d_min_track = float(np.min(dist_rails))
    d_max_track = min(float(np.max(dist_rails)), PORTEE_MAX_3D_M)
    in_long = (D_map >= max(1.0, d_min_track - 1.0)) & (D_map <= d_max_track)

    tous_profils = [(NOM_GABARIT_1, PROFIL_HEXAGONE)] + [
        (nom, prof) for nom, prof, _ in ZONES_GABARIT_INVISIBLES
    ]
    masques_3d_gabarits = {}

    for nom_gab, prof in tous_profils:
        z_pts = prof[:, 1]
        x_pts = np.abs(prof[:, 0])
        h_max = float(np.max(z_pts))
        z_knots = np.array([0.0, 2.2, h_max], dtype=np.float32)
        x_knots = np.array([float(x_pts[0]), float(x_pts[1]), float(x_pts[2])], dtype=np.float32)

        X_lim = np.interp(Z_3d, z_knots, x_knots).astype(np.float32)
        X_lim_eff = np.maximum(0.20, X_lim - MARGE_PENETRATION_LATERALE_M)

        masques_3d_gabarits[nom_gab] = (
            in_long
            & (np.abs(X_3d) <= X_lim_eff)
            & (Z_3d >= -0.10)
            & (Z_3d <= h_max)
        )

    return {
        "D_map": D_map,
        "X_3d": X_3d,
        "Z_3d": Z_3d,
        "masques_3d": masques_3d_gabarits,
    }


def analyser_masque_semantique_3d(mask_bin, scene_3d, H, W, hauteur_min_m=0.35):
    """
    Évalue l'intrusion d'un masque sémantique (végétation, infrastructure ou construction)
    dans le volume 3D des 3 gabarits.
    """
    masque_rouge_intrusion = np.zeros((H, W), dtype=np.uint8)
    elem_bool = (mask_bin > 0) & (scene_3d["Z_3d"] >= hauteur_min_m)
    if int(np.sum(elem_bool)) < 150:
        return False, None, 0.0, masque_rouge_intrusion

    m_danger = scene_3d["masques_3d"][NOM_GABARIT_1]
    inter_danger = elem_bool & m_danger
    cnt_danger = int(np.sum(inter_danger))
    aire_danger_proj = max(1, int(np.sum(m_danger)))

    if cnt_danger >= 180:
        pct_intrusion = min(100.0, (cnt_danger / float(aire_danger_proj)) * 100.0 * 4.0)
        masque_rouge_intrusion[inter_danger] = 255
        return True, NOM_GABARIT_1, round(pct_intrusion, 1), masque_rouge_intrusion

    for nom_zone, _, _ in ZONES_GABARIT_INVISIBLES:
        m_zone = scene_3d["masques_3d"][nom_zone]
        if int(np.sum(elem_bool & m_zone)) >= 220:
            return False, nom_zone, 0.0, masque_rouge_intrusion

    return False, None, 0.0, masque_rouge_intrusion