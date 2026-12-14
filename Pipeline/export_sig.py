# -*- coding: utf-8 -*-
"""
MODULE D'EXPORTATION : TRACÉ PNG RECTILIGNE & SHAPEFILES GPS (WGS84)
"""

import os
import re
import zipfile
import cv2
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString


def exporter_png_rectiligne(resultat, dossier_sortie="output", nom_fichier="trace_rectiligne.png"):
    os.makedirs(dossier_sortie, exist_ok=True)
    frames_data = resultat["frames"]
    chemin_sortie = os.path.join(dossier_sortie, nom_fichier)
    nb_frames = len(frames_data)

    px_par_sec = 26
    largeur_px = 960
    img = np.full((nb_frames * px_par_sec + 100, largeur_px, 3), 20, dtype=np.uint8)

    cx = 240
    larg_box = 44

    for i, f in enumerate(frames_data):
        y_top = 50 + i * px_par_sec
        y_bot = y_top + px_par_sec
        y_mid = (y_top + y_bot) // 2

        total_mobiles = f["nb_personnes"] + f["nb_voitures"]
        if total_mobiles > 0:
            rayon = int(larg_box / 2 + total_mobiles * 10)
            cv2.ellipse(img, (cx, y_mid), (rayon, px_par_sec // 2 + 4), 0, 0, 360, (230, 160, 20), -1)

        if f["pct_vegetation"] > 0:
            h_bar = int(px_par_sec * (min(100.0, f["pct_vegetation"]) / 100.0))
            cv2.rectangle(img, (cx - larg_box // 2 - 8, y_bot - h_bar), (cx - larg_box // 2 - 3, y_bot), (34, 197, 94), -1)

        if f["collision"]:
            col = (45, 45, 230)
        elif "Warning" in f["zone_alerte"]:
            col = (0, 165, 255)
        elif "Vigilance" in f["zone_alerte"]:
            col = (0, 220, 255)
        else:
            col = (210, 150, 40)

        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), col, -1)
        cv2.rectangle(img, (cx - larg_box // 2, y_top), (cx + larg_box // 2, y_bot), (255, 255, 255), 1)

        if i % 5 == 0 or f["collision"] or f["zone_alerte"] != "Dégagé":
            cv2.line(img, (cx + larg_box // 2 + 8, y_mid), (cx + larg_box // 2 + 25, y_mid), (150, 150, 150), 1)

            if f["collision"]:
                txt = f"{f['pk']} ({f['sec']}s) - DANGER: {f['collision_type']} ({f['intrusion_pct']}%)"
                col_t = (80, 80, 255)
            elif f["zone_alerte"] != "Dégagé":
                txt = f"{f['pk']} ({f['sec']}s) - {f['zone_alerte']}"
                col_t = (0, 195, 255)
            else:
                txt = f"{f['pk']} ({f['sec']}s - {f['dist_m']}m)"
                col_t = (200, 200, 200)

            cv2.putText(img, txt, (cx + larg_box // 2 + 32, y_mid + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col_t, 1, cv2.LINE_AA)

    nb_u = len(resultat["intrusions_uniques"])
    cv2.putText(img, f"TRACE RECTILIGNE 3 GABARITS - {nb_u} INTRUSION(S) DANGER", (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    cv2.imwrite(chemin_sortie, img)
    print(f"[SUCCES] PNG généré : {chemin_sortie}")


def dms_to_dd(coord_str):
    """Convertit une coordonnée DMS en degrés décimaux (WGS84)."""
    m = re.match(r"\s*([NSEW])\s*([\d.]+)\s+(\d+)'([\d.]+)\s*\"?", str(coord_str).strip())
    if not m:
        raise ValueError(f"Format de coordonnée GPS non reconnu : {coord_str}")
    hemi, deg, minutes, sec = m.groups()
    dd = float(deg) + float(minutes) / 60.0 + float(sec) / 3600.0
    return -dd if hemi in ["S", "W"] else dd


def exporter_shapefiles_gps(resultat, dossier_sortie="output", chemin_gps_csv="donnees_gps_video.csv"):
    """Génère les Shapefiles (WGS84 / EPSG:4326) et les archive en ZIP."""
    if not os.path.exists(chemin_gps_csv):
        raise FileNotFoundError(f"Fichier GPS introuvable : {chemin_gps_csv}")

    df_gps = pd.read_csv(chemin_gps_csv)
    df_gps["lat_dd"] = df_gps["latitude"].apply(dms_to_dd)
    df_gps["lon_dd"] = df_gps["longitude"].apply(dms_to_dd)

    df_frames = pd.DataFrame(resultat["frames"])
    df_merged = pd.merge(df_gps, df_frames, left_on="seconde_video", right_on="sec", how="left")

    dossier_shp = os.path.join(dossier_sortie, "shapefiles")
    os.makedirs(dossier_shp, exist_ok=True)
    geom_points = [Point(xy) for xy in zip(df_merged["lon_dd"], df_merged["lat_dd"])]

    gdf_train_pts = gpd.GeoDataFrame(
        {
            "sec_video": df_merged["seconde_video"].astype(int),
            "date": df_merged["date"],
            "heure": df_merged["heure"],
            "pk": df_merged["pk"].fillna(""),
            "dist_m": df_merged["dist_m"].fillna(0.0),
            "lat_dd": df_merged["lat_dd"],
            "lon_dd": df_merged["lon_dd"],
            "collision": df_merged["collision"].fillna(False).astype(int),
            "zone_alert": df_merged["zone_alerte"].fillna("Dégagé"),
            "type_col": df_merged["collision_type"].fillna("Dégagé"),
            "intrus_pct": df_merged["intrusion_pct"].fillna(0.0),
            "nb_pers": df_merged["nb_personnes"].fillna(0).astype(int),
            "nb_voit": df_merged["nb_voitures"].fillna(0).astype(int),
            "pct_veg": df_merged["pct_vegetation"].fillna(0.0),
        },
        geometry=geom_points,
        crs="EPSG:4326",
    )
    gdf_train_pts.to_file(os.path.join(dossier_shp, "trace_train_points.shp"), encoding="utf-8")

    gdf_train_ligne = gpd.GeoDataFrame(
        [{
            "id_train": 1,
            "nom": "Trace_Train_Track1",
            "date": df_merged["date"].iloc[0],
            "h_debut": df_merged["heure"].iloc[0],
            "h_fin": df_merged["heure"].iloc[-1],
            "pk_debut": df_merged["pk"].dropna().iloc[0] if not df_merged["pk"].dropna().empty else "",
            "pk_fin": df_merged["pk"].dropna().iloc[-1] if not df_merged["pk"].dropna().empty else "",
            "dist_tot_m": float(df_merged["dist_m"].max()) if "dist_m" in df_merged else 0.0,
            "nb_points": len(df_merged),
            "geometry": LineString(geom_points),
        }],
        crs="EPSG:4326",
    )
    gdf_train_ligne.to_file(os.path.join(dossier_shp, "trace_train_ligne.shp"), encoding="utf-8")

    df_intrus_pts = df_merged[
        (df_merged["collision"] == True) | (df_merged["zone_alerte"].fillna("Dégagé") != "Dégagé")
    ].copy()

    if not df_intrus_pts.empty:
        geom_intrus = [Point(xy) for xy in zip(df_intrus_pts["lon_dd"], df_intrus_pts["lat_dd"])]
        gdf_intrus_pts = gpd.GeoDataFrame(
            {
                "sec_video": df_intrus_pts["seconde_video"].astype(int),
                "date": df_intrus_pts["date"],
                "heure": df_intrus_pts["heure"],
                "pk": df_intrus_pts["pk"].fillna(""),
                "niveau": df_intrus_pts["zone_alerte"].fillna("Danger"),
                "objet": df_intrus_pts["collision_type"].fillna(""),
                "intrus_pct": df_intrus_pts["intrusion_pct"].fillna(0.0),
                "lat_dd": df_intrus_pts["lat_dd"],
                "lon_dd": df_intrus_pts["lon_dd"],
            },
            geometry=geom_intrus,
            crs="EPSG:4326",
        )
        gdf_intrus_pts.to_file(os.path.join(dossier_shp, "intrusions_points.shp"), encoding="utf-8")

    segments_intrus = []
    for idx_u, u in enumerate(resultat.get("intrusions_uniques", []), start=1):
        s_deb, s_fin = int(u["sec_debut"]), int(u["sec_fin"])
        sub = df_merged[(df_merged["seconde_video"] >= s_deb) & (df_merged["seconde_video"] <= s_fin)]
        if sub.empty:
            continue
        pts_ep = [Point(xy) for xy in zip(sub["lon_dd"], sub["lat_dd"])]
        geom_ep = LineString(pts_ep) if len(pts_ep) >= 2 else LineString([pts_ep[0], pts_ep[0]])
        segments_intrus.append({
            "ep_id": idx_u,
            "obj_id": u["id"],
            "categorie": u["type"],
            "sec_debut": s_deb,
            "sec_fin": s_fin,
            "duree_s": int(u["duree_frames"]),
            "pk_debut": u["pk_debut"],
            "pk_fin": u["pk_fin"],
            "intrus_max": float(u["intrusion_max_pct"]),
            "geometry": geom_ep,
        })

    if segments_intrus:
        gpd.GeoDataFrame(segments_intrus, crs="EPSG:4326").to_file(
            os.path.join(dossier_shp, "intrusions_segments.shp"), encoding="utf-8"
        )

    zip_path = os.path.join(dossier_sortie, "shapefiles_train_et_intrusions.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(dossier_shp)):
            zf.write(os.path.join(dossier_shp, fname), arcname=fname)

    print(f"[SUCCES] Shapefiles générés dans {dossier_shp} et archivés dans : {zip_path}")