# -*- coding: utf-8 -*-
"""
MODULE D'EXPORTATION SIG (SHAPEFILES), modes 3D et 2D
====================================================
À partir du CSV GPS (formats A et B, lu par utils.lire_gps_csv) et des résultats de l'analyse :
    shapefiles/trace_train_points_3d.shp   tous les points GPS ; ceux rattachés à une image portent
                                           son PK, sa distance et son statut d'intrusion
    shapefiles/trace_train_ligne_3d.shp    la trace du train
    shapefiles/intrusions_points_3d.shp    les points en intrusion ou en alerte
    shapefiles_train_et_intrusions_3d.zip  les shapefiles ci-dessus
Chaque image est rattachée au point GPS le plus proche de son instant réel (écart max
TOLERANCE_APPARIEMENT_S). Les points sont aux positions GPS brutes (non recalées sur OSM).
"""

import os
import zipfile
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from utils import lire_gps_csv

# Écart de temps maximal (s) entre une image et le point GPS auquel on la rattache
TOLERANCE_APPARIEMENT_S = 1.0


def exporter_shapefiles_gps_3d(resultat, dossier_sortie, chemin_gps_csv):
    if not os.path.exists(chemin_gps_csv):
        raise FileNotFoundError(f"Fichier GPS introuvable : {chemin_gps_csv}")

    # Formats GPS A et B : temps_s, lat, lon, date, heure (voir utils.lire_gps_csv)
    df_gps = lire_gps_csv(chemin_gps_csv).rename(columns={"lat": "lat_dd", "lon": "lon_dd"})
    df_gps["i_gps"] = df_gps.index

    # Chaque image est rattachée au point GPS le plus proche dans le temps ("sec" = instant réel
    # de l'image). Si plusieurs images tombent sur le même point, on garde la plus proche.
    df_frames = pd.DataFrame(resultat["frames"])
    df_frames["temps_s"] = df_frames["sec"].astype(float)
    df_frames = df_frames.sort_values("temps_s").reset_index(drop=True)
    appariement = pd.merge_asof(
        df_frames, df_gps[["temps_s", "i_gps"]], on="temps_s",
        direction="nearest", tolerance=TOLERANCE_APPARIEMENT_S,
    ).dropna(subset=["i_gps"])
    appariement["i_gps"] = appariement["i_gps"].astype(int)
    appariement["_ecart"] = (appariement["temps_s"] - df_gps.loc[appariement["i_gps"], "temps_s"].values).abs()
    appariement = (appariement.sort_values("_ecart").drop_duplicates("i_gps")
                   .drop(columns=["temps_s", "_ecart"]))
    df_merged = df_gps.merge(appariement, on="i_gps", how="left")
    print(f"[SIG] {len(appariement)}/{len(df_frames)} images rattachées à un point GPS "
          f"(sur {len(df_gps)} points, écart max {TOLERANCE_APPARIEMENT_S:g} s).")

    dossier_shp = os.path.join(dossier_sortie, "shapefiles")
    os.makedirs(dossier_shp, exist_ok=True)
    geom_points = [Point(xy) for xy in zip(df_merged["lon_dd"], df_merged["lat_dd"])]

    gdf_train_pts = gpd.GeoDataFrame(
        {
            "sec_video": df_merged["temps_s"].round(2),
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
        },
        geometry=geom_points,
        crs="EPSG:4326",
    )
    gdf_train_pts.to_file(os.path.join(dossier_shp, "trace_train_points_3d.shp"), encoding="utf-8")

    gdf_train_ligne = gpd.GeoDataFrame(
        [{
            "id_train": 1,
            "nom": "Trace_Train_3D",
            "date": df_merged["date"].iloc[0],
            "h_debut": df_merged["heure"].iloc[0],
            "h_fin": df_merged["heure"].iloc[-1],
            "nb_points": len(df_merged),
            "geometry": LineString(geom_points),
        }],
        crs="EPSG:4326",
    )
    gdf_train_ligne.to_file(os.path.join(dossier_shp, "trace_train_ligne_3d.shp"), encoding="utf-8")

    df_intrus = df_merged[
        (df_merged["collision"] == True) | (df_merged["zone_alerte"].fillna("Dégagé") != "Dégagé")
    ].copy()
    if not df_intrus.empty:
        gdf_intrus = gpd.GeoDataFrame(
            {
                "sec_video": df_intrus["temps_s"].round(2),
                "date": df_intrus["date"],
                "heure": df_intrus["heure"],
                "pk": df_intrus["pk"].fillna(""),
                "niveau": df_intrus["zone_alerte"].fillna("Danger"),
                "objet": df_intrus["collision_type"].fillna(""),
                "intrus_pct": df_intrus["intrusion_pct"].fillna(0.0),
            },
            geometry=[Point(xy) for xy in zip(df_intrus["lon_dd"], df_intrus["lat_dd"])],
            crs="EPSG:4326",
        )
        gdf_intrus.to_file(os.path.join(dossier_shp, "intrusions_points_3d.shp"), encoding="utf-8")

    zip_path = os.path.join(dossier_sortie, "shapefiles_train_et_intrusions_3d.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(dossier_shp)):
            zf.write(os.path.join(dossier_shp, fname), arcname=fname)
    print(f"[SUCCES-3D] Shapefiles 3D archivés dans : {zip_path}")