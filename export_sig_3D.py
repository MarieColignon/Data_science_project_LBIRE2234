# -*- coding: utf-8 -*-
"""
MODULE D'EXPORTATION SIG & PNG POUR LE PIPELINE 3D
"""

import os
import zipfile
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from export_sig import dms_to_dd, exporter_png_rectiligne


def exporter_png_rectiligne_3d(resultat, dossier_sortie, nom_fichier="trace_rectiligne_3d.png"):
    exporter_png_rectiligne(resultat, dossier_sortie=dossier_sortie, nom_fichier=nom_fichier)


def exporter_shapefiles_gps_3d(resultat, dossier_sortie, chemin_gps_csv):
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
                "sec_video": df_intrus["seconde_video"].astype(int),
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