import os
import re
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import linemerge, substring


def _parse_coord(val):
    if isinstance(val, (int, float)):
        return float(val)
    m = re.match(r"([NSEW])?\s*(\d+)[°\s]+(\d+)['\s]+([\d.]+)", str(val).strip())
    if m:
        hemi, d, mn, s = m.groups()
        dd = float(d) + float(mn) / 60.0 + float(s) / 3600.0
        return -dd if hemi in ("S", "W") else dd
    return float(val)


def telecharger_rails_osm(lat_centre, lon_centre, rayon_m=4000):
    """Télécharge toutes les voies ferrées OpenStreetMap autour du point de départ."""
    overpass_url = "https://overpass-api.de/api/interpreter"
    requete = f"""
    [out:json][timeout:25];
    (
      way["railway"="rail"](around:{rayon_m},{lat_centre},{lon_centre});
    );
    out geom;
    """
    rep = requests.post(overpass_url, data={"data": requete}, timeout=30)
    rep.raise_for_status()
    lignes = [
        LineString([(pt["lon"], pt["lat"]) for pt in el["geometry"]])
        for el in rep.json().get("elements", [])
        if el.get("type") == "way" and len(el.get("geometry", [])) >= 2
    ]
    if not lignes:
        raise RuntimeError(f"Aucune voie ferrée OSM trouvée autour de ({lat_centre}, {lon_centre}).")
    return gpd.GeoDataFrame(geometry=lignes, crs="EPSG:4326")


def recaler_sur_rails_osm(resultat_3d, chemin_gps_csv, dossier_sortie="output", sens_inverse=False):
    """
    Recale les frames et intrusions de `resultat_3d` sur la géométrie réelle des rails OSM
    en avançant de `dist_m` depuis le point GPS de départ.
    """
    if not chemin_gps_csv or not os.path.exists(chemin_gps_csv):
        print(f"[OSM] CSV GPS introuvable ({chemin_gps_csv}), recalage ignoré.")
        return resultat_3d

    try:
        df_gps = pd.read_csv(chemin_gps_csv)
        col_sec = "seconde_video" if "seconde_video" in df_gps.columns else "seconde"
        lat_col = "lat_dd" if "lat_dd" in df_gps.columns else "latitude"
        lon_col = "lon_dd" if "lon_dd" in df_gps.columns else "longitude"

        df_gps["lat_clean"] = df_gps[lat_col].apply(_parse_coord)
        df_gps["lon_clean"] = df_gps[lon_col].apply(_parse_coord)
        df_gps = df_gps.sort_values(col_sec).reset_index(drop=True)

        lat_dep = float(df_gps["lat_clean"].iloc[0])
        lon_dep = float(df_gps["lon_clean"].iloc[0])
        print(f"[OSM] Point GPS de départ détecté : {lat_dep:.6f}, {lon_dep:.6f}")

        # Téléchargement OSM + projection métrique locale automatique
        gdf_osm = telecharger_rails_osm(lat_dep, lon_dep, rayon_m=4000)
        utm_crs = gdf_osm.estimate_utm_crs()
        gdf_osm_m = gdf_osm.to_crs(utm_crs)

        pt_dep_m = gpd.GeoSeries([Point(lon_dep, lat_dep)], crs="EPSG:4326").to_crs(utm_crs).iloc[0]

        # Fusion des tronçons connectés et sélection du rail le plus proche
        union_rails = linemerge(gdf_osm_m.geometry.unary_union)
        if union_rails.geom_type == "MultiLineString":
            rail_continu = min(union_rails.geoms, key=lambda g: g.distance(pt_dep_m))
        else:
            rail_continu = union_rails

        # Détection du sens de circulation (ou inversion manuelle)
        pt_fin_m = gpd.GeoSeries(
            [Point(float(df_gps["lon_clean"].iloc[-1]), float(df_gps["lat_clean"].iloc[-1]))],
            crs="EPSG:4326"
        ).to_crs(utm_crs).iloc[0]

        d_start = rail_continu.project(pt_dep_m)
        d_end = rail_continu.project(pt_fin_m)
        if (d_end < d_start and abs(d_end - d_start) > 10.0) or sens_inverse:
            rail_continu = LineString(list(rail_continu.coords)[::-1])
            d_start = rail_continu.project(pt_dep_m)

        # Projection de chaque frame le long du rail OSM selon dist_m
        frames = resultat_3d.get("frames", [])
        points_m = []
        dist_max = 0.0
        for idx, f in enumerate(frames):
            dist_m = float(f.get("dist_m", idx * 8.33))
            dist_max = max(dist_max, dist_m)
            pt_m = rail_continu.interpolate(min(d_start + dist_m, rail_continu.length))
            points_m.append(pt_m)

        pts_wgs84 = gpd.GeoSeries(points_m, crs=utm_crs).to_crs(epsg=4326)
        for f, pt_ll in zip(frames, pts_wgs84):
            f["lat_osm"] = float(pt_ll.y)
            f["lon_osm"] = float(pt_ll.x)
            # On met aussi à jour lat/lon standards pour que tout le reste du code en profite
            f["lat"] = float(pt_ll.y)
            f["lon"] = float(pt_ll.x)

        # Export des Shapefiles recalés sur OpenStreetMap
        os.makedirs(dossier_sortie, exist_ok=True)
        troncon = substring(rail_continu, d_start, min(d_start + dist_max, rail_continu.length))
        gpd.GeoDataFrame(
            {"nom": ["Trajet_Recale_OSM"], "longueur_m": [round(troncon.length, 1)]},
            geometry=[troncon],
            crs=utm_crs
        ).to_crs(epsg=4326).to_file(os.path.join(dossier_sortie, "trajet_recale_osm.shp"), encoding="utf-8")

        print(f"[SUCCÈS-OSM] {len(frames)} frames recalées sur les rails OpenStreetMap ({troncon.length:.0f} m).")
    except Exception as e:
        print(f"[AVERTISSEMENT-OSM] Échec du recalage OSM : {e}")

    return resultat_3d