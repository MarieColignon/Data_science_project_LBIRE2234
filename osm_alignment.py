# -*- coding: utf-8 -*-
"""
RECALAGE SUR LES VOIES OPENSTREETMAP (map matching)
===================================================
Chaque image est placée sur la voie ferrée OSM la plus proche de SA position GPS (interpolée à
son instant réel). Il n'y a donc ni erreur cumulée le long du trajet, ni hypothèse de vitesse :
le recalage corrige seulement le bruit du GPS (quelques mètres à côté de la voie).

- Les voies sont téléchargées le long de la portion de trace couverte par les images analysées
  (API Overpass), puis gardées en cache dans tuiles_cache/osm/ (requête identique = pas de
  nouveau téléchargement).
- Une image à plus de ECART_MAX_RECALAGE_M d'une voie n'est pas recalée : elle garde sa
  position GPS (voie absente d'OSM, GPS très imprécis...).
- Sortie : trajet_recale_osm.shp (trajet du train recalé sur les voies) et, pour chaque image,
  lat_osm / lon_osm / ecart_osm_m dans le résultat.
"""

import hashlib
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import LineString
from shapely.strtree import STRtree

from utils import distances_gps, interpoler_trace_gps, lire_gps_csv

# Serveurs publics essayés dans l'ordre (le principal est souvent saturé : erreur 502)
SERVEURS_OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
# Overpass refuse (erreur 406) les requêtes sans User-Agent
EN_TETES_HTTP = {"User-Agent": "LBIRE2234-railway-pipeline/1.0 (projet etudiant)"}
DOSSIER_CACHE_OSM = Path(__file__).resolve().parent / "tuiles_cache" / "osm"

TYPES_VOIES = "rail|light_rail|narrow_gauge"
RAYON_RECHERCHE_M = 150        # voies cherchées à moins de 150 m de la trace
ECART_MAX_RECALAGE_M = 40.0    # au-delà, l'image n'est pas recalée
MAX_POINTS_REQUETE = 150       # la trace est sous-échantillonnée pour la requête
MARGE_TEMPS_S = 5.0            # portion de trace prise autour des images analysées


def telecharger_rails_osm(lats, lons, rayon_m=RAYON_RECHERCHE_M):
    """Voies ferrées OSM à moins de `rayon_m` de la trace (lats, lons), en EPSG:4326."""
    n = len(lats)
    pas = max(1, int(np.ceil(n / MAX_POINTS_REQUETE)))
    indices = list(range(0, n, pas))
    if indices[-1] != n - 1:
        indices.append(n - 1)
    points = ",".join(f"{lats[i]:.6f},{lons[i]:.6f}" for i in indices)
    requete = (f'[out:json][timeout:90];way["railway"~"^({TYPES_VOIES})$"]'
               f"(around:{rayon_m},{points});out geom;")

    cache = DOSSIER_CACHE_OSM / f"{hashlib.md5(requete.encode()).hexdigest()}.json"
    if cache.is_file():
        donnees = json.loads(cache.read_text(encoding="utf-8"))
        print(f"[OSM] Voies lues dans le cache : {cache.name}")
    else:
        donnees, erreurs = None, []
        for serveur in SERVEURS_OVERPASS:
            try:
                rep = requests.post(serveur, data={"data": requete}, headers=EN_TETES_HTTP, timeout=120)
                rep.raise_for_status()
                donnees = rep.json()
                break
            except Exception as exc:
                erreurs.append(f"{serveur} : {exc}")
        if donnees is None:
            raise RuntimeError("Overpass injoignable (" + " | ".join(erreurs) + ")")
        DOSSIER_CACHE_OSM.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(donnees), encoding="utf-8")

    lignes = [
        LineString([(pt["lon"], pt["lat"]) for pt in el["geometry"]])
        for el in donnees.get("elements", [])
        if el.get("type") == "way" and len(el.get("geometry", [])) >= 2
    ]
    if not lignes:
        raise RuntimeError(f"Aucune voie ferrée OSM à moins de {rayon_m} m de la trace GPS.")
    return gpd.GeoDataFrame(geometry=lignes, crs="EPSG:4326")


def _projeter_sur_voies(lats, lons, voies_m, arbre, crs_m):
    """Projette des points (degrés) sur la voie la plus proche.

    Renvoie (lats, lons, écarts en m, recalé oui/non). Un point à plus de ECART_MAX_RECALAGE_M
    de toute voie garde sa position d'origine.
    """
    pts_m = gpd.GeoSeries(gpd.points_from_xy(lons, lats), crs="EPSG:4326").to_crs(crs_m)
    (i_pts, i_voies), ecarts = arbre.query_nearest(
        pts_m.values, max_distance=ECART_MAX_RECALAGE_M, return_distance=True, all_matches=False
    )
    sortie = pts_m.copy()
    ecart = np.full(len(pts_m), np.nan)
    for i_pt, i_voie, d in zip(i_pts, i_voies, ecarts):
        voie = voies_m[i_voie]
        sortie.iloc[i_pt] = voie.interpolate(voie.project(pts_m.iloc[i_pt]))
        ecart[i_pt] = d
    sortie_ll = sortie.to_crs(epsg=4326)
    return sortie_ll.y.to_numpy(), sortie_ll.x.to_numpy(), ecart, ~np.isnan(ecart)


def recaler_sur_rails_osm(resultat, chemin_gps_csv, dossier_sortie="output"):
    """Recale chaque image de `resultat["frames"]` sur la voie OSM la plus proche de sa position GPS."""
    if not chemin_gps_csv or not os.path.exists(chemin_gps_csv):
        print(f"[OSM] CSV GPS introuvable ({chemin_gps_csv}), recalage ignoré.")
        return resultat
    frames = resultat.get("frames", [])
    if not frames:
        return resultat

    try:
        trace = distances_gps(lire_gps_csv(chemin_gps_csv))
        temps_img = np.array([float(f.get("sec", i)) for i, f in enumerate(frames)])
        pos_img = interpoler_trace_gps(trace, temps_img)

        # Portion de la trace couverte par les images analysées (+ les positions des images)
        dans_portion = ((trace["temps_s"] >= temps_img.min() - MARGE_TEMPS_S)
                        & (trace["temps_s"] <= temps_img.max() + MARGE_TEMPS_S))
        portion = trace[dans_portion]
        t_q = np.r_[portion["temps_s"].to_numpy(), temps_img]
        ordre = np.argsort(t_q, kind="stable")
        lats_q = np.r_[portion["lat"].to_numpy(), pos_img["lat"]][ordre]
        lons_q = np.r_[portion["lon"].to_numpy(), pos_img["lon"]][ordre]
        print(f"[OSM] Recherche des voies le long de la trace ({len(lats_q)} points, rayon {RAYON_RECHERCHE_M} m)...")

        gdf_osm = telecharger_rails_osm(lats_q, lons_q)
        crs_m = gdf_osm.estimate_utm_crs()
        voies_m = gdf_osm.to_crs(crs_m).geometry.to_numpy()
        arbre = STRtree(voies_m)

        # 1. Chaque image sur la voie la plus proche de sa position GPS
        lat_i, lon_i, ecart_i, ok_i = _projeter_sur_voies(pos_img["lat"], pos_img["lon"], voies_m, arbre, crs_m)
        for f, la, lo, e, ok in zip(frames, lat_i, lon_i, ecart_i, ok_i):
            f["ecart_osm_m"] = round(float(e), 1) if ok else None
            if ok:
                f["lat_osm"], f["lon_osm"] = float(la), float(lo)
                # lat/lon standards : utilisés par le reste du code
                f["lat"], f["lon"] = float(la), float(lo)

        # 2. Trajet recalé : la trace GPS de la portion, point par point
        lat_t, lon_t, _, ok_t = _projeter_sur_voies(lats_q, lons_q, voies_m, arbre, crs_m)
        trajet = LineString(list(zip(lon_t, lat_t)))
        longueur_m = gpd.GeoSeries([trajet], crs="EPSG:4326").to_crs(crs_m).length.iloc[0]
        os.makedirs(dossier_sortie, exist_ok=True)
        gpd.GeoDataFrame(
            {"nom": ["Trajet_Recale_OSM"], "longueur_m": [round(float(longueur_m), 1)],
             "nb_points": [len(lat_t)], "pct_recale": [round(100.0 * ok_t.mean(), 1)]},
            geometry=[trajet], crs="EPSG:4326",
        ).to_file(os.path.join(dossier_sortie, "trajet_recale_osm.shp"), encoding="utf-8")

        nb_ok = int(ok_i.sum())
        if nb_ok:
            print(f"[SUCCÈS-OSM] {nb_ok}/{len(frames)} images recalées sur les voies OSM "
                  f"(écart GPS-voie médian {np.nanmedian(ecart_i):.1f} m, max {np.nanmax(ecart_i):.1f} m) ; "
                  f"trajet recalé : {longueur_m:.0f} m.")
        else:
            print(f"[AVERTISSEMENT-OSM] Aucune image à moins de {ECART_MAX_RECALAGE_M:g} m d'une voie OSM : "
                  "positions GPS conservées.")
        if nb_ok < len(frames):
            print(f"[OSM] {len(frames) - nb_ok} image(s) à plus de {ECART_MAX_RECALAGE_M:g} m d'une voie : "
                  "position GPS conservée.")
    except Exception as e:
        print(f"[AVERTISSEMENT-OSM] Échec du recalage OSM : {e}")

    return resultat
