# -*- coding: utf-8 -*-
"""
MODULE DE GÉNÉRATION DU RAPPORT HTML UNIFIÉ 3D (4 ONGLETS + LEAFLET + ÉVOLUTION)
================================================================================
  - Onglet 1 : Moniteur Tracé Rectiligne 3D (Canvas interactif + 3 Gabarits)
  - Onglet 2 : Rapport d'Incidents 3D (KPIs + Cartes détaillées des intrusions)
  - Onglet 3 : Carte Leaflet (Tuiles OSM sombres nettes + Frontière pays en rouge + Import SHP/ZIP)
  - Onglet 4 : Évolution Temporelle des Objets 3D (via generer_bloc_html_evolution_objets)
"""

import os
import re
import glob
import json
import math
import pandas as pd

try:
    from export_sig import dms_to_dd as _dms_export_sig
except Exception:
    _dms_export_sig = None

try:
    from graphe_evolution_objet import generer_bloc_html_evolution_objets
except Exception:
    generer_bloc_html_evolution_objets = None

CENTRES_PAYS_ISO3 = {
    "BEL": (50.50, 4.47, 8),
    "DZA": (28.03, 1.66, 5),     "AGO": (-11.20, 17.87, 6),   "BEN": (9.31, 2.32, 7),
    "BWA": (-22.33, 24.68, 6),   "BFA": (12.24, -1.56, 7),    "BDI": (-3.37, 29.92, 8),
    "CPV": (16.00, -24.01, 8),   "CMR": (7.37, 12.35, 6),     "CAF": (6.61, 20.94, 6),
    "TCD": (15.45, 18.73, 5),    "COM": (-11.88, 43.87, 9),   "COG": (-0.23, 15.83, 6),
    "COD": (-4.04, 21.76, 5),    "CIV": (7.54, -5.55, 7),     "DJI": (11.83, 42.59, 8),
    "EGY": (26.82, 30.80, 6),    "GNQ": (1.65, 10.27, 8),     "ERI": (15.18, 39.78, 7),
    "SWZ": (-26.52, 31.47, 9),   "ETH": (9.15, 40.49, 6),     "GAB": (-0.80, 11.61, 7),
    "GMB": (13.44, -15.31, 9),   "GHA": (7.95, -1.02, 7),     "GIN": (9.95, -9.70, 7),
    "GNB": (11.80, -15.18, 8),   "KEN": (-0.02, 37.91, 6),    "LSO": (-29.61, 28.23, 8),
    "LBR": (6.43, -9.43, 7),     "LBY": (26.34, 17.23, 5),    "MDG": (-18.77, 46.87, 6),
    "MWI": (-13.25, 34.30, 7),   "MLI": (17.57, -4.00, 5),    "MRT": (21.01, -10.94, 6),
    "MUS": (-20.35, 57.55, 10),  "MAR": (31.79, -7.09, 6),    "MOZ": (-18.67, 35.53, 6),
    "NAM": (-22.96, 18.49, 6),   "NER": (17.61, 8.08, 6),     "NGA": (9.08, 8.68, 6),
    "RWA": (-1.94, 29.87, 9),    "STP": (0.19, 6.61, 10),     "SEN": (14.50, -14.45, 7),
    "SYC": (-4.68, 55.49, 10),   "SLE": (8.46, -11.78, 8),    "SOM": (5.15, 46.20, 6),
    "ZAF": (-30.56, 22.94, 5),   "SSD": (6.88, 31.31, 6),     "SDN": (12.86, 30.22, 5),
    "TZA": (-6.37, 34.89, 6),    "TGO": (8.62, 0.82, 7),      "TUN": (33.89, 9.54, 7),
    "UGA": (1.37, 32.29, 7),     "ZMB": (-13.13, 27.85, 6),   "ZWE": (-19.02, 29.15, 6),
}

NOM_PAYS_VERS_ISO3 = {
    "BELGIUM": "BEL", "BELGIQUE": "BEL", "BELGIE": "BEL",
    "ALGERIA": "DZA", "ALGERIE": "DZA", "ANGOLA": "AGO", "BENIN": "BEN",
    "BOTSWANA": "BWA", "BURKINA FASO": "BFA", "BURUNDI": "BDI", "CAPE VERDE": "CPV",
    "CAMEROON": "CMR", "CAMEROUN": "CMR", "CENTRAL AFRICAN REPUBLIC": "CAF",
    "CHAD": "TCD", "TCHAD": "TCD", "COMOROS": "COM", "CONGO": "COG",
    "CONGO (BRAZZAVILLE)": "COG", "CONGO (DRC)": "COD", "DR CONGO": "COD",
    "IVORY COAST": "CIV", "COTE D'IVOIRE": "CIV", "DJIBOUTI": "DJI",
    "EGYPT": "EGY", "EGYPTE": "EGY", "EQUATORIAL GUINEA": "GNQ", "ERITREA": "ERI",
    "ESWATINI": "SWZ", "ETHIOPIA": "ETH", "ETHIOPIE": "ETH", "GABON": "GAB",
    "GAMBIA": "GMB", "GHANA": "GHA", "GUINEA": "GIN", "GUINEA-BISSAU": "GNB",
    "KENYA": "KEN", "LESOTHO": "LSO", "LIBERIA": "LBR", "LIBYA": "LBY",
    "MADAGASCAR": "MDG", "MALAWI": "MWI", "MALI": "MLI", "MAURITANIA": "MRT",
    "MAURITIUS": "MUS", "MOROCCO": "MAR", "MAROC": "MAR", "MOZAMBIQUE": "MOZ",
    "NAMIBIA": "NAM", "NIGER": "NER", "NIGERIA": "NGA", "RWANDA": "RWA",
    "SAO TOME AND PRINCIPE": "STP", "SENEGAL": "SEN", "SEYCHELLES": "SYC",
    "SIERRA LEONE": "SLE", "SOMALIA": "SOM", "SOUTH AFRICA": "ZAF",
    "SOUTH SUDAN": "SSD", "SUDAN": "SDN", "TANZANIA": "TZA", "TOGO": "TGO",
    "TUNISIA": "TUN", "TUNISIE": "TUN", "UGANDA": "UGA", "ZAMBIA": "ZMB",
    "ZIMBABWE": "ZWE",
}


def _normaliser_code_pays(pays_val):
    if not pays_val:
        return "NGA"
    s = str(pays_val).strip().upper()
    if s in CENTRES_PAYS_ISO3:
        return s
    return NOM_PAYS_VERS_ISO3.get(s, "NGA")


def _dms_vers_decimal(val):
    if pd.isna(val):
        return None
    if _dms_export_sig is not None:
        try:
            res = _dms_export_sig(val)
            if res is not None and not pd.isna(res):
                return float(res)
        except Exception:
            pass
    s = str(val).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        pass
    m = re.search(
        r"([NSEW])?\s*(\d+(?:\.\d+)?)[°\s]+(\d+(?:\.\d+)?)['\s]+(\d+(?:\.\d+)?)[\"']?\s*([NSEW])?",
        s,
        re.IGNORECASE,
    )
    if m:
        h1, deg, minutes, sec, h2 = m.groups()
        hemi = (h1 or h2 or "").upper()
        dec = float(deg) + float(minutes) / 60.0 + float(sec) / 3600.0
        return -dec if hemi in ("S", "W") else dec
    return None


def _lire_sommets_shapefile_trajet(dossier_sortie="output"):
    motifs = [
        os.path.join(dossier_sortie, "*trajet*.shp"),
        os.path.join(dossier_sortie, "**", "*trajet*.shp"),
        os.path.join(dossier_sortie, "*trace*ligne*.shp"),
        os.path.join(dossier_sortie, "**", "*trace*ligne*.shp"),
        os.path.join(dossier_sortie, "*parcours*.shp"),
        os.path.join(dossier_sortie, "**", "*parcours*.shp"),
    ]
    candidats = []
    for m in motifs:
        for p in glob.glob(m, recursive=True):
            if p not in candidats:
                candidats.append(p)

    for shp_path in candidats:
        try:
            import geopandas as gpd
            gdf = gpd.read_file(shp_path)
            if gdf.crs is not None:
                gdf = gdf.to_crs(epsg=4326)
            coords_ll = []
            for geom in gdf.geometry:
                if geom is None:
                    continue
                if geom.geom_type == "LineString":
                    coords_ll.extend([(float(y), float(x)) for x, y in geom.coords])
                elif geom.geom_type == "MultiLineString":
                    for part in geom.geoms:
                        coords_ll.extend([(float(y), float(x)) for x, y in part.coords])
            if len(coords_ll) >= 2:
                print(f"[LEAFLET-SHP] Polyligne lue depuis : {shp_path} ({len(coords_ll)} sommets)")
                return coords_ll
        except Exception:
            try:
                import shapefile
                sf = shapefile.Reader(shp_path)
                coords_ll = []
                for shape in sf.shapes():
                    for x, y in shape.points:
                        coords_ll.append((float(y), float(x)))
                if len(coords_ll) >= 2:
                    return coords_ll
            except Exception:
                pass
    return None


def _interpoler_sur_polyligne(coords_ll, ratio):
    if len(coords_ll) == 1:
        return coords_ll[0]
    dists = [0.0]
    for i in range(1, len(coords_ll)):
        dlat = coords_ll[i][0] - coords_ll[i - 1][0]
        dlon = coords_ll[i][1] - coords_ll[i - 1][1]
        dists.append(dists[-1] + math.hypot(dlat, dlon))
    total = dists[-1]
    if total <= 0:
        return coords_ll[0]
    cible = max(0.0, min(1.0, ratio)) * total
    for i in range(1, len(dists)):
        if dists[i] >= cible:
            seg = dists[i] - dists[i - 1]
            t = (cible - dists[i - 1]) / seg if seg > 0 else 0.0
            lat = coords_ll[i - 1][0] + t * (coords_ll[i][0] - coords_ll[i - 1][0])
            lon = coords_ll[i - 1][1] + t * (coords_ll[i][1] - coords_ll[i - 1][1])
            return (lat, lon)
    return coords_ll[-1]


def _preparer_donnees_leaflet(frames, chemin_gps_csv=None, dossier_sortie="output", pays_iso3=None):
    points = []
    mode_geo = False
    polyligne_shp = _lire_sommets_shapefile_trajet(dossier_sortie=dossier_sortie)

    if polyligne_shp and len(frames) > 0:
        mode_geo = True
        dist_max = max(float(f.get("dist_m", idx * 8.33)) for idx, f in enumerate(frames))
        for idx, f in enumerate(frames):
            dist_m = float(f.get("dist_m", idx * 8.33))
            ratio = (dist_m / dist_max) if dist_max > 0 else (idx / max(1, len(frames) - 1))
            lat, lon = _interpoler_sur_polyligne(polyligne_shp, ratio)
            points.append({
                "idx": idx,
                "sec": f.get("sec", idx),
                "frame_nom": f.get("frame_nom", ""),
                "pk": f.get("pk", ""),
                "dist_m": round(dist_m, 1),
                "lat": round(lat, 7),
                "lon": round(lon, 7),
                "collision": bool(f.get("collision", False)),
                "collision_type": f.get("collision_type", ""),
                "intrusion_pct": float(f.get("intrusion_pct", 0.0)),
                "img_path": f.get("img_path", ""),
            })

    if not mode_geo:
        avec_osm = [f for f in frames if f.get("lat_osm") is not None and f.get("lon_osm") is not None]
        if len(avec_osm) >= 2:
            mode_geo = True
            for idx, f in enumerate(frames):
                if f.get("lat_osm") is None or f.get("lon_osm") is None:
                    continue
                points.append({
                    "idx": idx,
                    "sec": f.get("sec", idx),
                    "frame_nom": f.get("frame_nom", ""),
                    "pk": f.get("pk", ""),
                    "dist_m": round(float(f.get("dist_m", 0.0)), 1),
                    "lat": float(f["lat_osm"]),
                    "lon": float(f["lon_osm"]),
                    "collision": bool(f.get("collision", False)),
                    "collision_type": f.get("collision_type", ""),
                    "intrusion_pct": float(f.get("intrusion_pct", 0.0)),
                    "img_path": f.get("img_path", ""),
                })

    if not mode_geo and chemin_gps_csv and os.path.exists(chemin_gps_csv):
        try:
            df_gps = pd.read_csv(chemin_gps_csv, sep=None, engine="python")
        except Exception:
            df_gps = pd.read_csv(chemin_gps_csv)
        col_lat = next((c for c in df_gps.columns if "lat" in c.lower()), None)
        col_lon = next((c for c in df_gps.columns if "lon" in c.lower()), None)
        if col_lat and col_lon:
            df_gps["lat_dec"] = df_gps[col_lat].apply(_dms_vers_decimal)
            df_gps["lon_dec"] = df_gps[col_lon].apply(_dms_vers_decimal)
            df_gps = df_gps.dropna(subset=["lat_dec", "lon_dec"]).reset_index(drop=True)
            if len(df_gps) >= 2:
                coords_uniques = set(zip(df_gps["lat_dec"].round(6), df_gps["lon_dec"].round(6)))
                if len(coords_uniques) > 1:
                    mode_geo = True
                    polyligne_shp = list(zip(df_gps["lat_dec"].astype(float), df_gps["lon_dec"].astype(float)))
                    for idx, f in enumerate(frames):
                        row = df_gps.iloc[min(idx, len(df_gps) - 1)]
                        points.append({
                            "idx": idx,
                            "sec": f.get("sec", idx),
                            "frame_nom": f.get("frame_nom", ""),
                            "pk": f.get("pk", ""),
                            "dist_m": round(float(f.get("dist_m", 0.0)), 1),
                            "lat": float(row["lat_dec"]),
                            "lon": float(row["lon_dec"]),
                            "collision": bool(f.get("collision", False)),
                            "collision_type": f.get("collision_type", ""),
                            "intrusion_pct": float(f.get("intrusion_pct", 0.0)),
                            "img_path": f.get("img_path", ""),
                        })

    if not mode_geo:
        points = []
        for idx, f in enumerate(frames):
            dist_m = float(f.get("dist_m", idx * 8.33))
            deport_m = float(f.get("deport_lateral_m", 0.0))
            points.append({
                "idx": idx,
                "sec": f.get("sec", idx),
                "frame_nom": f.get("frame_nom", ""),
                "pk": f.get("pk", ""),
                "dist_m": round(dist_m, 1),
                "lat": round(dist_m, 2),
                "lon": round(deport_m, 2),
                "collision": bool(f.get("collision", False)),
                "collision_type": f.get("collision_type", ""),
                "intrusion_pct": float(f.get("intrusion_pct", 0.0)),
                "img_path": f.get("img_path", ""),
            })

    code_iso = _normaliser_code_pays(pays_iso3)
    centre_pays = CENTRES_PAYS_ISO3.get(code_iso, (9.08, 8.68, 6))
    return {
        "mode_geo": mode_geo,
        "pays_iso3": code_iso,
        "pays_label": str(pays_iso3 or code_iso),
        "centre_pays": list(centre_pays),
        "polyligne_shp": polyligne_shp or [],
        "points": points,
    }


def exporter_dashboard_interactif_3d(
    resultat,
    dossier_sortie="output",
    nom_fichier="trace_interactif_3d.html",
    chemin_gps_csv=None,
    chemin_reference_t0=None,
    pays_iso3=None,
):
    os.makedirs(dossier_sortie, exist_ok=True)
    chemin_sortie = os.path.join(dossier_sortie, nom_fichier)

    frames = resultat.get("frames", [])
    uniques = resultat.get("intrusions_uniques", [])
    tableau_gab = resultat.get("tableau_gabarits", [])
    payload_leaflet = _preparer_donnees_leaflet(
        frames,
        chemin_gps_csv=chemin_gps_csv,
        dossier_sortie=dossier_sortie,
        pays_iso3=pays_iso3,
    )

    if generer_bloc_html_evolution_objets is not None:
        bloc_evolution_html = generer_bloc_html_evolution_objets(resultat, dossier_sortie=dossier_sortie)
    else:
        bloc_evolution_html = "<div class='card'><p style='color:#94a3b8;'>Module graphe_evolution_objet non disponible.</p></div>"

    total_frames = len(frames)
    frames_intrusions = [f for f in frames if f.get("collision", False)]
    nb_intrusions = len(frames_intrusions)
    max_intrusion = max((f.get("intrusion_pct", 0.0) for f in frames), default=0.0)

    cartes_incidents_html = ""
    for f in frames_intrusions:
        sec = f.get("sec", 0)
        minutes, secondes = divmod(sec, 60)
        heures, minutes = divmod(minutes, 60)
        timestamp_str = f"{heures:02d}:{minutes:02d}:{secondes:02d}"
        img_src = f.get("img_path", "")
        img_html = (
            f'<a href="{img_src}" target="_blank"><img src="{img_src}" alt="Aperçu {f.get("frame_nom")}" loading="lazy"/></a>'
            if img_src else '<p style="color:#64748b;">Image non disponible</p>'
        )
        cartes_incidents_html += f"""
        <div class="incident-card">
            <div class="incident-header">
                <span class="badge badge-danger">INTRUSION 3D</span>
                <strong>Position :</strong> <span class="pk-highlight">{f.get('pk', '-')}</span> (+{f.get('dist_m', 0.0)} m) |
                <strong>Frame :</strong> {f.get('frame_nom', '-')} |
                <strong>Timestamp :</strong> {timestamp_str} ({sec}s) |
                <strong>Objet(s) :</strong> {f.get('collision_type', '-')} |
                <strong>Intrusion max :</strong> <span class="pct-highlight">{f.get('intrusion_pct', 0.0):.1f}%</span>
            </div>
            <div class="incident-body">
                {img_html}
                <p class="legend">Cliquer sur l'image pour l'ouvrir en taille réelle.</p>
            </div>
        </div>
        """

    contenu_incidents = cartes_incidents_html if nb_intrusions > 0 else (
        '<div class="empty-state">Aucune intrusion 3D détectée sur l\'ensemble des frames. Voie 100% dégagée.</div>'
    )

    donnees_json = json.dumps(frames, ensure_ascii=False)
    uniques_json = json.dumps(uniques, ensure_ascii=False)
    tableau_json = json.dumps(tableau_gab, ensure_ascii=False)
    leaflet_json = json.dumps(payload_leaflet, ensure_ascii=False)

    html_code = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Supervision Gabarit Ferroviaire 3D — Rapport Unifié</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/shpjs@latest/dist/shp.js"></script>
    <style>
        :root {{
            --bg-dark: #070d19;
            --surface-dark: #131d31;
            --border-dark: #243552;
            --accent: #38bdf8;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }}
        body {{ background: var(--bg-dark); color: #f8fafc; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}

        header {{
            background: var(--surface-dark); padding: 0 20px; height: 50px;
            border-bottom: 1px solid var(--border-dark); display: flex;
            justify-content: space-between; align-items: center; flex-shrink: 0;
        }}
        .header-left {{ display: flex; align-items: center; gap: 24px; height: 100%; }}
        .app-title {{ font-weight: 700; font-size: 0.95rem; color: #f8fafc; }}
        .tabs-nav {{ display: flex; gap: 6px; height: 100%; align-items: flex-end; }}
        .tab-btn {{
            background: transparent; border: none; border-bottom: 3px solid transparent;
            color: #94a3b8; padding: 12px 14px; font-size: 0.84rem; font-weight: 600;
            cursor: pointer; transition: all 0.15s ease;
        }}
        .tab-btn:hover {{ color: #f8fafc; background: rgba(255,255,255,0.03); }}
        .tab-btn.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
        .tab-badge {{ background: #dc2626; color: #fff; font-size: 0.72rem; padding: 1px 6px; border-radius: 10px; margin-left: 6px; }}

        .tab-content {{ display: none; flex: 1; height: calc(100vh - 50px); overflow: hidden; }}
        .tab-content.active {{ display: flex; }}

        /* ONGLET 1 */
        .layout-trace {{ flex: 1; display: grid; grid-template-columns: 1fr 560px; height: 100%; width: 100%; }}
        .canvas-wrapper {{ position: relative; width: 100%; height: 100%; background: #0b1526; overflow: hidden; }}
        #traceCanvas {{ width: 100%; height: 100%; cursor: grab; display: block; }}
        .toolbar {{ position: absolute; top: 12px; left: 56px; display: flex; gap: 8px; z-index: 1000; flex-wrap: wrap; }}
        .btn {{ background: var(--surface-dark); border: 1px solid var(--border-dark); color: #fff; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-size: 0.8rem; font-weight: 600; }}
        .btn:hover {{ background: #1e3a5f; }}
        .btn-accent {{ background: #0284c7; border-color: #38bdf8; }}
        .btn-accent:hover {{ background: #0369a1; }}

        .sidebar {{ background: var(--surface-dark); border-left: 1px solid var(--border-dark); padding: 12px 16px; display: flex; flex-direction: column; gap: 8px; height: 100%; overflow: hidden; }}
        .section-title {{ color: var(--accent); font-size: 0.88rem; font-weight: 700; flex-shrink: 0; display: flex; justify-content: space-between; }}
        .summary-table {{ width: 100%; border-collapse: collapse; background: var(--bg-dark); border: 1px solid var(--border-dark); font-size: 0.74rem; flex-shrink: 0; }}
        .summary-table th, .summary-table td {{ border: 1px solid var(--border-dark); padding: 5px 6px; text-align: left; }}
        .summary-table th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
        .alerts-scroll-box {{ background: var(--bg-dark); border: 1px solid var(--border-dark); border-radius: 6px; padding: 6px 8px; max-height: 115px; min-height: 54px; overflow-y: auto; flex-shrink: 0; font-size: 0.78rem; }}
        .img-container {{ width: 100%; height: 245px; flex-shrink: 0; background: var(--bg-dark); border: 1px solid var(--border-dark); border-radius: 6px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
        .img-container img {{ width: 100%; height: 100%; object-fit: contain; }}
        .info-card {{ background: var(--bg-dark); border: 1px solid var(--border-dark); padding: 8px 10px; border-radius: 6px; font-size: 0.80rem; line-height: 1.5; overflow-y: auto; flex: 1; }}
        .badge-alert {{ background: rgba(239,68,68,0.15); border: 1px solid #ef4444; padding: 4px 7px; border-radius: 4px; margin-top: 4px; cursor: pointer; }}

        /* ONGLET 2 */
        #tab-incidents {{ background: #f8fafc; color: #1e293b; overflow-y: auto; padding: 24px; display: none; }}
        #tab-incidents.active {{ display: block; }}
        .report-container {{ max-width: 1100px; margin: 0 auto; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 20px 0; }}
        .kpi-card {{ background: #fff; padding: 18px; border-radius: 8px; border: 1px solid #e2e8f0; }}
        .kpi-title {{ font-size: 0.82rem; color: #64748b; text-transform: uppercase; font-weight: 600; }}
        .kpi-value {{ font-size: 1.8rem; font-weight: 700; margin-top: 6px; color: #0f172a; }}
        .kpi-value.danger {{ color: #dc2626; }}
        .incident-card {{ background: #fff; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 24px; overflow: hidden; }}
        .incident-header {{ background: #f1f5f9; padding: 12px 18px; font-size: 0.92rem; border-bottom: 1px solid #e2e8f0; }}
        .incident-body {{ padding: 16px; text-align: center; }}
        .incident-body img {{ max-width: 72%; max-height: 400px; border-radius: 6px; border: 1px solid #cbd5e1; }}
        .badge {{ padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; color: #fff; margin-right: 8px; }}
        .badge-danger {{ background: #dc2626; }}
        .pk-highlight {{ font-weight: bold; color: #0284c7; }}
        .pct-highlight {{ color: #b91c1c; font-weight: bold; }}
        .empty-state {{ background: #fff; padding: 32px; text-align: center; border-radius: 8px; color: #16a34a; font-weight: 600; }}

        /* ONGLET 3 : LEAFLET (STYLE OSM SOMBRE GRIS/NOIR NET) */
        .layout-map {{ flex: 1; display: grid; grid-template-columns: 1fr 440px; height: 100%; width: 100%; }}
        #leafletMap {{ width: 100%; height: 100%; background: #0b1526; }}
        #leafletMap.dark-osm .leaflet-tile-pane {{
            filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%);
        }}
        .map-country-watermark {{
            position: absolute;
            bottom: 16px;
            left: 16px;
            z-index: 1000;
            background: rgba(19, 29, 49, 0.90);
            border: 1px solid #243552;
            color: #cbd5e1;
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.80rem;
            font-weight: 600;
            pointer-events: none;
        }}
        .map-sidebar {{ background: var(--surface-dark); border-left: 1px solid var(--border-dark); padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }}
        .legend-box {{ display: flex; gap: 14px; font-size: 0.78rem; color: #cbd5e1; background: var(--bg-dark); padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border-dark); flex-wrap: wrap; }}
        .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }}

        /* ONGLET 4 : ÉVOLUTION OBJETS 3D */
        #tab-evolution {{
            background: var(--bg-dark); color: #f8fafc; overflow-y: auto; padding: 20px 24px; display: none;
        }}
        #tab-evolution.active {{ display: block; }}
        .evolution-container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
        .card {{
            background: var(--surface-dark); border: 1px solid var(--border-dark);
            border-radius: 8px; padding: 16px 20px;
        }}
        .card h2 {{ font-size: 1.02rem; color: var(--accent); margin-bottom: 8px; }}
        .card table {{ width: 100%; border-collapse: collapse; font-size: 0.80rem; background: var(--bg-dark); }}
        .card th, .card td {{ border: 1px solid var(--border-dark); padding: 7px 9px; text-align: left; }}
        .card th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
    </style>
</head>
<body>
    <header>
        <div class="header-left">
            <div class="app-title">Analyse Gabarit Ferroviaire 3D</div>
            <nav class="tabs-nav">
                <button class="tab-btn active" onclick="switchTab('trace', this)">1. Tracé Rectiligne 3D</button>
                <button class="tab-btn" onclick="switchTab('incidents', this)">2. Rapport d'Intrusions <span class="tab-badge">{nb_intrusions}</span></button>
                <button class="tab-btn" onclick="switchTab('map', this)">3. Carte Parcours & Intrusions</button>
                <button class="tab-btn" onclick="switchTab('evolution', this)">4. Évolution des Objets 3D</button>
            </nav>
        </div>
        <div id="headerHint" style="font-size:0.82rem; color:#94a3b8;">Zoom : Molette | Déplacement : Clic maintenu</div>
    </header>

    <!-- ONGLET 1 -->
    <div id="tab-trace" class="tab-content active">
        <div class="layout-trace">
            <div class="canvas-wrapper">
                <div class="toolbar" style="left:16px;">
                    <button class="btn" onclick="zoomIn()">Zoom +</button>
                    <button class="btn" onclick="zoomOut()">Zoom -</button>
                    <button class="btn" onclick="resetView()">Réinitialiser vue</button>
                </div>
                <canvas id="traceCanvas"></canvas>
            </div>
            <div class="sidebar">
                <div class="section-title"><span>Synthèse par Type de Gabarit (3D)</span></div>
                <table class="summary-table" id="gabaritTable">
                    <thead><tr><th>Gabarit</th><th>Objets</th><th>Répartition</th><th>Trajet</th><th>Max</th><th>Zone PK</th></tr></thead>
                    <tbody></tbody>
                </table>
                <div class="section-title"><span>Intrusions Uniques Danger (<span id="countUniques">0</span>)</span></div>
                <div class="alerts-scroll-box" id="uniqueSummaryBox"></div>
                <div class="section-title"><span>Vérification de l'Image</span></div>
                <div class="img-container" id="imgBox"><span style="color:#64748b;">Cliquez sur une boîte ou une alerte</span></div>
                <div class="info-card" id="infoBox">Sélectionnez une portion du tracé pour inspecter l'image.</div>
            </div>
        </div>
    </div>

    <!-- ONGLET 2 -->
    <div id="tab-incidents" class="tab-content">
        <div class="report-container">
            <h1>Rapport Intrusions 3D</h1>
            <div class="kpi-grid">
                <div class="kpi-card"><div class="kpi-title">Frames analysées</div><div class="kpi-value">{total_frames}</div></div>
                <div class="kpi-card"><div class="kpi-title">Intrusions détectées</div><div class="kpi-value {'danger' if nb_intrusions > 0 else ''}">{nb_intrusions}</div></div>
                <div class="kpi-card"><div class="kpi-title">Intrusion maximale</div><div class="kpi-value {'danger' if max_intrusion > 0 else ''}">{max_intrusion:.1f}%</div></div>
            </div>
            <h2>Détail des Intrusions ({nb_intrusions})</h2>
            {contenu_incidents}
        </div>
    </div>

    <!-- ONGLET 3 : CARTE LEAFLET -->
    <div id="tab-map" class="tab-content">
        <div class="layout-map">
            <div class="canvas-wrapper">
                <div class="toolbar">
                    <button class="btn" onclick="centrerTrajetLeaflet()">Zoom Parcours</button>
                    <button class="btn" onclick="centrerPaysLeaflet()">Vue Pays ({payload_leaflet['pays_iso3']})</button>
                    <button class="btn" onclick="basculerFondCarte()">Fond Carte / Uni</button>
                    <button class="btn btn-accent" onclick="document.getElementById('shpUploadInput').click()">Importer Shapefile (.zip / .shp)</button>
                    <input type="file" id="shpUploadInput" accept=".zip,.shp,.geojson,.json" style="display:none;" onchange="chargerShapefileUtilisateur(this)">
                </div>
                <div id="leafletMap" class="dark-osm"></div>
                <div class="map-country-watermark">Pays : {payload_leaflet['pays_label']} ({payload_leaflet['pays_iso3']})</div>
            </div>
            <div class="map-sidebar">
                <div class="section-title">
                    <span>Parcours & Intrusions</span>
                    <span id="badgeModeLeaflet" style="font-size:0.74rem; color:#94a3b8;"></span>
                </div>
                <div class="legend-box">
                    <span><i class="dot" style="background:#22c55e;"></i>Départ</span>
                    <span><i class="dot" style="background:#38bdf8;"></i>Parcours</span>
                    <span><i class="dot" style="background:#f59e0b;"></i>SHP importé</span>
                    <span><i class="dot" style="background:#ef4444;"></i>Intrusion / Frontière</span>
                </div>
                <div class="info-card" id="mapInfoBox" style="flex:0 0 auto;">
                    Cliquez sur un point du tracé ou importez <strong>shapefiles_train_et_intrusions_3d.zip</strong> / <strong>.shp</strong> via le bouton bleu en haut de la carte.
                </div>
                <div class="img-container" id="mapImgBox" style="height:265px;">
                    <span style="color:#64748b;">Aperçu de la frame sélectionnée</span>
                </div>
                <div class="section-title"><span>Liste des intrusions sur le parcours</span></div>
                <div class="alerts-scroll-box" id="gpsAlertsList" style="max-height:160px;"></div>
            </div>
        </div>
    </div>

    <!-- ONGLET 4 : ÉVOLUTION TEMPORELLE DES OBJETS 3D -->
    <div id="tab-evolution" class="tab-content">
        <div class="evolution-container">
            {bloc_evolution_html}
        </div>
    </div>

    <script>
        const DATA = {donnees_json};
        const UNIQUES = {uniques_json};
        const TABLEAU_GAB = {tableau_json};
        const LEAFLET_DATA = {leaflet_json};

        let mapLeaflet = null;
        let polylineLeaflet = null;
        let coucheShpImporte = null;
        let coucheFrontierePays = null;
        let tuilesCarte = null;
        let fondCarteActif = true;

        function creerCarteGeoBase() {{
            const [lat0, lon0, zoom0] = LEAFLET_DATA.centre_pays;
            const m = L.map('leafletMap').setView([lat0, lon0], zoom0);

            const estHttp = window.location.protocol.startsWith('http');
            const urlTuiles = estHttp
                ? '/tuiles_osm/{{z}}/{{x}}/{{y}}.png'
                : 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}';

            tuilesCarte = L.tileLayer(urlTuiles, {{
                maxZoom: 19,
                attribution: '&copy; OpenStreetMap'
            }}).addTo(m);

            tuilesCarte.on('tileerror', () => {{
                if (tuilesCarte && m.hasLayer(tuilesCarte)) {{
                    m.removeLayer(tuilesCarte);
                    fondCarteActif = false;
                }}
            }});
            return m;
        }}

        async function chargerFrontierePays() {{
            if (!mapLeaflet || !LEAFLET_DATA.mode_geo || !LEAFLET_DATA.pays_iso3) return;
            const iso = LEAFLET_DATA.pays_iso3;
            const estHttp = window.location.protocol.startsWith('http');

            try {{
                let geojson = null;
                if (estHttp) {{
                    const resp = await fetch(`/frontiere/${{iso}}.geojson`);
                    if (resp.ok && resp.status === 200) {{
                        geojson = await resp.json();
                    }}
                }} else {{
                    const metaResp = await fetch(`https://www.geoboundaries.org/api/current/gbOpen/${{iso}}/ADM0/`);
                    if (metaResp.ok) {{
                        const meta = await metaResp.json();
                        const item = Array.isArray(meta) ? meta[0] : meta;
                        const url = item && (item.simplifiedGeometryGeoJSON || item.gjDownloadURL);
                        if (url) {{
                            const gjResp = await fetch(url);
                            if (gjResp.ok) geojson = await gjResp.json();
                        }}
                    }}
                }}

                if (!geojson) return;
                if (coucheFrontierePays) mapLeaflet.removeLayer(coucheFrontierePays);

                // Contour rouge uniquement (fillOpacity: 0) pour ne pas teinter l'intérieur de la carte
                coucheFrontierePays = L.geoJSON(geojson, {{
                    interactive: false,
                    style: {{
                        color: '#ef4444',
                        weight: 2.5,
                        opacity: 0.92,
                        fill: false,
                        fillOpacity: 0
                    }}
                }}).addTo(mapLeaflet);

                coucheFrontierePays.bringToBack();
            }} catch (err) {{
                console.warn('Impossible de charger la frontière du pays :', err);
            }}
        }}

        function basculerFondCarte() {{
            if (!mapLeaflet || !tuilesCarte) return;
            if (fondCarteActif) {{
                mapLeaflet.removeLayer(tuilesCarte);
                fondCarteActif = false;
            }} else {{
                tuilesCarte.addTo(mapLeaflet);
                fondCarteActif = true;
            }}
        }}

        function initLeafletMap() {{
            if (mapLeaflet) {{
                setTimeout(() => mapLeaflet.invalidateSize(), 120);
                return;
            }}

            const pts = LEAFLET_DATA.points || [];
            const badge = document.getElementById('badgeModeLeaflet');

            if (LEAFLET_DATA.mode_geo) {{
                badge.textContent = `SHP / GPS (${{LEAFLET_DATA.pays_iso3}})`;
                mapLeaflet = creerCarteGeoBase();
            }} else {{
                badge.textContent = 'Tracé local relatif (m)';
                mapLeaflet = L.map('leafletMap', {{
                    crs: L.CRS.Simple,
                    minZoom: -4,
                    maxZoom: 4
                }});
            }}

            if (pts.length === 0) {{
                if (!LEAFLET_DATA.mode_geo) mapLeaflet.setView([0, 0], 0);
                else chargerFrontierePays();
                return;
            }}

            const traceCoords = (LEAFLET_DATA.polyligne_shp && LEAFLET_DATA.polyligne_shp.length >= 2)
                ? LEAFLET_DATA.polyligne_shp
                : pts.map(p => [p.lat, p.lon]);

            polylineLeaflet = L.polyline(traceCoords, {{
                color: '#38bdf8',
                weight: 5,
                opacity: 0.95
            }}).addTo(mapLeaflet);

            L.circleMarker([pts[0].lat, pts[0].lon], {{
                radius: 7,
                fillColor: '#22c55e',
                color: '#ffffff',
                weight: 2,
                fillOpacity: 1
            }}).bindTooltip(`Départ (${{pts[0].pk}})`).addTo(mapLeaflet);

            const afficherTout = pts.length <= 25;
            pts.forEach(p => {{
                if (!p.collision && !afficherTout && p.idx % 5 !== 0) return;
                const marker = L.circleMarker([p.lat, p.lon], {{
                    radius: p.collision ? 8 : 5,
                    fillColor: p.collision ? '#ef4444' : '#0284c7',
                    color: '#ffffff',
                    weight: p.collision ? 2 : 1,
                    fillOpacity: 0.95
                }}).addTo(mapLeaflet);

                marker.bindTooltip(`${{p.pk}} (${{p.frame_nom}}) ${{p.collision ? '— ⚠ ' + p.collision_type : ''}}`);
                marker.on('click', () => afficherDetailsPointLeaflet(p));
            }});

            chargerFrontierePays();
            centrerTrajetLeaflet();
        }}

        async function chargerShapefileUtilisateur(input) {{
            const file = input.files && input.files[0];
            if (!file) return;

            const infoBox = document.getElementById('mapInfoBox');
            const badge = document.getElementById('badgeModeLeaflet');
            infoBox.innerHTML = `Chargement de <strong>${{file.name}}</strong>...`;

            try {{
                let geojsonData = null;
                const nameLower = file.name.toLowerCase();

                if (nameLower.endsWith('.geojson') || nameLower.endsWith('.json')) {{
                    const text = await file.text();
                    geojsonData = JSON.parse(text);
                }} else {{
                    const buffer = await file.arrayBuffer();
                    if (nameLower.endsWith('.shp')) {{
                        geojsonData = shp.parseShp(buffer);
                    }} else {{
                        geojsonData = await shp(buffer);
                    }}
                }}

                if (!LEAFLET_DATA.mode_geo && mapLeaflet) {{
                    mapLeaflet.remove();
                    mapLeaflet = null;
                    polylineLeaflet = null;
                    LEAFLET_DATA.mode_geo = true;
                    mapLeaflet = creerCarteGeoBase();
                    chargerFrontierePays();
                }} else if (!mapLeaflet) {{
                    LEAFLET_DATA.mode_geo = true;
                    mapLeaflet = creerCarteGeoBase();
                    chargerFrontierePays();
                }}

                if (coucheShpImporte) {{
                    mapLeaflet.removeLayer(coucheShpImporte);
                }}

                coucheShpImporte = L.geoJSON(geojsonData, {{
                    style: {{ color: '#f59e0b', weight: 5, opacity: 0.95 }},
                    pointToLayer: (feature, latlng) => {{
                        const props = feature.properties || {{}};
                        const isCol = Number(props.collision || 0) > 0 || String(props.niveau || '').includes('Danger');
                        return L.circleMarker(latlng, {{
                            radius: isCol ? 8 : 5,
                            fillColor: isCol ? '#ef4444' : '#f59e0b',
                            color: '#ffffff',
                            weight: 1.5,
                            fillOpacity: 0.95
                        }});
                    }},
                    onEachFeature: (feature, layer) => {{
                        if (feature.properties) {{
                            const lignes = Object.entries(feature.properties)
                                .map(([k, v]) => `<strong>${{k}}</strong>: ${{v}}`)
                                .join('<br>');
                            layer.bindPopup(lignes);
                        }}
                    }}
                }}).addTo(mapLeaflet);

                polylineLeaflet = coucheShpImporte;
                badge.textContent = `SHP importé : ${{file.name}}`;
                centrerTrajetLeaflet();
                infoBox.innerHTML = `<span style="color:#22c55e;font-weight:700;">Shapefile chargé avec succès :</span> ${{file.name}}<br>Cliquez sur un segment ou un point pour voir ses attributs.`;
            }} catch (err) {{
                console.error(err);
                infoBox.innerHTML = `<span style="color:#ef4444;font-weight:700;">Erreur lecture Shapefile :</span> ${{err.message}}`;
            }} finally {{
                input.value = '';
            }}
        }}

        function centrerTrajetLeaflet() {{
            if (!mapLeaflet || !polylineLeaflet) return;
            const b = polylineLeaflet.getBounds();
            if (b.isValid()) {{
                mapLeaflet.fitBounds(b, {{ padding: [50, 50] }});
            }}
        }}

        function centrerPaysLeaflet() {{
            if (!mapLeaflet || !LEAFLET_DATA.mode_geo) return;
            if (coucheFrontierePays && coucheFrontierePays.getBounds().isValid()) {{
                mapLeaflet.fitBounds(coucheFrontierePays.getBounds(), {{ padding: [20, 20] }});
            }} else {{
                const [lat0, lon0, zoom0] = LEAFLET_DATA.centre_pays;
                mapLeaflet.setView([lat0, lon0], zoom0);
            }}
        }}

        function afficherDetailsPointLeaflet(p) {{
            const coordTxt = LEAFLET_DATA.mode_geo
                ? `${{p.lat.toFixed(6)}}, ${{p.lon.toFixed(6)}}`
                : `Local (${{p.lat}} m, ${{p.lon}} m)`;
            document.getElementById('mapInfoBox').innerHTML = `
                <div><strong>Position :</strong> ${{p.pk}} (+${{p.dist_m}} m) — ${{p.frame_nom}}</div>
                <div><strong>Coordonnées :</strong> ${{coordTxt}}</div>
                <div><strong>Statut :</strong> ${{p.collision ? '<span style="color:#ef4444;font-weight:700;">INTRUSION 3D (' + p.collision_type + ')</span>' : '<span style="color:#22c55e;font-weight:700;">VOIE LIBRE</span>'}}</div>
                <div><strong>Intrusion max :</strong> ${{p.intrusion_pct}} %</div>
            `;
            if (p.img_path) {{
                document.getElementById('mapImgBox').innerHTML = `<a href="${{p.img_path}}" target="_blank" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;"><img src="${{p.img_path}}"></a>`;
            }}
        }}

        function focusIntrusionLeaflet(idx) {{
            const pt = (LEAFLET_DATA.points || []).find(x => x.idx === idx);
            if (!pt || !mapLeaflet) return;
            mapLeaflet.setView([pt.lat, pt.lon], LEAFLET_DATA.mode_geo ? 16 : 2);
            afficherDetailsPointLeaflet(pt);
        }}

        function renderGpsAlertsList() {{
            const box = document.getElementById('gpsAlertsList');
            const cols = (LEAFLET_DATA.points || []).filter(p => p.collision);
            if (cols.length === 0) {{
                box.innerHTML = `<div style="color:#22c55e; font-weight:600; padding:4px 0;">Aucune intrusion sur le parcours.</div>`;
                return;
            }}
            box.innerHTML = cols.map(p => `<div class="badge-alert" onclick="focusIntrusionLeaflet(${{p.idx}})"><strong>${{p.pk}}</strong> (${{p.frame_nom}}) — ${{p.collision_type}} (${{p.intrusion_pct}}%)</div>`).join('');
        }}

        function switchTab(tabName, btnElement) {{
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            btnElement.classList.add('active');
            document.getElementById('tab-' + tabName).classList.add('active');

            const hint = document.getElementById('headerHint');
            if (tabName === 'trace') {{
                hint.textContent = 'Zoom : Molette | Déplacement : Clic maintenu';
                resize();
            }} else if (tabName === 'map') {{
                hint.textContent = 'Carte interactive Leaflet — Cliquez sur un point ou importez un Shapefile';
                initLeafletMap();
            }} else if (tabName === 'evolution') {{
                hint.textContent = 'Analyse du rapprochement et de l\\'éloignement 3D des objets suivis';
                if (typeof window.rendreGraphiqueEvolution === 'function') {{
                    window.rendreGraphiqueEvolution();
                }}
            }} else {{
                hint.textContent = 'Vue chronologique des incidents détectés';
            }}
        }}

        // ONGLET 1 : TRACÉ RECTILIGNE
        const canvas = document.getElementById('traceCanvas');
        const ctx = canvas.getContext('2d');
        let zoom = 1.0, panX = 0, panY = 40, isDragging = false, startX, startY, selectedIdx = null;
        const largBox = 44, stepY = 28;

        function renderGabaritTable() {{
            const tbody = document.querySelector('#gabaritTable tbody');
            tbody.innerHTML = TABLEAU_GAB.map(r => {{
                const color = r.gabarit.includes('Danger') ? '#ef4444' : (r.gabarit.includes('Warning') ? '#f59e0b' : '#eab308');
                const detail = `P:${{r.nb_personnes}} V:${{r.nb_voitures}} Vég:${{r.nb_vegetation}} Infra:${{r.nb_infra || 0}}`;
                const maxTxt = r.gabarit.includes('Danger') ? `${{r.intrusion_max}}%` : '-';
                return `<tr><td style="color:${{color}}; font-weight:600;">${{r.gabarit}}</td><td style="font-weight:700;">${{r.total_objets}}</td><td>${{detail}}</td><td>${{r.frames_pct}}%</td><td>${{maxTxt}}</td><td style="color:#cbd5e1;">${{r.pk_zone}}</td></tr>`;
            }}).join('');
        }}

        function renderUniqueSummary() {{
            document.getElementById('countUniques').textContent = UNIQUES.length;
            const box = document.getElementById('uniqueSummaryBox');
            if (UNIQUES.length === 0) {{
                box.innerHTML = `<div style="color:#22c55e; font-weight:600; padding:4px 0;">Aucune intrusion directe dans le Gabarit 3D.</div>`;
                return;
            }}
            box.innerHTML = UNIQUES.map(u => `<div class="badge-alert" onclick="selectFrame(${{u.frame_debut}})"><strong>${{u.id}} (${{u.type}})</strong> — F${{u.frame_debut}} → F${{u.frame_fin}} | Max : ${{u.intrusion_max_pct}}%</div>`).join('');
        }}

        function resize() {{
            if (!canvas.parentElement) return;
            canvas.width = canvas.parentElement.clientWidth;
            canvas.height = canvas.parentElement.clientHeight;
            draw();
        }}

        function draw() {{
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.save();
            ctx.translate(canvas.width / 2 + panX, panY);
            ctx.scale(zoom, zoom);
            const cx = 0;
            DATA.forEach((d, i) => {{
                const yTop = i * stepY, yMid = yTop + stepY / 2;
                ctx.fillStyle = d.collision ? '#ef4444' : (d.zone_alerte.includes('Warning') ? '#f59e0b' : (d.zone_alerte.includes('Vigilance') ? '#eab308' : '#0284c7'));
                ctx.fillRect(cx - largBox / 2, yTop, largBox, stepY);
                ctx.strokeStyle = (i === selectedIdx) ? '#facc15' : 'rgba(255, 255, 255, 0.4)';
                ctx.lineWidth = (i === selectedIdx) ? 3 : 1;
                ctx.strokeRect(cx - largBox / 2, yTop, largBox, stepY);
                if (i % 5 === 0 || d.collision || d.zone_alerte !== 'Dégagé') {{
                    ctx.fillStyle = d.collision ? '#ef4444' : (d.zone_alerte !== 'Dégagé' ? '#f59e0b' : '#94a3b8');
                    ctx.font = '11px sans-serif';
                    let label = `${{d.pk}} (${{d.sec}}s)` + (d.collision ? ` - ⚠ ${{d.collision_type}}` : (d.zone_alerte !== 'Dégagé' ? ` - ⚡ ${{d.zone_alerte}}` : ''));
                    ctx.fillText(label, largBox / 2 + 14, yMid + 4);
                }}
            }});
            ctx.restore();
        }}

        function selectFrame(i) {{
            selectedIdx = i; draw();
            const d = DATA[i];
            document.getElementById('imgBox').innerHTML = d.img_path ? `<a href="${{d.img_path}}" target="_blank" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;"><img src="${{d.img_path}}"></a>` : `<span style="color:#64748b;">Image absente</span>`;
            const statutHtml = d.collision ? `<span style="color:#ef4444; font-weight:700;">DANGER 3D (${{d.collision_type}})</span>` : (d.zone_alerte !== 'Dégagé' ? `<span style="color:#f59e0b; font-weight:700;">${{d.zone_alerte}}</span>` : '<span style="color:#22c55e; font-weight:700;">VOIE LIBRE</span>');
            document.getElementById('infoBox').innerHTML = `<div><strong>Frame :</strong> ${{d.frame_nom}} (${{d.sec}}s) | <strong>PK :</strong> ${{d.pk}}</div><div><strong>Statut :</strong> ${{statutHtml}} | <strong>Intrusion :</strong> ${{d.intrusion_pct}} %</div><div><strong>Végétation :</strong> ${{d.pct_vegetation}} % | <strong>Infra/Bâti :</strong> ${{d.pct_infrastructure || 0}} %</div>`;
        }}

        canvas.addEventListener('click', (e) => {{
            const rect = canvas.getBoundingClientRect();
            const worldX = (e.clientX - rect.left - (canvas.width / 2 + panX)) / zoom;
            const worldY = (e.clientY - rect.top - panY) / zoom;
            if (worldX >= -largBox / 2 - 20 && worldX <= largBox / 2 + 220) {{
                const idx = Math.floor(worldY / stepY);
                if (idx >= 0 && idx < DATA.length) selectFrame(idx);
            }}
        }});
        canvas.addEventListener('wheel', (e) => {{ e.preventDefault(); zoom = Math.max(0.3, Math.min(4.0, zoom * (e.deltaY < 0 ? 1.12 : 0.88))); draw(); }});
        canvas.addEventListener('mousedown', (e) => {{ isDragging = true; startX = e.clientX - panX; startY = e.clientY - panY; }});
        window.addEventListener('mouseup', () => isDragging = false);
        window.addEventListener('mousemove', (e) => {{ if (isDragging) {{ panX = e.clientX - startX; panY = e.clientY - startY; draw(); }} }});
        function zoomIn() {{ zoom = Math.min(4.0, zoom * 1.25); draw(); }}
        function zoomOut() {{ zoom = Math.max(0.3, zoom / 1.25); draw(); }}
        function resetView() {{ zoom = 1.0; panX = 0; panY = 40; draw(); }}

        window.addEventListener('resize', () => {{
            resize();
            if (mapLeaflet) mapLeaflet.invalidateSize();
            if (typeof window.rendreGraphiqueEvolution === 'function') window.rendreGraphiqueEvolution();
        }});
        window.onload = () => {{
            renderGabaritTable();
            renderUniqueSummary();
            renderGpsAlertsList();
            resize();
            if (DATA.length > 0) selectFrame(0);
        }};
    </script>
</body>
</html>
"""
    with open(chemin_sortie, "w", encoding="utf-8") as f:
        f.write(html_code)
    print(f"[SUCCES-3D] Dashboard HTML 3D (4 onglets + OSM Noir + Frontière Pays + Évolution) généré : {chemin_sortie}")
    return chemin_sortie