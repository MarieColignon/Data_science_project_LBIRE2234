# -*- coding: utf-8 -*-
"""
FONCTIONS UTILITAIRES PARTAGÉES
==============================
- Images      : lire_image (chemins avec accents sous Windows).
- GPS         : dms_vers_decimal, chemin_gps_valide, lire_gps_csv (formats A et B, avec temps vidéo
                et temps réel), resume_gps.
- Distance    : distances_gps (distance cumulée le long de la trace, nettoyée), interpoler_trace_gps.
- Position des images (modes 2D et 3D) : lire_temps_images, temps_image, charger_trace_distance,
                position_image (distance, vitesse, position GPS : mesurées avec GPS, estimées sans),
                vitesse_objet_ms (vitesse propre d'un objet suivi).
"""

import math
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def lire_image(chemin, flags=cv2.IMREAD_COLOR):
    """Lit une image, y compris quand le chemin contient des accents (cv2.imread échoue alors
    sous Windows). Renvoie None si le fichier est absent, vide ou illisible."""
    chemin = str(chemin)
    if not os.path.exists(chemin):
        return None
    try:
        buf = np.fromfile(chemin, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return cv2.imread(chemin, flags)


_RE_DMS = re.compile(
    r"([NSEW])?\s*(\d+(?:\.\d+)?)[°\s]+(\d+(?:\.\d+)?)['\s]+(\d+(?:\.\d+)?)[\"']?\s*([NSEW])?",
    re.IGNORECASE,
)


def dms_vers_decimal(val):
    """Convertit une coordonnée GPS en degrés décimaux (WGS84). Renvoie None si illisible.

    Formats acceptés : nombre (50.8467), texte décimal ("4,3517"), et degrés-minutes-secondes
    avec l'hémisphère avant ou après ("N 07 25'9.21 \"", "E 3.0 53'34.2", "07°25'9.21\"N").
    """
    if val is None:
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        return None if math.isnan(val) else float(val)
    s = str(val).strip().replace(",", ".")
    if not s or s.lower() == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        pass
    m = _RE_DMS.search(s)
    if not m:
        return None
    h1, deg, minutes, sec, h2 = m.groups()
    hemi = (h1 or h2 or "").upper()
    dec = float(deg) + float(minutes) / 60.0 + float(sec) / 3600.0
    return -dec if hemi in ("S", "W") else dec


def chemin_gps_valide(chemin):
    """Renvoie le chemin absolu du CSV GPS fourni s'il existe, sinon None.

    Volontairement, aucun fichier GPS n'est cherché automatiquement : un GPS n'est utilisé que
    s'il a été fourni avec la vidéo. Sinon, une vidéo envoyée sans GPS pourrait recevoir sans
    avertissement les coordonnées d'une autre vidéo restées dans le dossier du projet.
    """
    if chemin and Path(chemin).is_file():
        return str(Path(chemin).resolve())
    return None


# Noms de colonnes reconnus (en minuscules), par ordre de priorité
_COLONNES_TEMPS = ["video_time_s", "seconde_video", "temps_s", "temps_video_s", "seconde", "secondes",
                   "time_s", "timestamp_s", "t_s"]
_COLONNES_LAT = ["latitude", "lat", "lat_dd", "lat_dec"]
_COLONNES_LON = ["longitude", "lon", "lng", "long", "lon_dd", "lon_dec"]
_COLONNES_VITESSE = ["speed_kmh", "vitesse_kmh", "vitesse", "speed"]
_COLONNES_UTC = ["utc_time", "datetime", "horodatage", "timestamp_utc"]


def _trouver_colonne(colonnes, candidats):
    bas = {str(c).strip().lower(): c for c in colonnes}
    return next((bas[c] for c in candidats if c in bas), None)


def lire_gps_csv(chemin):
    """Lit un CSV GPS et renvoie un DataFrame standard, trié par temps :

        temps_s      instant dans la vidéo (s)
        temps_reel_s instant réel (s depuis le 1er point), d'après la date/heure du GPS ;
                     égal à temps_s si l'heure est inconnue. Diffère de temps_s pour une vidéo accélérée.
        lat, lon     degrés décimaux (WGS84)
        vitesse_kmh  si présente dans le fichier, sinon NaN
        date, heure  texte ("jj/mm/aaaa", "hh:mm:ss"), vide si inconnu

    Formats reconnus :
      - A : seconde_video, date, heure, latitude, longitude (degrés-minutes-secondes ou décimal)
      - B : frame, video_time_s, utc_time, latitude, longitude, speed_kmh (décimal)
    Séparateur "," ou ";". Lève ValueError avec un message clair si le fichier n'est pas un GPS.
    """
    with open(chemin, encoding="utf-8-sig", errors="replace") as f:
        entete = f.readline()
    sep = ";" if entete.count(";") > entete.count(",") else ","
    df = pd.read_csv(chemin, sep=sep, encoding="utf-8-sig")
    nom = Path(chemin).name

    col_lat = _trouver_colonne(df.columns, _COLONNES_LAT)
    col_lon = _trouver_colonne(df.columns, _COLONNES_LON)
    col_t = _trouver_colonne(df.columns, _COLONNES_TEMPS)
    if col_lat is None or col_lon is None:
        raise ValueError(f"{nom} n'est pas un fichier GPS : colonnes latitude/longitude introuvables "
                         f"(colonnes présentes : {', '.join(map(str, df.columns))}).")
    if col_t is None:
        raise ValueError(f"{nom} : colonne de temps vidéo introuvable "
                         f"(attendu par exemple : {', '.join(_COLONNES_TEMPS[:3])}).")

    sortie = pd.DataFrame({
        "temps_s": pd.to_numeric(df[col_t].astype(str).str.replace(",", "."), errors="coerce").astype(float),
        "lat": df[col_lat].apply(dms_vers_decimal),
        "lon": df[col_lon].apply(dms_vers_decimal),
    })
    col_v = _trouver_colonne(df.columns, _COLONNES_VITESSE)
    sortie["vitesse_kmh"] = (pd.to_numeric(df[col_v].astype(str).str.replace(",", "."), errors="coerce")
                             if col_v is not None else np.nan)

    col_date = _trouver_colonne(df.columns, ["date"])
    col_heure = _trouver_colonne(df.columns, ["heure", "time", "hour"])
    col_utc = _trouver_colonne(df.columns, _COLONNES_UTC)
    horloge = None
    if col_date is not None and col_heure is not None:
        sortie["date"] = df[col_date].astype(str)
        sortie["heure"] = df[col_heure].astype(str)
        horloge = pd.to_datetime(sortie["date"] + " " + sortie["heure"], errors="coerce", dayfirst=True)
    elif col_utc is not None:
        horloge = pd.to_datetime(df[col_utc], errors="coerce", utc=True)
        sortie["date"] = horloge.dt.strftime("%d/%m/%Y").fillna("")
        sortie["heure"] = horloge.dt.strftime("%H:%M:%S").fillna("")
    else:
        sortie["date"] = ""
        sortie["heure"] = ""
    sortie["_horloge"] = horloge if horloge is not None else pd.NaT

    sortie = sortie.dropna(subset=["temps_s", "lat", "lon"])
    sortie = sortie[(sortie["lat"].abs() <= 90) & (sortie["lon"].abs() <= 180)]
    sortie = sortie.sort_values("temps_s").drop_duplicates("temps_s").reset_index(drop=True)
    if len(sortie) < 2:
        raise ValueError(f"{nom} : moins de 2 points GPS lisibles (temps + latitude + longitude).")

    # Temps réel : horloge du GPS si elle est lisible et croissante, sinon le temps vidéo
    h = sortie.pop("_horloge")
    if h.notna().all() and (h.diff().dropna().dt.total_seconds() >= 0).all():
        sortie["temps_reel_s"] = (h - h.iloc[0]).dt.total_seconds()
    else:
        sortie["temps_reel_s"] = sortie["temps_s"] - sortie["temps_s"].iloc[0]
    return sortie


def _haversine_m(lat1, lon1, lat2, lon2):
    """Distance (m) entre deux points ou tableaux de points en degrés décimaux."""
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def distances_gps(df_gps, vitesse_max_kmh=250.0, seuil_arret_kmh=2.0):
    """Distance réellement parcourue le long d'une trace GPS lue par lire_gps_csv.

    Renvoie une copie nettoyée avec deux colonnes en plus :
        dist_m            distance cumulée depuis le premier point (m)
        vitesse_calc_kmh  vitesse (km/h) : colonne du fichier si présente, sinon calculée
    Nettoyage, dans l'ordre :
      1. positions figées sans signal (même position, vitesse vide) : retirées ;
      2. sauts impossibles (> vitesse_max_kmh en temps réel) : point retiré ;
      3. légère médiane glissante (3 points) contre le bruit ;
      4. à l'arrêt (vitesse < seuil_arret_kmh), le bruit GPS ne compte pas comme distance.
    Les vitesses utilisent le temps réel (temps_reel_s) : correct aussi pour une vidéo accélérée.
    """
    df = df_gps.reset_index(drop=True).copy()
    a_vitesse = bool(df["vitesse_kmh"].notna().any())
    nb_initial = len(df)

    if a_vitesse:
        fige = df["lat"].diff().eq(0) & df["lon"].diff().eq(0) & df["vitesse_kmh"].isna()
        df = df[~fige].reset_index(drop=True)

    lat, lon, tr = df["lat"].to_numpy(), df["lon"].to_numpy(), df["temps_reel_s"].to_numpy()
    garder, rejets_suite = [0], 0
    for i in range(1, len(df)):
        j = garder[-1]
        dt = tr[i] - tr[j]
        v = _haversine_m(lat[j], lon[j], lat[i], lon[i]) / dt * 3.6 if dt > 0 else np.inf
        # Après 10 rejets d'affilée, c'est le point de référence qui était faux : on repart
        if v > vitesse_max_kmh and rejets_suite < 10:
            rejets_suite += 1
            continue
        garder.append(i)
        rejets_suite = 0
    df = df.iloc[garder].reset_index(drop=True)

    lat_l = df["lat"].rolling(3, center=True, min_periods=1).median().to_numpy()
    lon_l = df["lon"].rolling(3, center=True, min_periods=1).median().to_numpy()
    seg = _haversine_m(lat_l[:-1], lon_l[:-1], lat_l[1:], lon_l[1:])
    dtr = np.diff(df["temps_reel_s"].to_numpy())
    v_seg = np.where(dtr > 0, seg / np.where(dtr > 0, dtr, 1.0) * 3.6, 0.0)

    if a_vitesse:
        v_pts = df["vitesse_kmh"].interpolate(limit_direction="both").to_numpy()
        arret = (v_pts[:-1] < seuil_arret_kmh) & (v_pts[1:] < seuil_arret_kmh)
    else:
        arret = v_seg < seuil_arret_kmh
        # vitesse d'un point = moyenne des deux segments qui l'entourent
        v_pts = np.convolve(np.r_[v_seg[0], v_seg, v_seg[-1]], [0.5, 0.5], mode="valid")
    seg = np.where(arret, 0.0, seg)

    df["dist_m"] = np.r_[0.0, np.cumsum(seg)]
    df["vitesse_calc_kmh"] = v_pts
    df.attrs["points_ecartes"] = nb_initial - len(df)
    return df


def interpoler_trace_gps(df_dist, temps):
    """Distance, vitesse et position GPS aux instants vidéo `temps` (s), d'après distances_gps.

    Hors de la période couverte par le GPS, la distance est prolongée avec la vitesse
    au bord de la trace ; `hors_plage` signale ces instants.
    """
    t = np.atleast_1d(np.asarray(temps, dtype=float))
    T = df_dist["temps_s"].to_numpy()
    D = df_dist["dist_m"].to_numpy()
    V = df_dist["vitesse_calc_kmh"].to_numpy()
    # Vitesse vidéo aux bords (m par seconde de vidéo) : tient compte d'une vidéo accélérée
    dT = np.diff(T)
    v_deb = (D[1] - D[0]) / dT[0] if dT[0] > 0 else 0.0
    v_fin = (D[-1] - D[-2]) / dT[-1] if dT[-1] > 0 else 0.0
    dist = np.interp(t, T, D)
    dist = np.where(t < T[0], D[0] - v_deb * (T[0] - t), dist)
    dist = np.where(t > T[-1], D[-1] + v_fin * (t - T[-1]), dist)
    TR = df_dist["temps_reel_s"].to_numpy()
    facteur = (TR[-1] - TR[0]) / (T[-1] - T[0]) if T[-1] > T[0] else 1.0   # > 1 pour une vidéo accélérée
    temps_reel = np.interp(t, T, TR)
    temps_reel = np.where(t < T[0], TR[0] - facteur * (T[0] - t), temps_reel)
    temps_reel = np.where(t > T[-1], TR[-1] + facteur * (t - T[-1]), temps_reel)
    return {
        "dist_m": dist,
        "vitesse_kmh": np.interp(t, T, V),
        "lat": np.interp(t, T, df_dist["lat"].to_numpy()),
        "lon": np.interp(t, T, df_dist["lon"].to_numpy()),
        "temps_reel_s": temps_reel,
        "hors_plage": (t < T[0]) | (t > T[-1]),
    }


# -----------------------------------------------------------------------------
# Position des images (communs aux modes 2D et 3D)
# -----------------------------------------------------------------------------
SOURCE_GPS = "GPS"
SOURCE_ESTIMEE = "estimée (vitesse constante)"


def lire_temps_images(dossier_dataset):
    """{nom de l'image: instant réel dans la vidéo (s)}, lu dans frames_info.csv ({} si absent)."""
    chemin = os.path.join(dossier_dataset, "frames_info.csv")
    if not os.path.isfile(chemin):
        return {}
    try:
        df = pd.read_csv(chemin, sep=";")
        return {str(f): float(t) for f, t in zip(df["frame"], df["temps_s"])}
    except Exception:
        return {}


def temps_image(temps_images, nom_frame):
    """Instant réel de l'image (s), entier s'il tombe sur une seconde ronde ; None s'il est inconnu."""
    t = temps_images.get(nom_frame)
    if t is None or not np.isfinite(t):
        return None
    return int(t) if float(t).is_integer() else round(float(t), 2)


def charger_trace_distance(chemin_gps, prefixe="[DISTANCE]"):
    """Trace GPS prête pour position_image() (voir distances_gps), ou None sans GPS utilisable."""
    if not chemin_gps:
        print(f"{prefixe} Pas de GPS : distance ESTIMÉE à vitesse constante.")
        return None
    try:
        trace = distances_gps(lire_gps_csv(chemin_gps))
    except Exception as exc:
        print(f"{prefixe} GPS inutilisable pour la distance ({exc}) : distance ESTIMÉE à vitesse constante.")
        return None
    trace.attrs["dist_origine"] = float(interpoler_trace_gps(trace, 0.0)["dist_m"][0])
    print(f"{prefixe} Distance mesurée sur la trace GPS : {len(trace)} points "
          f"({trace.attrs['points_ecartes']} écartés), {trace['dist_m'].iloc[-1]:.0f} m au total.")
    return trace


def position_image(trace, sec, vitesse_ms_defaut):
    """Distance depuis le début de la vidéo, vitesse, position GPS et temps réel d'une image.

    Avec une trace GPS (charger_trace_distance) : valeurs mesurées. Sans : vitesse constante.
    """
    if trace is None:
        return {"dist_m": sec * vitesse_ms_defaut, "vitesse_kmh": vitesse_ms_defaut * 3.6,
                "lat_gps": None, "lon_gps": None, "temps_reel_s": float(sec),
                "hors_plage": False, "source": SOURCE_ESTIMEE}
    pos = interpoler_trace_gps(trace, sec)
    return {"dist_m": float(pos["dist_m"][0]) - trace.attrs["dist_origine"],
            "vitesse_kmh": float(pos["vitesse_kmh"][0]),
            "lat_gps": float(pos["lat"][0]), "lon_gps": float(pos["lon"][0]),
            "temps_reel_s": float(pos["temps_reel_s"][0]),
            "hors_plage": bool(pos["hors_plage"][0]), "source": SOURCE_GPS}


def vitesse_objet_ms(pos_prec, pos_cour, avance_train_m, duree_s):
    """Vitesse propre (m/s) d'un objet suivi entre deux images.

    pos_* = (X latéral, Z profondeur) en m dans le repère du train. Un objet immobile voit son Z
    diminuer exactement de l'avance du train : on rajoute donc cette avance avant de diviser
    par la durée réelle entre les deux images.
    """
    dx = pos_cour[0] - pos_prec[0]
    dz = (pos_cour[1] - pos_prec[1]) + avance_train_m
    return float(np.hypot(dx, dz)) / max(duree_s, 1e-6)


def resume_gps(df_gps):
    """Résumé d'une ligne d'un GPS lu par lire_gps_csv (pour les messages console / interface)."""
    duree = df_gps["temps_s"].iloc[-1] - df_gps["temps_s"].iloc[0]
    pas = float(df_gps["temps_s"].diff().median())
    txt = (f"{len(df_gps)} points sur {duree:.1f} s (1 point / {pas:g} s), "
           f"départ {df_gps['lat'].iloc[0]:.6f}, {df_gps['lon'].iloc[0]:.6f}")
    if df_gps["vitesse_kmh"].notna().any():
        txt += f", vitesse {df_gps['vitesse_kmh'].min():.0f}-{df_gps['vitesse_kmh'].max():.0f} km/h"
    return txt
