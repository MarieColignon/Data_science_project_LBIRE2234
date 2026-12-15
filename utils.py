# -*- coding: utf-8 -*-
"""
FONCTIONS UTILITAIRES PARTAGÉES : lecture d'image, coordonnées GPS, recherche du fichier GPS.
"""

import math
import os
import re
from pathlib import Path

import cv2
import numpy as np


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
