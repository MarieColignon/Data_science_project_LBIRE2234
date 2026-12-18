# -*- coding: utf-8 -*-
"""
PARAMÈTRES COMMUNS DU PIPELINE : voie, vitesse, gabarit du train et seuils de suivi.

main.py appelle appliquer_reglages() au début de chaque analyse avec les réglages de
l'interface. Les modules lisent donc ces valeurs AU MOMENT DU CALCUL, sous la forme
`config.NOM` : ne jamais écrire `from config import NOM`, qui figerait une copie de la
valeur au chargement et ignorerait les réglages de l'analyse en cours.

VITESSE_KMH et PK_DEPART_KM : le PK de départ sert toujours d'origine ; la vitesse ne sert qu'en
l'absence de GPS (distance alors estimée). Avec un GPS, la distance est mesurée (utils.position_image).
"""

import numpy as np

# --- Voie et déplacement du train -------------------------------------------
ECARTEMENT_RAILS_M_DEFAUT = 1.435
VITESSE_KMH_DEFAUT = 30.0
PK_DEPART_KM_DEFAUT = 10.0

# --- Extraction de l'axe des rails ------------------------------------------
NB_POINTS_IGNORE = 3

# --- Suivi des objets d'une image à l'autre ---------------------------------
SEUIL_VITESSE_MOUVEMENT_MS = 1.2
SEUIL_IOU_MEME_OBJET = 0.25
SEUIL_DIST_PX_MEME_OBJET = 90.0

# --- Gabarit du train ---------------------------------------------------------
# Demi-profil de référence cinématique de la fiche UIC 505-1 (UIC, 2006), défini pour la
# voie normale (1 435 mm) : (hauteur au-dessus des rails, demi-largeur), en mètres,
# du sol vers le sommet.
DEMI_PROFIL_UIC_505_1 = [
    (0.000, 1.645),  # Sol : simplification, flanc prolongé jusqu'au sol
    (1.170, 1.645),  # Bas des flancs
    (3.250, 1.645),  # Haut des flancs
    (3.700, 1.425),  # Pan 1
    (4.010, 1.120),  # Pan 2
    (4.310, 0.525),  # Sommet
]
ECARTEMENT_REFERENCE_UIC_M = 1.435  # écartement pour lequel le profil UIC est défini


def profil_depuis_demi_profil(demi_profil):
    """Construit le profil complet et symétrique à partir d'un demi-profil [(hauteur, demi-largeur), ...]
    donné du sol vers le sommet.

    Renvoie un tableau de points (x = latéral en m, y = hauteur en m) parcouru du côté droit
    (du sol au sommet) puis du côté gauche (du sommet au sol) ; le segment qui referme le
    profil est donc le sol.
    """
    droite = [[demi_largeur, hauteur] for hauteur, demi_largeur in demi_profil]
    gauche = [[-x, y] for x, y in reversed(droite)]
    return np.array(droite + gauche, dtype=float)


def profil_adapte_a_ecartement(ecartement_m):
    """Profil UIC 505-1 dont la largeur est proportionnelle à l'écartement des rails, la hauteur
    restant celle du profil de référence : L = 3290 · e / 1435 (cahier des charges)."""
    profil = profil_depuis_demi_profil(DEMI_PROFIL_UIC_505_1)
    profil[:, 0] *= ecartement_m / ECARTEMENT_REFERENCE_UIC_M
    return profil


# Profil pour la voie normale : 4,310 m de haut, 3,290 m de large
PROFIL_GABARIT_DEFAUT = profil_depuis_demi_profil(DEMI_PROFIL_UIC_505_1)

NOM_GABARIT_1 = "Gabarit normal / Danger (+0.0 m)"

# Zones de risque autour du gabarit : (nom, marge en m, couleur BGR)
MARGES_ZONES_RISQUE = [
    ("Warning zone (+1.0 m)", 1.0, (0, 165, 255)),
    ("Vigilance zone (+2.5 m)", 2.5, (0, 220, 255)),
]


def elargir_profil(profil_2d, marge):
    """Élargit le profil de `marge` mètres vers l'extérieur, sauf le long du sol."""
    n = len(profil_2d)
    centre = profil_2d.mean(axis=0)
    normales, decalages = [], []
    for i in range(n):
        p, q = profil_2d[i], profil_2d[(i + 1) % n]
        d = q - p
        normale = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if np.dot(normale, (p + q) / 2 - centre) < 0:
            normale = -normale
        normales.append(normale)
        au_sol = abs(p[1]) < 1e-9 and abs(q[1]) < 1e-9
        decalages.append(0.0 if au_sol else marge)

    nouveau = []
    for i in range(n):
        A = np.array([normales[i - 1], normales[i]])
        b = np.array([normales[i - 1] @ profil_2d[i] + decalages[i - 1],
                      normales[i] @ profil_2d[i] + decalages[i]])
        if abs(np.linalg.det(A)) < 1e-9:
            nouveau.append(profil_2d[i] + normales[i] * decalages[i])
        else:
            nouveau.append(np.linalg.solve(A, b))
    return np.array(nouveau)


def construire_zones_risque(profil_2d):
    """Renvoie [(nom, profil élargi, couleur), ...] pour chaque zone de MARGES_ZONES_RISQUE."""
    return [(nom, elargir_profil(profil_2d, marge), couleur)
            for nom, marge, couleur in MARGES_ZONES_RISQUE]


# --- Valeurs de l'analyse en cours (modifiées par appliquer_reglages) --------
ECARTEMENT_RAILS_M = ECARTEMENT_RAILS_M_DEFAUT
VITESSE_KMH = VITESSE_KMH_DEFAUT
VITESSE_MS = VITESSE_KMH / 3.6
PK_DEPART_KM = PK_DEPART_KM_DEFAUT
PROFIL_GABARIT = PROFIL_GABARIT_DEFAUT.copy()
ZONES_GABARIT_INVISIBLES = construire_zones_risque(PROFIL_GABARIT)


def appliquer_reglages(ecartement_m=None, vitesse_kmh=None, pk_depart_km=None, profil_gabarit=None):
    """Repart des valeurs par défaut puis applique les réglages fournis (None = valeur par défaut).

    Gabarit : si `profil_gabarit` est fourni (dimensions ou CSV personnalisés), il est utilisé
    tel quel ; sinon, c'est le profil UIC 505-1 dont la largeur est adaptée à l'écartement.

    Repartir des défauts à chaque appel évite qu'une analyse hérite des réglages de la
    précédente quand app.py en enchaîne plusieurs dans le même processus.
    """
    global ECARTEMENT_RAILS_M, VITESSE_KMH, VITESSE_MS, PK_DEPART_KM, PROFIL_GABARIT, ZONES_GABARIT_INVISIBLES
    ECARTEMENT_RAILS_M = float(ecartement_m) if ecartement_m is not None else ECARTEMENT_RAILS_M_DEFAUT
    VITESSE_KMH = float(vitesse_kmh) if vitesse_kmh is not None else VITESSE_KMH_DEFAUT
    VITESSE_MS = VITESSE_KMH / 3.6
    PK_DEPART_KM = float(pk_depart_km) if pk_depart_km is not None else PK_DEPART_KM_DEFAUT
    PROFIL_GABARIT = (np.array(profil_gabarit, dtype=float) if profil_gabarit is not None
                      else profil_adapte_a_ecartement(ECARTEMENT_RAILS_M))
    ZONES_GABARIT_INVISIBLES = construire_zones_risque(PROFIL_GABARIT)
