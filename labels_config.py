# -*- coding: utf-8 -*-
"""
CONFIGURATION CENTRALISÉE DES LABELS (SegFormer + GroundingDINO)
================================================================
Basé sur Labels.txt :
  - 0..2  : SegFormer (segmentation sémantique)
  - 3..22 : GroundingDINO (détection zero-shot)
"""

SEGFORMER_CLASSES = {
    0: "vegetation",
    1: "building",
    2: "signboard",
}

DINO_CLASSES = {
    3: "person",
    4: "car",
    5: "truck",
    6: "bus",
    7: "motorcycle",
    8: "bicycle",
    9: "dog",
    10: "cat",
    11: "bird",
    12: "cow",
    13: "goat",
    14: "sheep",
    15: "horse",
    16: "train",
    17: "waste",
    18: "rail_left",
    19: "rail_right",
    20: "railway_sleeper",
    21: "railway_switch",
    22: "corridor_railway",
}

ALL_CLASSES = {**SEGFORMER_CLASSES, **DINO_CLASSES}
LABEL_TO_ID = {name: cid for cid, name in ALL_CLASSES.items()}

# Groupes métier pour l'analyse ferroviaire (inclut aussi les IDs COCO 0, 2, 3, 5, 7 par rétrocompatibilité)
CLASSES_PIETONS = {0, 3}               # person (COCO=0, Labels.txt=3)
CLASSES_VEHICULES = {2, 4, 5, 6, 7, 8, 16}  # car, truck, bus, motorcycle, bicycle, train
CLASSES_ANIMAUX = {9, 10, 11, 12, 13, 14, 15}  # dog, cat, bird, cow, goat, sheep, horse
CLASSES_OBSTACLES = {17}               # waste

# Prompt texte GroundingDINO aligné avec Labels.txt (classes détectables d'intrusion)
DINO_INTRUSION_PROMPT = (
    "person . car . truck . bus . motorcycle . bicycle . "
    "dog . cat . bird . cow . goat . sheep . horse . train . waste ."
)

def categoriser_classe(cls_id: int = None, label: str = None) -> str:
    """Retourne la catégorie métier normalisée ('Personne', 'Voiture', 'Animal', 'Obstacle', 'Autre')."""
    if label:
        lbl = label.strip().lower()
        if lbl in ("person", "personne", "pedestrian"):
            return "Personne"
        if lbl in ("car", "truck", "bus", "motorcycle", "bicycle", "train", "voiture", "vehicule"):
            return "Voiture"
        if lbl in ("dog", "cat", "bird", "cow", "goat", "sheep", "horse", "animal"):
            return "Animal"
        if lbl in ("waste", "dechet", "obstacle"):
            return "Obstacle"

    if cls_id is not None:
        if cls_id in CLASSES_PIETONS:
            return "Personne"
        if cls_id in CLASSES_VEHICULES:
            return "Voiture"
        if cls_id in CLASSES_ANIMAUX:
            return "Animal"
        if cls_id in CLASSES_OBSTACLES:
            return "Obstacle"

    return "Autre"
