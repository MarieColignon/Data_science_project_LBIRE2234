# -*- coding: utf-8 -*-
"""
NOMS ET CATÉGORIES DES OBJETS DÉTECTÉS
======================================
Les numéros de classe des labels YOLO dépendent des modèles utilisés par object_detection.py
(numéros COCO pour YOLO26, 100+ pour les classes YOLOE). La correspondance numéro -> nom
est donc lue dans le classes.txt qu'object_detection.py écrit à côté des labels
(intermediaires/03_detections_objets/ avec main.py), et la catégorie métier (Personne, Voiture,
Animal, Obstacle ou Autre) est déduite du nom, jamais du numéro.
"""

import os

CATEGORIES_PAR_LABEL = {
    "Personne": {"person", "personne", "pedestrian"},
    "Voiture": {"car", "truck", "bus", "motorcycle", "bicycle", "train", "voiture", "vehicule"},
    "Animal": {"dog", "cat", "bird", "cow", "goat", "sheep", "horse", "animal"},
    "Obstacle": {"waste", "dechet", "obstacle"},
}


def charger_noms_classes(dossier_dataset):
    """Lit <dataset>/classes.txt (une ligne "numéro nom" par classe) et renvoie {numéro: nom}.

    Renvoie {} si le fichier est absent : les objets sont alors nommés par leur numéro.
    """
    chemin = os.path.join(dossier_dataset, "classes.txt")
    noms = {}
    if os.path.isfile(chemin):
        with open(chemin, encoding="utf-8") as f:
            for ligne in f:
                parts = ligne.strip().split(maxsplit=1)
                if len(parts) == 2 and parts[0].lstrip("-").isdigit():
                    noms[int(parts[0])] = parts[1].strip()
    return noms


def categoriser_classe(label):
    """Catégorie métier d'un objet d'après son nom : 'Personne', 'Voiture', 'Animal', 'Obstacle' ou 'Autre'."""
    lbl = str(label or "").strip().lower()
    for categorie, labels in CATEGORIES_PAR_LABEL.items():
        if lbl in labels:
            return categorie
    return "Autre"
