"""
ENTRAÎNEMENT DU MODÈLE YOLO DE SEGMENTATION DES RAILS
-> produit runs/semantic/train/weights/best.pt, utilisé par rails_yolo.py et rails_fusion.py.

Partie entraînement du script d'origine (YOLO26/script, commit 4a67779 de la branche main).
Les réglages réellement utilisés sont enregistrés dans args.yaml (même dossier) et
les métriques obtenues à chaque époque dans results.csv.

Prérequis : pip install ultralytics
Données : data.yaml (jeu d'images de rails annoté au format YOLO "semantic").
Ce fichier et les images ne sont pas versionnés : renseigner DATA_YAML ci-dessous.
"""

from ultralytics import YOLO

DATA_YAML = "data.yaml"  # chemin vers la description du jeu de données
EPOCHS = 30
IMGSZ = 640

if __name__ == "__main__":
    # Architecture construite depuis le YAML, puis poids pré-entraînés transférés
    model = YOLO("yolo26n-sem.yaml").load("yolo26n-sem.pt")

    # Entraînement (résultats et poids dans runs/semantic/train*/)
    model.train(data=DATA_YAML, epochs=EPOCHS, imgsz=IMGSZ)

    # Évaluation sur le jeu de validation
    metrics = model.val()
    print(metrics)
