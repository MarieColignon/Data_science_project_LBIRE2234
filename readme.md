
STRUCTURE DU CODE:
app.py -> à RUN 
(!standard_ferroviaire_Afrique.csv dans le même dossier)
templates/index.html -> Structure de l'interface
static/style.css -> Apparence de l'interface
static/script.js -> Interactions avec l'interface
(noms des dossier imposé par flask)
UF_monoblock -> pas nécéssaire, c'est tout le code en une seule partie non segmentée

NECESSAIRE POUR RUN LE FICHIER:
Il faut avoir le CSV standard_ferroviaire_Afrique.csv dans le même dossier que app.py

STRUCTURE DE SORTIE:
les vidéo (.mp4) et csv (gabarit) sont stockés dans "videos_stockees",
un dossier créer par le programme sur le disque dur de l'ordinateur.

les informations de la vidéo récuperées dans l'interface sont stockées dans "videos_enregistrees",
une liste enregistrée sur la RAM (si le programme plante, les informations sont perdues),   
le chemin d'accès à la vidéo dans videos_stockees est également enregistré ici.
videos_enregistrees est une liste de dictionnaire des informations de chaque vidéos, 
structurées comme suit:

{
    "nom": "ma_video.mp4",                              # str : nom choisi + extension d'origine
    "pays": "Algeria",                                  # str : nom anglais du pays sélectionné
    "standard_ferroviaire": "Voie normale (1435 mm)",   # str : ex. "Voie normale (1435 mm)" ou "1435 mm (Custom)"
    "resolution_analyse": "1920x1080 (1080p Full HD)",  # str : résolution cible choisie dans le menu
    "chemin": "videos_stockees\\ma_video.mp4",          # str : chemin relatif de sauvegarde sur le disque
    "detection": "Default",                             # str : "Default" ou "Custom"
    "mots_cles": [],                                    # list[str] : liste des mots-clés si "Custom", sinon []
    "gabarit": {                                        # dict : varie selon le mode sélectionné :
        "mode": "Default"                               #   - si "Default" : {"mode": "Default"}
                                                        #   - si "Custom dimensions" : {"mode": "Custom dimensions", "multiplicateur_largeur": 1.0, "multiplicateur_hauteur": 1.0}
                                                        #   - si "Custom profile" : {"mode": "Custom profile", "chemin_csv": "videos_stockees\\ma_video_gabarit.csv"}
    },
    "frame_sampling": "1/1",                            # str : fraction sous forme "1/N" (ex. "1/5")
    "compression": 0.6,                                 # float : pourcentage divisé par 100 (ex. 60% -> 0.6)
    "degre_confiance": 0.95                             # float : pourcentage divisé par 100 (ex. 95% -> 0.95)
}

MODÈLES ET ENTRAÎNEMENT:
Modèles entraînés par l'équipe (scripts d'entraînement dans "training/", voir training/README.md):
- runs/semantic/train/weights/best.pt -> YOLO26n-sem, segmentation des rails (versionné dans le dépôt)
- models/rails_ego_tsv.pt             -> DeepLabV3+ ResNet50, couloir entre les rails (107 Mo, hors GitHub : limite de 100 Mo)
- models/dechets.pt                   -> YOLO26n-seg à une classe "dechet", adapté sur TACO
Modèles pré-entraînés utilisés tels quels (aucun entraînement):
- yolo26m.pt, yoloe-26m-seg.pt (+ mobileclip2_b.ts) -> Ultralytics, téléchargés automatiquement au premier lancement
- models/yolo26s-seg.pt                             -> Ultralytics (COCO), silhouettes des objets
- Depth-Anything-V2-Small et SegFormer-b5 (ADE20K)  -> Hugging Face, téléchargés automatiquement
Le dossier "models/" n'est pas versionné : y placer les poids avant de lancer la pipeline.
