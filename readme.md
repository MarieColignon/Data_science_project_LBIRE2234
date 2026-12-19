## 1. Installation

```sh
conda create -n lbire python=3.12 -c conda-forge --override-channels -y
conda activate lbire
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134   # GPU NVIDIA (sinon : pip install torch torchvision)
pip install -r requirements.txt
```

`git` doit être installé (le paquet `clip`, requis par YOLOE, s'installe depuis GitHub).
Alternative : `python requirements.py` installe les paquets manquants un par un.

Placer ensuite les poids des modèles (voir section 7). Le fichier `standard_ferroviaire_Afrique.csv`
doit rester à la racine du projet (écartement des rails par pays).

## 2. Lancer une analyse

### Avec l'interface (recommandé)
```sh
python app.py
```
Le navigateur s'ouvre sur http://127.0.0.1:5000/LBIRE2234. Déposer la vidéo (et, si possible,
son CSV GPS), choisir les réglages, cliquer sur **Ajouter la vidéo et ses paramètres à la liste**,
puis sur **Lancer l'analyse**.
Le rapport s'ouvre automatiquement à la fin.

**Après toute modification du code, arrêter puis relancer `app.py`** : il charge `main.py` une
seule fois au démarrage.

### En ligne de commande
```sh
python main.py --video chemin/video.avi --gps chemin/gps.csv --pays NGA
```
`main.py` lit d'abord les réglages de `donnees.json` (écrit par l'interface), puis applique les options :

| Option | Rôle |
|---|---|
| `--video`, `--gps` | Vidéo source, CSV GPS (facultatif) |
| `--pays` / `--ecartement` | Code ISO3 du pays (écartement déduit) / écartement imposé en mm |
| `--max-images N` | Test rapide sur les N premières images |
| `--dossier-output`, `--nom-dossier-output` | Dossier parent et nom du dossier de résultats |
| `--modele-rails`, `--deeplab-rails`, `--rails` | Poids YOLO et DeepLabV3+ des rails, ou CSV de rails déjà calculé |
| `--no-profondeur`, `--no-gabarit-2d`, `--no-video` | Désactiver une étape |


## 3. Entrées

| Entrée | Obligatoire | Détail |
|---|---|---|
| Vidéo (`.avi`, `.mp4`...) | oui | Convertie à la résolution choisie (`videos_stockees/<nom>_proc.mp4`) |
| CSV GPS | non, mais conseillé | Voir ci-dessous. Sans lui : pas de géolocalisation (section 6) |
| Pays ou écartement | oui | Écartement lu dans `standard_ferroviaire_Afrique.csv` (1435 mm par défaut) |
| Gabarit | oui | UIC 505-1, dimensions personnalisées (multiplicateurs) ou profil CSV |
| Échantillonnage 1/N | oui | Garde 1 image sur N (voir section 6) |
| Classes YOLO26 et mots-clés YOLOE | non | Objets recherchés (sinon liste par défaut) |

### Formats GPS reconnus
Les colonnes sont reconnues par leur nom (séparateur `,` ou `;`). Un fichier sans latitude/longitude
ou sans temps vidéo est refusé dès l'envoi.

| Format | Colonnes | Exemple |
|---|---|---|
| A | `seconde_video`, `date`, `heure`, `latitude`, `longitude` (degrés-minutes-secondes ou décimal) | `donnees_gps_video.csv` (vidéo de 3 min, Ibadan, 1 point/s) |
| B | `video_time_s`, `utc_time`, `latitude`, `longitude`, `speed_kmh` (décimal) | `video_gps.csv` (vidéo accélérée x10, Belgique, 1 point / 0,2 s) |

Le temps vidéo sert à associer chaque image à sa position ; la date/heure (ou `utc_time`) sert à
calculer les vitesses réelles.

## 4. Étapes de la pipeline (mode 3D, par défaut)

| Étape | Script(s) | Modèle(s) | Sorties principales |
|---|---|---|---|
| 1. Extraction des images | `frame_extraction.py` | – | `images/`, `frames_info.csv` (instant réel de chaque image) |
| 1b. Rails | `rails_fusion.py` ← `rails_yolo.py` + `rails_deeplab.py` | `best.pt`, `rails_ego_tsv.pt` (facultatif) | `trajectoire_rails_auto.csv`, `comparaison_yolo_vs_deeplab.png` |
| 2. Objets | `object_detection.py` | `yolo26m.pt` + `yoloe-26m-seg.pt` | `labels/`, `classes.txt` |
| 3. Scène | `scene_segmentation.py` | SegFormer-B5 | masques végétation / infrastructure / constructions |
| 4a. Profondeur | `depth_estimator.py` | Depth Anything V2 | cartes `profondeur_*.npy/.jpg` |
| 4b. Analyse | `analysis_3d.py` ← `geometry_3d.py`, `ground_corridor.py`, `object_tracking.py` | `yolo26s-seg.pt`, `dechets.pt` | images annotées, `frames_resultats_3d.csv`, `gabarit_2d.csv` |
| 4c. SIG (si GPS) | `osm_alignment.py` + `shapefile_export.py` | – (OpenStreetMap) | `trajet_recale_osm.shp`, `shapefiles/`, zip |
| 4d. Rapport | `report_3d.py` | – | `trace_interactif_3d.html` (4 onglets dont une carte) |
| 4e. Évolution | `evolution_graph.py` | – | `evolution_objets_3d.html`, `bilan_rapprochement_objets.csv` |
| – | `straight_track_plot.py` | – | `trace_rectiligne.png` |
| 5. Vidéo | `main.py` | – | `video_analyse_3d.mp4` |

`app.py` (interface Flask) écrit les réglages dans `donnees.json` et lance `main.py`, qui enchaîne
les étapes. Modules communs : `config.py` (paramètres), `utils.py` (images, GPS, positions),
`object_classes.py` (noms et catégories des objets).

**Mode 2D** (case « Mode profondeur 3D » décochée) : `analysis_2d.py` + `report_2d.py` remplacent les étapes 4a à 4e
(pas de profondeur), avec le rapport `rapport_unifie.html` et, si un GPS est fourni, les mêmes shapefiles.


## 5. Sorties

Chaque analyse crée `resultats_main/<nom>_<date_heure>/` (ou le dossier choisi dans l'interface) :

```
<analyse>/
├── listing.txt                 temps de calcul et fichiers produits, étape par étape
├── donnees_utilisees.json      réglages utilisés
├── intermediaires/
│   ├── 01_extraction_video/    images/, frames_info.csv, extraction.json
│   ├── 02_rails/               CSV des rails YOLO / DeepLab / fusion, comparaison, rendus_rails/
│   ├── 03_detections_objets/   labels/, labels_conf/, classes.txt, detection_params.json
│   ├── 04_segmentation_scene/  masks_vegetation/, masks_infrastructure/, masks_constructions/, zones/
│   ├── 05_profondeur/          profondeur_*.npy et .jpg
│   └── 06_gabarit_2d_et_3d/    frames_annotees_3d/, visuels_gabarit_2d/, frames_resultats_3d.csv,
│                               gabarit_2d.csv, trajectoires_objets_3d.csv
└── output/
    ├── trace_interactif_3d.html        rapport principal
    ├── evolution_objets_3d.html, bilan_rapprochement_objets.csv
    ├── trace_rectiligne.png
    ├── video_analyse_3d.mp4
    ├── trajet_recale_osm.shp           (si GPS et OSM joignable)
    └── shapefiles/ + shapefiles_train_et_intrusions_3d.zip   (si GPS)
```
Chaque fichier n'est écrit qu'une fois. En mode 2D, les images annotées sont dans `sorties_analyse/`
et le rapport est `output/rapport_unifie.html`.

## 6. Position des intrusions et échantillonnage

**Avec un CSV GPS**
- chaque image est datée par son instant réel dans la vidéo (`frames_info.csv`) ;
- la distance parcourue et le PK sont **mesurés** le long de la trace GPS (positions figées et
  sauts aberrants écartés, arrêts pris en compte) ; la vitesse du train est donnée à chaque image ;
- chaque image est **recalée sur la voie OpenStreetMap** la plus proche de sa position GPS
  (API Overpass, cache dans `tuiles_cache/osm/`). Si Overpass est indisponible, la position GPS est gardée.

**Sans CSV GPS** : les intrusions sont datées précisément, mais leur position n'est qu'estimée :
distance calculée à vitesse constante (30 km/h) depuis un PK de départ arbitraire (10+000, réglables
dans `main.py`), et aucune coordonnée (ni carte, ni shapefiles).

## 7. Modèles et entraînement

Modèles entraînés par l'équipe (scripts d'entraînement dans `training/`, voir `training/README.md`) :
- `runs/semantic/train/weights/best.pt` : YOLO26n-sem, segmentation des rails (le dépôt)
- `models/rails_ego_tsv.pt` : DeepLabV3+ ResNet50, couloir entre les rails 
- `models/dechets.pt` : YOLO26n-seg à une classe « dechet », adapté sur TACO

Modèles pré-entraînés utilisés tels quels (aucun entraînement) :
- `yolo26m.pt`, `yoloe-26m-seg.pt` (+ `mobileclip2_b.ts`) : Ultralytics, téléchargés automatiquement au premier lancement
- `models/yolo26s-seg.pt` : Ultralytics (COCO), silhouettes des objets
- Depth-Anything-V2-Small et SegFormer-B5 (ADE20K) : Hugging Face, téléchargés automatiquement

Le dossier `models/` n'est pas versionné : y placer les poids avant de lancer la pipeline. Les poids se trouvent dans le release suivant :
https://github.com/MarieColignon/Data_science_project_LBIRE2234/releases/tag/v1.0

Sans `rails_ego_tsv.pt`, seule la détection YOLO des rails est utilisée ; sans `yolo26s-seg.pt` et
`dechets.pt`, le gabarit 2D au sol utilise les masques SegFormer.
