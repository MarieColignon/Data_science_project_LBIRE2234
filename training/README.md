# Entraînement des modèles

Ce dossier contient les scripts qui ont produit les poids des modèles entraînés
par l'équipe et utilisés dans la pipeline. Ils ne sont pas appelés par `main.py`
ni par `app.py`. Ils servent uniquement à réentraîner ou à vérifier les modèles.

Les jeux de données et les poids ne sont pas versionnés. Voir la section
« Modèles » du `readme.md` principal pour savoir où placer les poids.

| Poids utilisés par la pipeline | Modèle | Dossier |
|---|---|---|
| `runs/semantic/train/weights/best.pt` | YOLO26n-sem, segmentation des rails | `yolo_rails/` |
| `models/rails_ego_tsv.pt` | DeepLabV3+ / ResNet50, couloir entre les rails | `deeplab_rails/` |
| `models/dechets.pt` | YOLO26n-seg à une classe « dechet », adapté sur TACO | `dechets/` |

Origine : ces fichiers sont repris de la branche `main` (`YOLO26/` et
`detection_rails_et_gabarit_2d/src/`) sans modification, sauf
`yolo_rails/train_yolo_rails.py`, qui est la partie entraînement du script
`YOLO26/script` (commit `4a67779`).

Correspondance vérifiée avec les métadonnées enregistrées dans chaque fichier de poids :

| Poids | Métadonnées du checkpoint |
|---|---|
| `best.pt` | tâche `semantic`, `yolo26n-sem.yaml`, 30 époques, 640 px, batch 16, CPU (= `args.yaml`), 18/10/2026 |
| `rails_ego_tsv.pt` | format `railtsv-deeplab-v1`, DeepLabV3+ / ResNet50, tâche `corridor`, 480×640, seed 42, meilleur Dice de validation 0,977 (époque 6) |
| `dechets.pt` | tâche `segment`, départ `yolo26n-seg.pt`, jeu TACO préparé, 12 époques, 640 px, batch 2, MPS, 08/11/2026 |

---

## 1. YOLO rails (`yolo_rails/`)

| Fichier | Rôle |
|---|---|
| `train_yolo_rails.py` | Entraînement puis validation |
| `args.yaml` | Réglages exacts de l'entraînement d'origine (30 époques, 640 px, CPU) |
| `results.csv` | Pertes et métriques par époque de cet entraînement |

```sh
pip install ultralytics
python train_yolo_rails.py
```

Il faut d'abord renseigner `DATA_YAML` dans le script. Le `data.yaml` et les
images annotées du jeu d'origine ne sont pas dans le dépôt.

---

## 2. DeepLabV3+ rails (`deeplab_rails/`)

| Fichier | Rôle |
|---|---|
| `railtsv/` | Paquet complet : préparation, découpage, entraînement, évaluation |
| `preparation/prepare_railsem_egopath.py` | Convertit les annotations ego-path de RailSem19 en masques |
| `preparation/export_labelme.py` | Exporte les polygones Labelme relus (annotations TSV) |

Démarche : préapprentissage sur RailSem19, puis apprentissage sur les annotations
ego-path, puis adaptation aux images TSV annotées. Les commandes se lancent
depuis `training/deeplab_rails/` :

```sh
pip install "torch>=2.6,<3" "torchvision>=0.21,<1" segmentation-models-pytorch==0.5.0 \
            albumentations==2.0.8 "opencv-python-headless>=4.10,<5" "numpy>=1.26,<3" \
            "Pillow>=10,<14" imageio-ffmpeg==0.6.0

python -m railtsv.cli check                                   # tester le matériel (MPS/CPU)
python -m railtsv.cli prepare-railsem --images ... --masks ... --config ... --out ...
python preparation/prepare_railsem_egopath.py --annotation ... --images ... --splits ... --out ...
python preparation/export_labelme.py --session ... --task corridor --out ...
python -m railtsv.cli split --manifest ... --out ...          # séparation train/val/test par séquence
python -m railtsv.cli train --train ... --val ... --out ... --task corridor --height 480 --width 640 --pretrained
python -m railtsv.cli train --train ... --val ... --out ... --task corridor --height 480 --width 640 \
                            --init <checkpoint_précédent.pt>                     # adaptation aux images TSV
python -m railtsv.cli evaluate --checkpoint ... --manifest ... --out ...
```

Chaque commande accepte `--help`. Les tâches disponibles (`--task`) sont
`binary`, `tsv`, `corridor`, `railsem_track` et `railsem_egopath`.

Résultat de développement rapporté par l'auteur : Dice de 97,27 % sur 12 images TSV.

---

## 3. Déchets (`dechets/`)

| Fichier | Rôle |
|---|---|
| `prepare_taco_seg.py` | Télécharge TACO et prépare un jeu YOLO de segmentation à une classe |
| `train_litter.py` | Adapte un YOLO26n-seg pré-entraîné à ce jeu |
| `evaluate_original_coco.py` | Score COCO des prédictions sur les masques originaux de TACO |

```sh
pip install ultralytics pyyaml faster-coco-eval

python prepare_taco_seg.py --root <dossier_taco> --mode all
python train_litter.py --data <dossier_taco>/.../data.yaml --model yolo26n-seg.pt --out <nouveau_dossier> \
                       --epochs 12 --batch 2 --imgsz 640
python evaluate_original_coco.py --dataset ... --evaluation ... --out ...
```

`train_litter.py` refuse d'écrire dans un dossier existant et ne télécharge rien
lui-même : `yolo26n-seg.pt` doit déjà être présent en local.

Résultat rapporté par l'auteur sur le test TACO original (173 images, 452 objets) :
AP50–95 = 31,77 %.

---

## Modèles pré-entraînés (aucun entraînement)

Ces modèles sont utilisés tels quels :

| Modèle | Source | Rôle dans la pipeline |
|---|---|---|
| `yolo26m.pt` | Ultralytics (COCO), téléchargé automatiquement | Détection d'objets |
| `yoloe-26m-seg.pt` + `mobileclip2_b.ts` | Ultralytics (YOLOE, vocabulaire ouvert), téléchargés automatiquement | Détection par mots-clés |
| `models/yolo26s-seg.pt` | Ultralytics (COCO) | Silhouettes des objets (gabarit 2D) |
| `depth-anything/Depth-Anything-V2-Small-hf` | Hugging Face | Profondeur monoculaire |
| `nvidia/segformer-b5-finetuned-ade-640-640` | Hugging Face (ADE20K) | Segmentation de scène (végétation...) |

Les licences des jeux de données (RailSem19, TACO) et des poids doivent être
respectées.
