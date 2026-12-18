# -*- coding: utf-8 -*-
"""
DÉTECTION DES OBJETS (étape 2) : YOLO26 (classes COCO) + YOLOE-26 (mots-clés libres).
====================================================================================
Écrit un fichier de labels YOLO par image (classes COCO, puis classes YOLOE à partir de 100) :
    labels/frame_0000.txt        classe xc yc l h (normalisés 0-1)
    labels_conf/frame_0000.txt   idem + score de confiance
    classes.txt                  correspondance numéro -> nom (lue par object_classes.py)
    detection_params.json        modèles, classes, mots-clés et seuils utilisés

Utilisation :
    python object_detection.py --dataset nom              # images de datasets/nom/images/
    python object_detection.py --images-dir D --out-dir S # chemins complets (utilisé par main.py :
                                                          # 01_extraction_video -> 03_detections_objets)
Options : --classes (COCO), --extra (mots-clés YOLOE) ou --no-extra, --conf, --conf-extra, --imgsz.
Calcul sur GPU CUDA (FP16) ou Apple MPS si disponible, sinon CPU.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch
from ultralytics import YOLO, YOLOE

from utils import lire_image

YOLOE_ID_START = 100

DEFAULT_COCO = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "chair",
    "cat", "dog", "horse", "sheep", "cow", "traffic light", "umbrella",
]

DEFAULT_EXTRA = [
    "utility pole", "electricity pylon tower", "pylon", "traffic sign",
    "railway signal", "level crossing barrier", "awning", "wooden box",
]

IMG_EXT = {".jpg", ".jpeg", ".png"}


def resolve_coco(names_arg, model):
    name_to_id = {v: k for k, v in model.names.items()}
    ids = []
    for c in names_arg:
        c = c.lower().replace("_", " ")
        if c.isdigit() and int(c) in model.names:
            ids.append(int(c))
        elif c in name_to_id:
            ids.append(name_to_id[c])
        else:
            raise ValueError(f"Classe COCO inconnue : '{c}'. Disponibles : {list(name_to_id)}")
    return sorted(set(ids))


def boxes_to_lines(boxes, id_map, min_area):
    lines, lines_conf = [], []
    if boxes is None or len(boxes) == 0:
        return lines, lines_conf
    cls_arr = boxes.cls.cpu().numpy().astype(int)
    conf_arr = boxes.conf.cpu().numpy()
    xywhn_arr = boxes.xywhn.cpu().numpy()
    for c, cf, (x, y, w, h) in zip(cls_arr, conf_arr, xywhn_arr):
        if w * h < min_area:
            continue
        mapped = id_map[int(c)]
        lines.append(f"{mapped} {x} {y} {w} {h}")
        lines_conf.append(f"{mapped} {x} {y} {w} {h} {cf:.4f}")
    return lines, lines_conf


def chunked(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def main():
    parser = argparse.ArgumentParser(description="Détection d'objets (YOLO26 + YOLOE-26) et écriture des labels.")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    # Chemins complets (utilisés par main.py) : remplacent la recherche dans datasets/
    parser.add_argument("--images-dir", type=str, default=None,
                        help="Dossier contenant images/ (remplace --dataset)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Dossier où écrire labels/, labels_conf/, classes.txt (remplace --out)")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_COCO)
    parser.add_argument("--extra", nargs="+", default=DEFAULT_EXTRA)
    parser.add_argument("--no-extra", action="store_true")
    parser.add_argument("--model", type=str, default="yolo26m.pt")
    parser.add_argument("--model-extra", type=str, default="yoloe-26m-seg.pt")
    parser.add_argument("--conf", type=float, default=0.6)
    parser.add_argument("--conf-extra", type=float, default=0.4)
    parser.add_argument("--min-area", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = 0
        use_half = True
        batch_size = args.batch
        print(f"[YOLO] GPU CUDA ({torch.cuda.get_device_name(0)}) | FP16 actif | batch={batch_size}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        use_half = False
        batch_size = args.batch
        print(f"[YOLO] GPU Apple MPS | batch={batch_size}")
    else:
        device = "cpu"
        use_half = False
        batch_size = 4
        print("[YOLO] ATTENTION : Exécution sur CPU (aucun GPU détecté).")

    base = Path(__file__).resolve().parent
    datasets_dir = base / "datasets"

    if args.images_dir:
        frames_dir = Path(args.images_dir)
        frames_name = frames_dir.name
        name = None
    else:
        available = sorted(p.name for p in datasets_dir.iterdir() if p.is_dir()) if datasets_dir.exists() else []
        name = args.dataset
        if name is None:
            with_images = [n for n in available if (datasets_dir / n / "images").exists()
                           or (datasets_dir / n / "source.txt").exists()]
            if len(with_images) == 1:
                name = with_images[0]
            else:
                raise SystemExit("Précise --dataset. Disponibles : " + (", ".join(available) or "aucun"))

        in_dir = datasets_dir / name
        if not in_dir.exists():
            raise SystemExit(f"Dataset introuvable : {in_dir}")

        frames_name = (in_dir / "source.txt").read_text().strip() if (in_dir / "source.txt").exists() else name
        frames_dir = datasets_dir / frames_name
    img_dir = frames_dir / "images"

    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"Aucune image dans {img_dir}.")

    print(f"Images : {img_dir} ({len(images)} frames)")

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.out or name:
        out_dir = datasets_dir / (args.out or name)
    else:
        raise SystemExit("Avec --images-dir, précise aussi --out-dir.")
    lbl_dir = out_dir / "labels"
    lbl_conf_dir = out_dir / "labels_conf"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    lbl_conf_dir.mkdir(parents=True, exist_ok=True)

    if not args.out_dir and out_dir.resolve() != frames_dir.resolve():
        (out_dir / "source.txt").write_text(frames_name + "\n")

    for p in list(lbl_dir.glob("frame_*.txt")) + list(lbl_conf_dir.glob("frame_*.txt")):
        p.unlink()

    model_coco = YOLO(args.model)
    coco_ids = resolve_coco(args.classes, model_coco)
    coco_map = {i: i for i in coco_ids}

    use_extra = not args.no_extra
    extra_names = [e.lower().replace("_", " ") for e in args.extra] if use_extra else []
    model_open = None
    open_map = {}

    if use_extra:
        model_open = YOLOE(args.model_extra)
        model_open.set_classes(extra_names, model_open.get_text_pe(extra_names))
        open_map = {i: YOLOE_ID_START + i for i in range(len(extra_names))}

    entries = [f"{i} {model_coco.names[i]}" for i in coco_ids]
    entries += [f"{YOLOE_ID_START + i} {n}" for i, n in enumerate(extra_names)]
    (out_dir / "classes.txt").write_text("\n".join(entries) + "\n")

    (out_dir / "detection_params.json").write_text(json.dumps({
        "dataset_images": frames_name,
        "nb_images": len(images),
        "model": args.model,
        "model_extra": args.model_extra if use_extra else None,
        "classes_coco": [model_coco.names[i] for i in coco_ids],
        "extra": extra_names,
        "conf": args.conf,
        "conf_extra": args.conf_extra if use_extra else None,
        "min_area": args.min_area,
        "imgsz": args.imgsz,
    }, indent=2, ensure_ascii=False))

    n_coco = n_open = processed = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        for batch_paths in chunked(images, batch_size):
            raw_frames = list(executor.map(lire_image, batch_paths))
            valid_items = [(p, f) for p, f in zip(batch_paths, raw_frames) if f is not None]
            if not valid_items:
                continue

            paths_ok, frames_ok = zip(*valid_items)
            frames_list = list(frames_ok)

            r1_batch = model_coco.predict(
                frames_list, conf=args.conf, classes=coco_ids,
                imgsz=args.imgsz, device=device, half=use_half, verbose=False,
            )

            r2_batch = [None] * len(frames_list)
            if use_extra:
                r2_batch = model_open.predict(
                    frames_list, conf=args.conf_extra,
                    imgsz=args.imgsz, device=device, half=use_half, verbose=False,
                )

            for img_path, r1, r2 in zip(paths_ok, r1_batch, r2_batch):
                stem = img_path.stem
                lines_coco, conf_coco = boxes_to_lines(r1.boxes, coco_map, args.min_area)
                lines_open, conf_open = [], []
                if use_extra and r2 is not None:
                    lines_open, conf_open = boxes_to_lines(r2.boxes, open_map, args.min_area)

                lines = lines_coco + lines_open
                lines_conf = conf_coco + conf_open
                (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                (lbl_conf_dir / f"{stem}.txt").write_text("\n".join(lines_conf) + ("\n" if lines_conf else ""))
                n_coco += len(lines_coco)
                n_open += len(lines_open)

            processed += len(paths_ok)
            if len(images) <= 300 or processed % 96 == 0 or processed == len(images):
                print(f"  Progression : {processed}/{len(images)} frames traitées")

    print(f"\nTerminé : {len(images)} frames, {n_coco} objets YOLO26 + {n_open} objets YOLOE.")


if __name__ == "__main__":
    main()