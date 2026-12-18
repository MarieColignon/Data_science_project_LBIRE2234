# -*- coding: utf-8 -*-
"""
SEGMENTATION DE LA SCÈNE (étape 3) : VÉGÉTATION, CONSTRUCTIONS, INFRASTRUCTURE (SegFormer-B5, ADE20K)
Sorties par image (intermediaires/04_segmentation_scene/ avec main.py) : masks_vegetation/,
masks_infrastructure/, masks_constructions/, zones/ et zones.csv. Lus par analysis_3d.py / analysis_2d.py.
Optimisé : Batching GPU, FP16 (autocast), fusion des groupes avant redimensionnement et I/O asynchrone.
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

MODEL_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"

GROUPES = {
    "vegetation":     {"ids": [4, 17, 72],                       "class_id": 0, "couleur": (0, 200, 0)},
    "constructions":  {"ids": [1, 25, 79, 88, 86, 114, 106, 48], "class_id": 1, "couleur": (0, 140, 255)},
    "infrastructure": {"ids": [93, 43, 61],                      "class_id": 2, "couleur": (255, 80, 0),
                       "aire_min": 400},
}
SEUIL = 0.5
AIRE_MIN_PX = 150


def probas_de_groupes(pc, ids_pc, groupes=GROUPES):
    pos = {i: k for k, i in enumerate(ids_pc)}
    return {nom: np.clip(pc[[pos[i] for i in g["ids"]]].sum(axis=0), 0, 1) for nom, g in groupes.items()}


def zones_depuis_probas(probas, depth_map=None, seuil=SEUIL, aire_min=AIRE_MIN_PX, groupes=GROUPES, depth_min=None):
    zones = []
    for nom, p in probas.items():
        H, W = p.shape
        m = (p >= seuil)
        if depth_map is not None and depth_min is not None:
            m = m & (depth_map >= depth_min)
        m = m.astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        aire_seuil = groupes[nom].get("aire_min", aire_min)
        for c in contours:
            if len(c) < 3 or cv2.contourArea(c) < aire_seuil:
                continue
            masque = np.zeros((H, W), np.uint8)
            cv2.drawContours(masque, [c], -1, 1, -1)
            masque = masque.astype(bool)
            zones.append({
                "group": nom,
                "class_id": groupes[nom]["class_id"],
                "mask": masque,
                "depth": float(depth_map[masque].mean()) if depth_map is not None else None,
            })
    return zones


def extraire_masques_binaires(zones, forme, groupes=GROUPES):
    """Convertit la liste des zones détectées en dictionnaire de masques uint8 (0 ou 255) par groupe."""
    par_groupe = {g: np.zeros(forme, dtype=np.uint8) for g in groupes}
    for z in zones:
        par_groupe[z["group"]][z["mask"]] = 255
    return par_groupe


def _ecrire_png(chemin, image):
    ok, buf = cv2.imencode(".png", image)
    assert ok, "encodage PNG impossible"
    with open(chemin, "wb") as f:
        f.write(buf.tobytes())


def _ecrire_fichiers_frame(zones, dossier, nom, forme, groupes=GROUPES):
    """Écrit uniquement les images PNG d'une frame (utilisable dans un ThreadPool)."""
    carte = np.zeros(forme, np.uint16)
    par_groupe = extraire_masques_binaires(zones, forme, groupes)
    for i, z in enumerate(zones, start=1):
        carte[z["mask"]] = i
    _ecrire_png(os.path.join(dossier, "zones", nom + ".png"), carte)
    for g, m in par_groupe.items():
        _ecrire_png(os.path.join(dossier, "masks_" + g, nom + ".png"), m)


def sauver_zones(zones, dossier, nom, forme, groupes=GROUPES):
    os.makedirs(os.path.join(dossier, "zones"), exist_ok=True)
    for g in groupes:
        os.makedirs(os.path.join(dossier, "masks_" + g), exist_ok=True)
    _ecrire_fichiers_frame(zones, dossier, nom, forme, groupes)

    chemin = os.path.join(dossier, "zones.csv")
    nouveau = not os.path.exists(chemin)
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if nouveau:
            w.writerow(["frame", "zone_id", "group", "class_id", "depth", "pixels"])
        for i, z in enumerate(zones, start=1):
            w.writerow([nom, i, z["group"], z["class_id"], "" if z["depth"] is None else f"{z['depth']:.3f}", int(z["mask"].sum())])


class SceneSegmenter:
    """Wrapper SegFormer-B5 optimisé GPU (Batch + FP16)."""

    def __init__(self, device=None, model_name=MODEL_NAME, seuil=SEUIL, groupes=GROUPES, depth_min=None):
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = "cuda" in str(self.device)
        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()
        self.seuil, self.groupes, self.depth_min = seuil, groupes, depth_min

    @torch.inference_mode()
    def _logits_to_probas_groupes(self, logits_single, target_size):
        """Fusionne les groupes à la résolution native des logits (160x160) avant upscaling."""
        H, W = target_size
        probs_160 = F.softmax(logits_single.float(), dim=0)  # [150, h_low, w_low]
        group_maps = []
        group_names = list(self.groupes.keys())
        for nom in group_names:
            ids = self.groupes[nom]["ids"]
            g_prob = torch.clamp(probs_160[ids].sum(dim=0), 0.0, 1.0)
            group_maps.append(g_prob)

        stacked = torch.stack(group_maps, dim=0).unsqueeze(0)  # [1, 3, h_low, w_low]
        upsampled = F.interpolate(stacked, size=(H, W), mode="bilinear", align_corners=False)[0]
        upsampled_np = upsampled.cpu().numpy()
        return {nom: upsampled_np[idx] for idx, nom in enumerate(group_names)}

    def probas_par_classe(self, pil_image, target_size=None, ids=None):
        H, W = target_size if target_size else (pil_image.height, pil_image.width)
        ids = ids if ids is not None else sorted({i for g in self.groupes.values() for i in g["ids"]})
        with torch.inference_mode():
            entree = self.processor(images=pil_image, return_tensors="pt").to(self.device)
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self.model(**entree).logits[0]
            else:
                logits = self.model(**entree).logits[0]
            p = F.softmax(logits.float(), dim=0)[ids].cpu().numpy()
        return np.stack([np.clip(cv2.resize(p[k], (W, H), interpolation=cv2.INTER_LINEAR), 0, 1) for k in range(len(ids))])

    def detect(self, pil_image, target_size=None, depth_map=None):
        H, W = target_size if target_size else (pil_image.height, pil_image.width)
        with torch.inference_mode():
            entree = self.processor(images=pil_image, return_tensors="pt").to(self.device)
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self.model(**entree).logits[0]
            else:
                logits = self.model(**entree).logits[0]
            probas = self._logits_to_probas_groupes(logits, (H, W))
        return zones_depuis_probas(probas, depth_map, self.seuil, groupes=self.groupes, depth_min=self.depth_min)

    @torch.inference_mode()
    def detect_and_save_batch(self, images_paths, dossier_sortie, batch_size=8):
        """Traite et sauvegarde toute une liste d'images par lots GPU."""
        os.makedirs(os.path.join(dossier_sortie, "zones"), exist_ok=True)
        for g in self.groupes:
            os.makedirs(os.path.join(dossier_sortie, "masks_" + g), exist_ok=True)

        lignes_csv = []
        io_futures = []

        def _charger_pil(p):
            with Image.open(p) as im:
                return im.convert("RGB")

        with ThreadPoolExecutor(max_workers=4) as io_pool:
            for start in range(0, len(images_paths), batch_size):
                batch_paths = images_paths[start : start + batch_size]
                pil_images = list(io_pool.map(_charger_pil, batch_paths))

                entrees = self.processor(images=pil_images, return_tensors="pt").to(self.device)
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits_batch = self.model(**entrees).logits
                else:
                    logits_batch = self.model(**entrees).logits

                for idx_b, (chemin, pil_im) in enumerate(zip(batch_paths, pil_images)):
                    H, W = pil_im.height, pil_im.width
                    probas = self._logits_to_probas_groupes(logits_batch[idx_b], (H, W))
                    zones = zones_depuis_probas(
                        probas, depth_map=None, seuil=self.seuil,
                        groupes=self.groupes, depth_min=self.depth_min
                    )
                    nom = chemin.stem
                    io_futures.append(
                        io_pool.submit(_ecrire_fichiers_frame, zones, dossier_sortie, nom, (H, W), self.groupes)
                    )
                    for i, z in enumerate(zones, start=1):
                        lignes_csv.append([
                            nom, i, z["group"], z["class_id"],
                            "" if z["depth"] is None else f"{z['depth']:.3f}",
                            int(z["mask"].sum()),
                        ])

                done = min(start + batch_size, len(images_paths))
                if done % 24 == 0 or done == len(images_paths):
                    print(f"    {done}/{len(images_paths)} images segmentées")

            for fut in io_futures:
                fut.result()

        chemin_csv = os.path.join(dossier_sortie, "zones.csv")
        with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["frame", "zone_id", "group", "class_id", "depth", "pixels"])
            w.writerows(lignes_csv)