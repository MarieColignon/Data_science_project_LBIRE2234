# -*- coding: utf-8 -*-
"""
MODULE CARTE DE PROFONDEUR (Depth Anything V2)
==============================================
Utilisé par analysis_3d.py (étape 4a). Calcule une carte de profondeur/disparité relative
(float32, HxW) pour chaque image ; analysis_3d.py l'enregistre dans intermediaires/05_profondeur/
(.npy valeurs brutes, .jpg visualisation) et la calibre en mètres sur l'écartement des rails.

Usage autonome :
    from depth_estimator import DepthEstimator
    depth_est = DepthEstimator()
    depth_map = depth_est.predict(pil_image, out_width=1280, out_height=720)
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class DepthEstimator:
    """Wrapper autour de Depth-Anything-V2-Small-hf."""

    def __init__(
        self,
        device: str = None,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
    ):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(model_name)
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def predict(
        self,
        pil_image: Image.Image,
        out_width: int = 640,
        out_height: int = 480,
    ) -> np.ndarray:
        """Retourne la carte de disparité/profondeur interpolée à (out_height, out_width) en float32."""
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        disp_map = F.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=(out_height, out_width),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        return disp_map.astype(np.float32)

    @staticmethod
    def save_depth_visual(disp_map: np.ndarray, out_png_path: str):
        """Sauvegarde une visualisation colorisée (INFERNO) de la carte de profondeur."""
        d_min, d_max = float(np.min(disp_map)), float(np.max(disp_map))
        if (d_max - d_min) > 1e-6:
            norm = ((disp_map - d_min) / (d_max - d_min) * 255.0).astype(np.uint8)
        else:
            norm = np.zeros_like(disp_map, dtype=np.uint8)
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        os.makedirs(os.path.dirname(out_png_path) or ".", exist_ok=True)
        cv2.imwrite(out_png_path, color_map)