# -*- coding: utf-8 -*-
"""
MODULE 2 - DÉTECTION D'OBJETS (label + cls_id + score + bbox)
===============================================================
Wrapper GroundingDINO zero-shot aligné avec `labels_config.py` (Labels.txt).
"""

import torch
from PIL import Image
from labels_config import DINO_INTRUSION_PROMPT, LABEL_TO_ID

TEXT_PROMPT = DINO_INTRUSION_PROMPT

DINO_COLORS = {
    "person": (19, 69, 139),
    "car": (0, 165, 255),
    "truck": (0, 165, 255),
    "bus": (0, 165, 255),
    "motorcycle": (0, 165, 255),
    "bicycle": (0, 165, 255),
    "cow": (255, 0, 255),
    "goat": (255, 0, 255),
    "sheep": (255, 0, 255),
    "horse": (255, 0, 255),
    "dog": (255, 0, 255),
    "cat": (255, 0, 255),
    "bird": (255, 0, 255),
    "train": (255, 255, 0),
    "waste": (0, 255, 255),
}

DEFAULT_SCORE_THRESHOLD = 0.40


class ObjectDetector:
    """Wrapper autour de GroundingDINO (zero-shot object detection)."""

    def __init__(
        self,
        device: str = None,
        model_name: str = "IDEA-Research/grounding-dino-base",
        text_prompt: str = TEXT_PROMPT,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(self.device).eval()
        self.text_prompt = text_prompt
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.score_threshold = score_threshold

    @torch.no_grad()
    def detect(self, pil_image: Image.Image, target_size: tuple) -> list:
        """
        Retourne une liste de dicts :
            [{"label": str, "cls_id": int, "score": float, "bbox": [x1, y1, x2, y2]}, ...]
        """
        inputs = self.processor(images=pil_image, text=self.text_prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            input_ids=inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[target_size],
        )[0]

        boxes = results["boxes"]
        scores = results["scores"]
        labels = results.get("text_labels", results.get("labels", []))

        detections = []
        for box, score, label in zip(boxes, scores, labels):
            score_f = float(score)
            if score_f < self.score_threshold:
                continue
            clean_label = str(label).strip().lower()
            cls_id = LABEL_TO_ID.get(clean_label, -1)
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            detections.append({
                "label": clean_label,
                "cls_id": cls_id,
                "score": round(score_f, 3),
                "bbox": [x1, y1, x2, y2],
            })
        return detections