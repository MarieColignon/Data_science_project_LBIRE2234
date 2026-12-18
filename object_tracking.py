# -*- coding: utf-8 -*-
"""
SUIVI DYNAMIQUE DES OBJETS (flux optique Lucas-Kanade)
=====================================================
Utilisé par analysis_3d.py et analysis_2d.py pour suivre les objets d'une image à la suivante.
Supporte :
  - L'initialisation depuis des détections standard [{"label", "score", "bbox"}, ...]
  - L'initialisation directe depuis des labels YOLO (.txt) normalisés (xc, yc, bw, bh)
  - L'assignation d'identifiants uniques persistants (`id`) sur chaque piste
  - Le suivi inter-images par flux optique pyramidal Lucas-Kanade avec filtre Forward-Backward
La vitesse propre des objets suivis est calculée par utils.vitesse_objet_ms (avance réelle du
train et durée réelle entre les deux images).
"""

import cv2
import numpy as np


class DynamicObjectTracker:
    """Suivi multi-objets par flux optique pyramidal Lucas-Kanade."""

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 480,
        score_threshold: float = 0.40,
        fb_error_threshold: float = 1.8,
        scale_clip: tuple = (0.94, 1.07),
    ):
        self.w = int(frame_width)
        self.h = int(frame_height)
        self.score_threshold = float(score_threshold)
        self.fb_error_threshold = float(fb_error_threshold)
        self.scale_clip = scale_clip
        self.tracks = []
        self._next_id = 1
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def set_frame_size(self, width: int, height: int):
        """Met à jour dynamiquement la résolution de travail si la vidéo/image change de taille."""
        self.w = int(width)
        self.h = int(height)

    # ----------------------------------------------------------------
    def _sample_box_points(self, gray: np.ndarray, bbox: list) -> np.ndarray:
        """Échantillonne des points caractéristiques à l'intérieur d'une bbox
        (marge de 10% pour éviter les bords), avec repli sur une grille régulière 4x4."""
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.w, x2), min(self.h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            return np.empty((0, 1, 2), dtype=np.float32)

        mx, my = int(0.10 * bw), int(0.10 * bh)
        rx1, ry1 = x1 + mx, y1 + my
        rx2, ry2 = max(rx1 + 4, x2 - mx), max(ry1 + 4, y2 - my)
        roi = gray[ry1:ry2, rx1:rx2]

        pts = cv2.goodFeaturesToTrack(
            roi, maxCorners=28, qualityLevel=0.05, minDistance=3, blockSize=5
        )
        if pts is not None and len(pts) >= 4:
            pts[:, 0, 0] += rx1
            pts[:, 0, 1] += ry1
            return pts.astype(np.float32)

        # Repli : grille régulière 4x4
        gx = np.linspace(rx1 + 1, rx2 - 1, 4, dtype=np.float32)
        gy = np.linspace(ry1 + 1, ry2 - 1, 4, dtype=np.float32)
        xx, yy = np.meshgrid(gx, gy)
        return np.column_stack([xx.ravel(), yy.ravel()]).reshape(-1, 1, 2).astype(np.float32)

    # ----------------------------------------------------------------
    def reset_from_detections(self, gray: np.ndarray, detections: list, keep_ids: bool = False):
        """(Ré)initialise les pistes à partir d'une liste de détections.

        Format attendu :
            [{"label": str, "score": float, "bbox": [x1, y1, x2, y2], ...}, ...]
        """
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        self.set_frame_size(gray.shape[1], gray.shape[0])

        if not keep_ids:
            self._next_id = 1
        self.tracks = []
        if not detections:
            return

        for det in detections:
            score_f = float(det.get("score", 1.0))
            if score_f < self.score_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(self.w), x2), min(float(self.h), y2)
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue

            bbox = [x1, y1, x2, y2]
            pts = self._sample_box_points(gray, bbox)
            track_id = det.get("id", self._next_id)
            if "id" not in det:
                self._next_id += 1

            self.tracks.append({
                "id": track_id,
                "label": str(det.get("label", "objet")).strip(),
                "cls_id": det.get("cls_id", None),
                "score": score_f,
                "bbox": bbox,
                "dx": 0.0,
                "dy": 0.0,
                "scale": 1.0,
                "pts": pts,
            })

    # ----------------------------------------------------------------
    def reset_from_yolo_txt(
        self,
        gray: np.ndarray,
        label_path: str,
        class_names: dict = None,
        keep_ids: bool = False,
    ):
        """Pont direct pour `analysis_2d.py` : charge un fichier d'annotations YOLO (.txt)
        au format `cls_id xc yc bw bh [score]` et initialise les pistes."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape[:2]
        detections = []

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                score = float(parts[5]) if len(parts) >= 6 else 1.0

                x1 = (xc - bw / 2.0) * W
                y1 = (yc - bh / 2.0) * H
                x2 = (xc + bw / 2.0) * W
                y2 = (yc + bh / 2.0) * H
                label = class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id)

                detections.append({
                    "label": label,
                    "cls_id": cls_id,
                    "score": score,
                    "bbox": [x1, y1, x2, y2],
                })

        self.reset_from_detections(gray, detections, keep_ids=keep_ids)

    # ----------------------------------------------------------------
    def update(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> list:
        """Propage chaque piste d'une frame à l'autre par flux optique Lucas-Kanade.
        Retourne la liste des pistes actives."""
        if prev_gray.ndim == 3:
            prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
        if curr_gray.ndim == 3:
            curr_gray = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY)

        active_tracks = []
        for tr in self.tracks:
            pts0 = tr["pts"]
            if pts0 is None or len(pts0) < 4:
                continue

            pts1, st1, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, pts0, None, **self.lk_params
            )
            pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray, prev_gray, pts1, None, **self.lk_params
            )
            fb_err = np.linalg.norm(pts0 - pts0_back, axis=2).ravel()
            good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < self.fb_error_threshold)
            if np.sum(good) < 4:
                continue

            p0 = pts0[good].reshape(-1, 2)
            p1 = pts1[good].reshape(-1, 2)
            disp = p1 - p0
            dx = float(np.median(disp[:, 0]))
            dy = float(np.median(disp[:, 1]))

            # Estimation du facteur d'échelle (zoom avant/arrière de l'objet)
            c0 = np.median(p0, axis=0)
            c1 = np.median(p1, axis=0)
            r0 = np.linalg.norm(p0 - c0, axis=1)
            r1 = np.linalg.norm(p1 - c1, axis=1)
            valid_r = r0 > 2.0
            if np.sum(valid_r) >= 3:
                scale = float(np.clip(np.median(r1[valid_r] / r0[valid_r]), *self.scale_clip))
            else:
                scale = 1.0

            x1, y1, x2, y2 = tr["bbox"]
            cx = 0.5 * (x1 + x2) + dx
            cy = 0.5 * (y1 + y2) + dy
            bw = (x2 - x1) * scale
            bh = (y2 - y1) * scale

            nx1 = max(0.0, cx - 0.5 * bw)
            ny1 = max(0.0, cy - 0.5 * bh)
            nx2 = min(float(self.w), cx + 0.5 * bw)
            ny2 = min(float(self.h), cy + 0.5 * bh)
            if (nx2 - nx1) < 6 or (ny2 - ny1) < 6:
                continue

            new_bbox = [nx1, ny1, nx2, ny2]
            new_pts = p1.reshape(-1, 1, 2).astype(np.float32)
            if len(new_pts) < 8:
                resampled = self._sample_box_points(curr_gray, new_bbox)
                if len(resampled) >= 4:
                    new_pts = resampled

            tr["bbox"] = new_bbox
            tr["dx"] = dx
            tr["dy"] = dy
            tr["scale"] = scale
            tr["pts"] = new_pts
            active_tracks.append(tr)

        self.tracks = active_tracks
        return self.tracks

    # ----------------------------------------------------------------
    def get_clean_tracks(self) -> list:
        """Retourne les pistes sans le tableau numpy `pts` (prêt pour export JSON/CSV)."""
        return [
            {k: v for k, v in tr.items() if k != "pts"}
            for tr in self.tracks
        ]
