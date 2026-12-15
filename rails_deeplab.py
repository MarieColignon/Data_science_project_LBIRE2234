"""Rails TSV : détection du couloir des rails par DeepLabV3+.

API : RailDetector(checkpoint).detect(image_rgb, metadata=info).
Utilisé par rails_fusion.py, qui fusionne ce résultat avec celui de rails_yolo.py (YOLO).
L'import ne charge aucun modèle, ne lance aucun traitement et ne crée aucun fichier.
Dépendances d'inférence : numpy, opencv-python, torch, segmentation-models-pytorch.
"""
import hashlib
from pathlib import Path


def _interval(row, label):
    import numpy as np
    xs = np.flatnonzero(row == label)
    if len(xs) < 2:
        return (None, 'rail_absent_or_too_thin')
    if np.any(np.diff(xs) != 1):
        return (None, 'multiple_segments')
    if xs[0] == 0 or xs[-1] == len(row) - 1:
        return (None, 'rail_cut_by_image_edge')
    return ((int(xs[0]), int(xs[-1])), '')


def _corridor_interval(row):
    """One complete observed corridor interval, never an inferred hidden edge."""
    interval, reason = _interval(row, 1)
    return (interval, {'rail_absent_or_too_thin': 'corridor_absent_or_too_thin', 'rail_cut_by_image_edge': 'corridor_cut_by_image_edge'}.get(reason, reason))


def corridor_profile(mask, probabilities, min_score=0.55, step=8):
    """Exact midpoint of one observed corridor interval per image row.

    Check every intervening row even when storing only one point every `step`
    rows. Missing, ambiguous, low-score or cut portions therefore stay gaps.
    No rail thickness, extrapolation, physical gauge or centreline smoothing.
    """
    import numpy as np
    mask, probs = (np.asarray(mask), np.asarray(probabilities))
    if mask.ndim != 2 or probs.shape != (2, *mask.shape) or (not mask.size) or (step < 1):
        raise ValueError('Dimensions ou pas de l’axe du couloir invalides')
    if not 0 <= min_score <= 1 or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError('Score ou probabilités invalides')
    h, w = mask.shape
    segments, current, previous = ([], [], None)
    for y in range(h):
        interval, reason = _corridor_interval(mask[y])
        valid = not reason
        if valid:
            valid = float(probs[1, y, mask[y] == 1].mean()) >= min_score
        if valid and previous is not None:
            if max((abs(a - b) for a, b in zip(interval, previous))) > max(8, 0.025 * w):
                if len(current) >= 3:
                    segments.append(current)
                current = []
        if valid:
            left, right = interval
            if y % step == 0:
                current.append(dict(y=y, left_inner_x=left, right_inner_x=right, center_x=(left + right) / 2, apparent_width_px=right - left))
            previous = interval
        else:
            if len(current) >= 3:
                segments.append(current)
            current, previous = ([], None)
    if len(current) >= 3:
        segments.append(current)
    return dict(segments=segments, points=sum((len(s) for s in segments)), representation='corridor', definition='Exact image-row midpoint of predicted corridor-boundary pixel centres', units='input image pixels', inferred_hidden_parts=False)


def predict(model, rgb, device, height, width):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    h, w = rgb.shape[:2]
    scale = min(height / h, width / w)
    nh, nw = (max(1, round(h * scale)), max(1, round(w * scale)))
    top, left = ((height - nh) // 2, (width - nw) // 2)
    prepared = np.full((height, width, 3), (124, 116, 104), np.uint8)
    prepared[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh))
    x = (prepared.astype(np.float32) / 255 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(device)).cpu()
        logits = logits[:, :, top:top + nh, left:left + nw]
        probs = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False).softmax(1)[0].numpy()
    return (probs.argmax(0).astype(np.uint8), probs)


class RailDetector:
    """Load the DeepLab checkpoint once, then reuse detect() for every frame.

    Input: RGB uint8 array (H, W, 3) or PIL RGB image. For OpenCV arrays,
    pass color_space='BGR'. The input is never modified. No file is written.
    Output: raw corridor mask, accepted segments and CSV-ready geometric rows.
    Coordinates always refer to the input image; no camera scale is inferred.
    """

    def __init__(self, checkpoint, device='auto', min_score=.55, row_step=8):
        import torch
        import segmentation_models_pytorch as smp
        if not 0 <= min_score <= 1 or not isinstance(row_step, int) or row_step < 1:
            raise ValueError('Score entre 0 et 1 et pas vertical entier positif requis.')
        if device not in ('auto', 'cpu', 'cuda', 'mps'):
            raise ValueError('Device attendu : auto, cpu, cuda ou mps.')
        path = Path(checkpoint).resolve()
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            handle.seek(0)
            weights = torch.load(handle, map_location='cpu', weights_only=True)
        expected = dict(format='railtsv-deeplab-v1', architecture='DeepLabV3Plus', encoder='resnet50',
                        task='corridor', classes=['background', 'couloir'], preprocessing='imagenet-letterbox-v1')
        if not isinstance(weights, dict) or any(weights.get(k) != v for k, v in expected.items()):
            raise ValueError('Poids TSV DeepLab couloir/ImageNet attendus, pas des poids YOLO ou publics génériques.')
        if weights.get('synthetic_demo') or weights.get('training_only_demo'):
            raise ValueError('Poids de démonstration non acceptés pour cet export.')
        self.height, self.width = weights['height'], weights['width']
        if any(not isinstance(v, int) or v < 32 or v % 16 for v in (self.height, self.width)):
            raise ValueError('Dimensions réseau incompatibles.')
        self.device = device if device != 'auto' else (
            'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None,
                                     encoder_output_stride=16, in_channels=3, classes=2, activation=None)
        self.model.load_state_dict(weights['state_dict'], strict=True)
        self.model.to(self.device).eval()
        self.checkpoint_sha256 = digest
        self.min_score, self.row_step = min_score, row_step

    def detect(self, image, *, metadata=None, color_space='RGB'):
        """Return a frame result. metadata is optional until CSV export.

        segments contains one dict per continuous accepted segment, with NumPy
        arrays u_centre, v_centre, w_px, x_rail_gauche and x_rail_droit.
        rows contains every sampled height, including rejected rows with None
        coordinates. mask is the raw predicted corridor, not the filtered profile.
        """
        import numpy as np
        if color_space not in ('RGB', 'BGR'):
            raise ValueError("color_space doit être 'RGB' ou 'BGR'.")
        if hasattr(image, 'mode') and (image.mode != 'RGB' or color_space != 'RGB'):
            raise ValueError("Une image PIL doit être convertie avec .convert('RGB').")
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError('Image RGB/BGR uint8 de dimensions (H, W, 3) requise.')
        if color_space == 'BGR':
            rgb = rgb[:, :, ::-1]
        height, width = rgb.shape[:2]
        info = dict(metadata) if metadata is not None else {}
        for key, expected in (('image_width', width), ('image_height', height)):
            if key in info and info[key] != expected:
                raise ValueError(f'{key} ne correspond pas à l’image commune.')
        mask, probs = predict(self.model, rgb, self.device, self.height, self.width)
        profile = corridor_profile(mask, probs, self.min_score, self.row_step)
        accepted, segments = {}, []
        for i, segment in enumerate(profile['segments']):
            segments.append(dict(
                segment_id=i,
                u_centre=np.array([p['center_x'] for p in segment], dtype=float),
                v_centre=np.array([p['y'] for p in segment], dtype=float),
                w_px=np.array([p['apparent_width_px'] for p in segment], dtype=float),
                x_rail_gauche=np.array([p['left_inner_x'] for p in segment], dtype=float),
                x_rail_droit=np.array([p['right_inner_x'] for p in segment], dtype=float)))
            accepted.update({p['y']: (i, p) for p in segment})
        rows = []
        for y in range(0, height, self.row_step):
            row = dict(segment_id=None, y=y, x_rail_gauche=None, x_rail_droit=None, x_centre=None,
                       largeur_pixels=None, valid=0, status='no_accepted_corridor')
            if y in accepted:
                i, p = accepted[y]
                row.update(segment_id=i, x_rail_gauche=p['left_inner_x'], x_rail_droit=p['right_inner_x'],
                           x_centre=p['center_x'], largeur_pixels=p['apparent_width_px'], valid=1, status='predicted')
            rows.append(row)
        return dict(metadata=info, image_width=width, image_height=height, mask=(mask == 1),
                    segments=segments, rows=rows, method='deeplab',
                    representation='predicted_corridor_boundaries', coordinate_space='input_image_pixels',
                    checkpoint_sha256=self.checkpoint_sha256, min_score=self.min_score, row_step=self.row_step)
