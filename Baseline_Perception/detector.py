from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch
from ultralytics import YOLO

Detection = Dict[str, object]

_MODEL_CACHE: Dict[str, YOLO] = {}


def _normalize_device(device: str) -> object:
    """Normalize device string for Ultralytics.

    Accepts 'cpu' or 'cuda'. Returns 'cpu' or GPU index 0.
    """
    d = (device or "cpu").lower().strip()
    if d == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return 0  # Ultralytics expects GPU index for CUDA
    return "cpu"


def _get_model() -> YOLO:
    """Cache and return a YOLOv8n model instance."""
    if "yolov8n" not in _MODEL_CACHE:
        _MODEL_CACHE["yolov8n"] = YOLO("yolov8n.pt")
    return _MODEL_CACHE["yolov8n"]


def run_detector(image: np.ndarray, device: str) -> List[Detection]:
    """
    Run a pretrained detector on an RGB image.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, 3), dtype uint8, RGB.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    detections : List[Detection]
        Each dict contains:
            - "box": List[int] length 4 [x1, y1, x2, y2]
            - "conf": float in [0, 1]

    Notes
    -----
    This function should return raw detector outputs with minimal filtering.
    Postprocessing happens in postprocess_detections.
    """
    
    model = _get_model()
    ul_device = _normalize_device(device)
    res = model.predict(image, device=ul_device, verbose=False)

    boxes = res[0].boxes.xyxy.cpu().numpy()
    confs = res[0].boxes.conf.cpu().numpy()

    return [
        {"box": [int(x1), int(y1), int(x2), int(y2)], "conf": float(c)}
        for (x1, y1, x2, y2), c in zip(boxes, confs)
    ]


def postprocess_detections(
    detections: List[Detection],
    image_shape: Tuple[int, int, int],
    conf_thresh: float,
    max_detections: int,
) -> List[Detection]:
    """
    Sanitize and filter raw detections.

    Parameters
    ----------
    detections : List[Detection]
        Raw detector output.
    image_shape : (H, W, 3)
        Used to clip bounding boxes to valid pixel coordinates.
    conf_thresh : float
        Minimum confidence to keep.
    max_detections : int
        Keep at most this many detections after filtering.

    Returns
    -------
    filtered : List[Detection]
        Cleaned detections, sorted in descending confidence.
        Boxes clipped to image bounds.
        Degenerate boxes removed.

    Notes
    -----
    This function uses the exclusive box convention.
    Boxes follow the exclusive convention: [x1, y1, x2, y2] where x2 and y2 are exclusive.
    """
    
    H, W = int(image_shape[0]), int(image_shape[1])

    cleaned: List[Detection] = []
    for d in detections:
        conf = float(d.get("conf", 0.0))
        if conf < conf_thresh:
            continue

        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        x1, y1, x2, y2 = box

        # Cast to int and clip to bounds for exclusive slicing.
        # x in [0, W], y in [0, H]
        x1 = max(0, min(int(x1), W))
        y1 = max(0, min(int(y1), H))
        x2 = max(0, min(int(x2), W))
        y2 = max(0, min(int(y2), H))

        # Drop degenerate boxes after clipping
        if x2 <= x1 or y2 <= y1:
            continue

        cleaned.append({"box": [x1, y1, x2, y2], "conf": conf})

    cleaned.sort(key=lambda dd: dd["conf"], reverse=True)
    return cleaned[:max_detections]
