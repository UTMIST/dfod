from __future__ import annotations

from typing import Dict, List

import numpy as np


Detection = Dict[str, object]


def crop_box(image: np.ndarray, box: List[int] | tuple[int, int, int, int]) -> np.ndarray:
    H, W = int(image.shape[0]), int(image.shape[1])
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, W))
    y1 = max(0, min(y1, H))
    x2 = max(0, min(x2, W))
    y2 = max(0, min(y2, H))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate crop box: {box}")
    crop = image[y1:y2, x1:x2, :]
    if crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError(f"crop must have shape (h, w, 3), got {crop.shape}")
    return crop


def crop_detections(image: np.ndarray, detections: List[Detection]) -> List[np.ndarray]:
    crops: List[np.ndarray] = []
    for detection in detections:
        box = detection.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"detection['box'] must be a length-4 list, got: {box}")
        crops.append(crop_box(image=image, box=box))
    return crops

