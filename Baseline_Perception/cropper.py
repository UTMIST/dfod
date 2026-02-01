from __future__ import annotations

from typing import Dict, List
import numpy as np

Detection = Dict[str, object]


def crop_detections(image: np.ndarray, detections: List[Detection]) -> List[np.ndarray]:
    """
    Crop detected regions from the original image.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, 3), dtype uint8, RGB.
    detections : List[Detection]
        Each dict must contain "box" = [x1, y1, x2, y2].

    Returns
    -------
    crops : List[np.ndarray]
        Length N list of crops.
        Each crop is RGB uint8 with shape (h_i, w_i, 3).

    Notes
    -----
    No resizing or normalization here. Pure cropping only.
    Crop ordering must match detections ordering.
    """
    cropped = []
    for detection in detections:
        region = detection['box']
        x1 = max(0, min(int(region[0]), image.shape[1] - 1))
        y1 = max(0, min(int(region[1]), image.shape[0] - 1))
        x2 = max(0, min(int(region[2]), image.shape[1] - 1))
        y2 = max(0, min(int(region[3]), image.shape[0] - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        cropped.append(image[y1:(y2 + 1), x1:(x2 + 1)])
    return cropped
