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
        cropped.append(image[region[0]:(region[2] + 1), region[1]:(region[3] + 1)])
    return cropped
