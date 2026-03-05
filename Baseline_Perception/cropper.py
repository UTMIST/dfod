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
    Boxes follow the exclusive convention: [x1, y1, x2, y2] where x2 and y2 are exclusive.
    """
    H, W = int(image.shape[0]), int(image.shape[1])

    cropped: List[np.ndarray] = []
    for detection in detections:
        region = detection["box"]
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise ValueError(f"detection['box'] must be a length-4 list [x1,y1,x2,y2], got: {region}")

        x1, y1, x2, y2 = region

        # Cast to ints and clip to valid bounds for exclusive slicing.
        # x in [0, W], y in [0, H]
        x1 = max(0, min(int(x1), W))
        y1 = max(0, min(int(y1), H))
        x2 = max(0, min(int(x2), W))
        y2 = max(0, min(int(y2), H))

        # Drop degenerate boxes after clipping
        if x2 <= x1 or y2 <= y1:
            continue

        # Exclusive slicing; keep channel dimension explicit.
        crop = image[y1:y2, x1:x2, :]
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(f"crop must have shape (h, w, 3), got {crop.shape}")

        cropped.append(crop)

    return cropped
