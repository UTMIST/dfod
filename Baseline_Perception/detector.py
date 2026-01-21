from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

Detection = Dict[str, object]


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
    raise NotImplementedError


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
    """
    raise NotImplementedError
