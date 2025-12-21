"""
DFOD Phase 1: Baseline Perception (Team A)

Pipeline:
1) Load image from disk (RGB uint8).
2) Run pretrained detector to produce bounding boxes + confidences.
3) Postprocess detections (threshold, clip, sanity checks).
4) Crop detections from original image.
5) Extract frozen-backbone embeddings for each crop.
6) Validate outputs and return (detections, embeddings).

All heavy logic lives in the module files in this package.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from Baseline_Perception.io import load_image
from Baseline_Perception.detector import run_detector, postprocess_detections
from Baseline_Perception.cropper import crop_detections
from Baseline_Perception.embedder import extract_embeddings
from Baseline_Perception.validation import validate_outputs


Detection = Dict[str, object]


def run_perception(
    image_path: str,
    device: str = "cuda",
    conf_thresh: float = 0.25,
    max_detections: int = 100,
) -> Tuple[List[Detection], np.ndarray]:
    """
    Run DFOD Phase 1 perception on a single image.

    Parameters
    ----------
    image_path : str
        Path to an image on disk.
        Must be readable and convertible to RGB.
    device : str
        "cpu" or "cuda".
    conf_thresh : float
        Confidence threshold applied during postprocessing.
        Must be in [0, 1].
    max_detections : int
        Hard cap on number of detections to keep after postprocessing.

    Returns
    -------
    detections : List[Detection]
        List of dicts with keys:
            - "box": List[int] length 4, [x1, y1, x2, y2] in pixel coords
            - "conf": float in [0, 1]
        Order defines alignment with embeddings.

    embeddings : np.ndarray
        Shape (N, D), dtype float32.
        Each row is L2-normalized (unit norm).
        Row i corresponds to detections[i].
    """
    image = load_image(image_path)

    raw_dets = run_detector(image=image, device=device)

    detections = postprocess_detections(
        detections=raw_dets,
        image_shape=image.shape,
        conf_thresh=conf_thresh,
        max_detections=max_detections,
    )

    crops = crop_detections(image=image, detections=detections)

    embeddings = extract_embeddings(crops=crops, device=device)

    validate_outputs(detections=detections, embeddings=embeddings)

    return detections, embeddings
