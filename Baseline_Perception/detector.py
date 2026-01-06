from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from ultralytics import YOLO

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
    
    model = YOLO("yolov8n.pt") 
    res = model.predict(image, device=device) 
    
    boxes = res[0].boxes.xyxy.cpu().numpy() 
    confs = res[0].boxes.conf.cpu().numpy()
    
    return [{"box": [int(x1), int(y1), int(x2), int(y2)], "conf": float(c)}
    for (x1, y1, x2, y2), c in zip(boxes, confs)]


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
    
    for detection in detections:
        # remove detections under confidence threshold
        if detection["conf"] < conf_thresh:
            detections.remove(detection)
            continue
        
        # clip bounding boxes to valid pixel coordinates, assumes x1 < x2, y1 < y2
        x1, y1, x2, y2 = detection["box"]
        detection["box"] = [max(0, x1), max(0, y1), min(image_shape[1], x2), min(image_shape[0], y2)]
    
    # remove detections by lowest confidence to keep at most max_detections detections
    detections_sorted = sorted(detections, key=lambda d: d["conf"], reverse=True)
    while len(detections_sorted) > max_detections:
        detections_sorted.pop()
        
    return detections_sorted