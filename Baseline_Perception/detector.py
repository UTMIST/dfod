from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch
from ultralytics import YOLO

Detection = Dict[str, object]

_MODEL_CACHE = {}


def _get_model(device: str) -> YOLO:
    """
    Helper function to cache and get YOLO model

    Args:
        device (str): CPU or GPU

    Returns:
        YOLO: YOLO model object
    """
    
    # normalize device
    device = device.lower()

    if device == "cpu":
        return "cpu"

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return "cuda:0"

    if device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return device
    
    # cache/retrieve model
    if device not in _MODEL_CACHE:
        model = YOLO("yolov8n.pt")
        model.to(device)
        _MODEL_CACHE[device] = model
        
    return _MODEL_CACHE[device]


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
    
    model = _get_model(device)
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
        x1, y1, x2, y2 = detection["box"]
        
        # remove degenerate boxes
        if x2 <= x1 or y2 <= y1:
            detection["conf"] = 0 # remove by setting conf to 0 since directly removing causes indexing issues
            continue
                
        # clip bounding boxes to valid pixel coordinates
        detection["box"] = [max(0, int(x1)), max(0, int(y1)), min(image_shape[1], int(x2)), min(image_shape[0], int(y2))]
    
    
    # remove detections under conf_thresh and also by lowest confidence to keep at most max_detections detections
    detections.sort(key=lambda d: d["conf"], reverse=True)
    
    while len(detections) > max_detections or detections[-1] < conf_thresh:
        detections.pop()
        
        
    return detections