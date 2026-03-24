from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


Detection = Dict[str, object]
_MODEL_CACHE: Dict[str, object] = {}


def _require_torch():
    import torch

    return torch


def _require_ultralytics():
    from ultralytics import YOLO

    return YOLO


def _load_fasterrcnn():
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    try:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        return fasterrcnn_resnet50_fpn(weights=weights).eval()
    except Exception:
        return fasterrcnn_resnet50_fpn(pretrained=True).eval()


def _normalize_ultralytics_device(device: str) -> object:
    torch = _require_torch()
    d = (device or "cpu").lower().strip()
    if d == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return 0
    return "cpu"


def _normalize_torch_device(device: str) -> str:
    torch = _require_torch()
    d = (device or "cpu").lower().strip()
    if d == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _get_model(model_name: str) -> Any:
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    if model_name == "yolov8n":
        YOLO = _require_ultralytics()
        model = YOLO("yolov8n.pt")
    elif model_name == "fasterrcnn_resnet50_fpn":
        model = _load_fasterrcnn()
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    _MODEL_CACHE[model_name] = model
    return model


def run_detector(image: np.ndarray, device: str, model_name: str = "yolov8n") -> List[Detection]:
    if model_name != "yolov8n":
        raise ValueError(f"Unsupported detector model '{model_name}' for primary detection")
    model = _get_model(model_name)
    ul_device = _normalize_ultralytics_device(device)
    result = model.predict(image, device=ul_device, verbose=False)
    boxes = result[0].boxes.xyxy.cpu().numpy()
    confs = result[0].boxes.conf.cpu().numpy()
    return [
        {"box": [int(x1), int(y1), int(x2), int(y2)], "conf": float(conf)}
        for (x1, y1, x2, y2), conf in zip(boxes, confs)
    ]


def run_objectness_detector(
    image: np.ndarray,
    device: str,
    max_detections: int = 100,
) -> List[Detection]:
    torch = _require_torch()
    model = _get_model("fasterrcnn_resnet50_fpn")
    torch_device = _normalize_torch_device(device)
    model = model.to(torch_device).eval()

    image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        outputs = model([image_tensor.to(torch_device)])
    boxes = outputs[0]["boxes"].detach().cpu().numpy()
    scores = outputs[0]["scores"].detach().cpu().numpy()
    detections = [
        {"box": [int(x1), int(y1), int(x2), int(y2)], "conf": float(score)}
        for (x1, y1, x2, y2), score in zip(boxes, scores)
    ]
    detections.sort(key=lambda det: float(det["conf"]), reverse=True)
    return detections[:max_detections]


def _box_iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = [int(v) for v in box_a]
    bx1, by1, bx2, by2 = [int(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(ix2 - ix1, 0)
    ih = max(iy2 - iy1, 0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(ax2 - ax1, 0) * max(ay2 - ay1, 0)
    area_b = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    union = max(area_a + area_b - inter, 1)
    return float(inter / union)


def attach_objectness_scores(
    detections: List[Detection],
    objectness_detections: List[Detection],
    iou_threshold: float = 0.3,
) -> List[Detection]:
    enriched: List[Detection] = []
    for det in detections:
        best_objectness = 0.0
        for proposal in objectness_detections:
            iou = _box_iou(list(det["box"]), list(proposal["box"]))
            if iou >= iou_threshold:
                best_objectness = max(best_objectness, float(proposal["conf"]))
        out = dict(det)
        out["objectness"] = float(best_objectness)
        enriched.append(out)
    return enriched


def postprocess_detections(
    detections: List[Detection],
    image_shape: Tuple[int, int, int],
    conf_thresh: float,
    max_detections: int,
) -> List[Detection]:
    H, W = int(image_shape[0]), int(image_shape[1])
    cleaned: List[Detection] = []
    for det in detections:
        conf = float(det.get("conf", 0.0))
        if conf < conf_thresh:
            continue

        box = det.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(x1, W))
        y1 = max(0, min(y1, H))
        x2 = max(0, min(x2, W))
        y2 = max(0, min(y2, H))
        if x2 <= x1 or y2 <= y1:
            continue
        cleaned.append({"box": [x1, y1, x2, y2], "conf": conf})

    cleaned.sort(key=lambda det: float(det["conf"]), reverse=True)
    return cleaned[:max_detections]

