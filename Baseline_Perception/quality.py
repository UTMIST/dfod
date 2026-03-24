from __future__ import annotations

from typing import Dict, List, Tuple


Detection = Dict[str, object]


def _area_score(box: List[int], image_shape: Tuple[int, int, int]) -> float:
    H, W = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = [int(v) for v in box]
    area = max(x2 - x1, 0) * max(y2 - y1, 0)
    image_area = max(H * W, 1)
    ratio = area / image_area
    return float(min(1.0, ratio ** 0.5 * 4.0))


def _edge_score(box: List[int], image_shape: Tuple[int, int, int], margin_px: int = 2) -> float:
    H, W = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = [int(v) for v in box]
    touches = 0
    if x1 <= margin_px:
        touches += 1
    if y1 <= margin_px:
        touches += 1
    if x2 >= W - margin_px:
        touches += 1
    if y2 >= H - margin_px:
        touches += 1
    return float(max(0.0, 1.0 - 0.25 * touches))


def compute_crop_quality(
    detection: Detection,
    image_shape: Tuple[int, int, int],
    config: Dict[str, object],
) -> float:
    quality_cfg = config["support_quality"]
    box = list(detection.get("box", [0, 0, 0, 0]))
    yolo_conf = float(detection.get("conf", 0.0))
    objectness = float(detection.get("objectness", 0.0))
    area_score = _area_score(box, image_shape)
    edge_score = _edge_score(box, image_shape)

    w_yolo = float(quality_cfg.get("yolo_weight", 0.45))
    w_objectness = float(quality_cfg.get("objectness_weight", 0.30))
    w_area = float(quality_cfg.get("area_weight", 0.15))
    w_edge = float(quality_cfg.get("edge_weight", 0.10))
    total = max(w_yolo + w_objectness + w_area + w_edge, 1e-8)
    score = (
        w_yolo * yolo_conf
        + w_objectness * objectness
        + w_area * area_score
        + w_edge * edge_score
    ) / total
    return float(max(0.0, min(1.0, score)))


def score_and_rank_detections(
    detections: List[Detection],
    image_shape: Tuple[int, int, int],
    config: Dict[str, object],
) -> List[Detection]:
    perception_cfg = config["perception"]
    rerank_weight = float(perception_cfg.get("objectness_rerank_weight", 0.35))
    rerank = bool(perception_cfg.get("rerank_by_combined_score", True))
    min_objectness = float(perception_cfg.get("min_objectness", 0.0))

    scored: List[Detection] = []
    for det in detections:
        enriched = dict(det)
        if "objectness" not in enriched:
            enriched["objectness"] = float(enriched.get("conf", 0.0))
        enriched["crop_quality"] = compute_crop_quality(enriched, image_shape, config)
        combined = (1.0 - rerank_weight) * float(enriched.get("conf", 0.0)) + rerank_weight * float(enriched["objectness"])
        enriched["combined_det_score"] = float(combined)
        if float(enriched["objectness"]) < min_objectness:
            continue
        scored.append(enriched)

    if rerank:
        scored.sort(key=lambda det: float(det.get("combined_det_score", det.get("conf", 0.0))), reverse=True)
    return scored

