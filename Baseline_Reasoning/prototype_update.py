from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np

from dfod_config import normalize_config
from Baseline_Reasoning.calibration import resolve_update_thresholds
from Baseline_Reasoning.serialization import MemoryBundle, create_memory_bundle


AcceptedUpdate = Dict[str, Any]


def _ensure_bundle(memory: Dict[str, Any]) -> MemoryBundle:
    if isinstance(memory, dict) and "classes" in memory and "version" in memory:
        return memory  # type: ignore[return-value]
    return create_memory_bundle(memory)  # type: ignore[arg-type]


def compute_dynamic_update_thresholds(
    decisions: List[Dict[str, object]],
    config: Dict[str, object] | None = None,
    calibration: Dict[str, object] | None = None,
) -> tuple[float, float]:
    cfg = normalize_config(config)
    update_cfg = cfg["updates"]

    known_scores = []
    known_margins = []
    base_score_threshold, base_margin_threshold = resolve_update_thresholds(config=cfg, calibration=calibration)

    for decision in decisions:
        if bool(decision.get("unknown", True)):
            continue
        score = float(decision.get("similarity", float("-inf")))
        margin = float(decision.get("margin", float("-inf")))
        known_scores.append(score)
        if np.isfinite(margin):
            known_margins.append(margin)
        base_score_threshold = max(base_score_threshold, float(decision.get("applied_score_threshold", base_score_threshold)))
        base_margin_threshold = max(base_margin_threshold, float(decision.get("applied_margin_threshold", base_margin_threshold)))

    min_decisions = int(update_cfg.get("dynamic_threshold_min_decisions", 5))
    if len(known_scores) < min_decisions:
        return base_score_threshold, base_margin_threshold

    score_percentile = float(update_cfg.get("update_percentile", 90.0))
    margin_percentile = float(update_cfg.get("margin_percentile", 75.0))
    dynamic_score = max(base_score_threshold, float(np.percentile(np.asarray(known_scores, dtype=np.float32), score_percentile)))

    if known_margins:
        dynamic_margin = max(base_margin_threshold, float(np.percentile(np.asarray(known_margins, dtype=np.float32), margin_percentile)))
    else:
        dynamic_margin = base_margin_threshold

    return dynamic_score, dynamic_margin


def select_pseudo_updates(
    detections: List[Dict[str, object]],
    embeddings: np.ndarray,
    decisions: List[Dict[str, object]],
    config: Dict[str, object] | None = None,
    calibration: Dict[str, object] | None = None,
) -> List[AcceptedUpdate]:
    cfg = normalize_config(config)
    update_cfg = cfg["updates"]

    E = np.asarray(embeddings, dtype=np.float32)
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape={E.shape}")
    if len(detections) != E.shape[0] or len(decisions) != E.shape[0]:
        raise ValueError("detections, embeddings, and decisions must have matching lengths")

    score_threshold, margin_threshold = compute_dynamic_update_thresholds(
        decisions,
        cfg,
        calibration=calibration,
    )
    det_conf_threshold = float(update_cfg.get("det_conf_threshold", 0.70))
    objectness_threshold = float(update_cfg.get("objectness_threshold", 0.20))
    quality_threshold = float(update_cfg.get("quality_threshold", 0.20))
    max_updates_per_image = int(update_cfg.get("max_updates_per_image", 3))

    accepted: List[AcceptedUpdate] = []
    seen_classes = set()
    for det, emb, decision in zip(detections, E, decisions):
        if bool(decision.get("unknown", True)):
            continue
        label = str(decision.get("label", "unknown"))
        if label == "unknown" or label in seen_classes:
            continue

        score = float(decision.get("similarity", float("-inf")))
        margin = float(decision.get("margin", float("-inf")))
        det_conf = float(det.get("conf", 0.0))
        objectness = float(det.get("objectness", 0.0))
        crop_quality = float(det.get("crop_quality", det_conf))

        if score < score_threshold:
            continue
        if margin < margin_threshold:
            continue
        if det_conf < det_conf_threshold:
            continue
        if objectness < objectness_threshold:
            continue
        if crop_quality < quality_threshold:
            continue

        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm < 1e-8:
            continue
        vec = vec / norm

        crop_ref = {
            "image_path": det.get("source_image_path", ""),
            "box": list(det.get("box", [])),
            "origin": "pseudo_update",
            "label": label,
        }

        accepted.append({
            "label": label,
            "embedding": vec.astype(np.float32, copy=False),
            "score": score,
            "margin": margin,
            "det_conf": det_conf,
            "objectness": objectness,
            "crop_quality": crop_quality,
            "crop_ref": json.dumps(crop_ref, sort_keys=True),
        })
        seen_classes.add(label)

    accepted.sort(key=lambda item: (item["score"], item["margin"]), reverse=True)
    return accepted[:max_updates_per_image]


def apply_memory_updates(
    memory: Dict[str, Any],
    accepted_updates: List[AcceptedUpdate],
    config: Dict[str, object] | None = None,
) -> MemoryBundle:
    cfg = normalize_config(config)
    bundle = _ensure_bundle(memory)
    if not accepted_updates:
        return bundle

    update_cfg = cfg["updates"]
    max_memory_per_class = int(update_cfg.get("max_memory_per_class", 20))
    keep_policy = str(update_cfg.get("memory_keep_policy", "recent")).strip().lower()
    if keep_policy not in {"recent", "first"}:
        raise ValueError(f"Unsupported memory_keep_policy: {keep_policy}")

    for update in accepted_updates:
        label = str(update["label"])
        embedding = np.asarray(update["embedding"], dtype=np.float32).reshape(1, -1)
        weight = np.asarray([max(float(update.get("crop_quality", 1.0)), 1e-6)], dtype=np.float32)
        quality = np.asarray([max(float(update.get("crop_quality", 1.0)), 1e-6)], dtype=np.float32)
        crop_ref = [str(update.get("crop_ref", ""))]
        mode_assignments = np.asarray([0], dtype=np.int32)

        if label not in bundle["classes"]:
            bundle["classes"][label] = {
                "raw_embeddings": embedding,
                "weights": weight,
                "qualities": quality,
                "crop_refs": crop_ref,
                "mode_assignments": mode_assignments,
                "metadata": {"created_from_updates": True},
            }
            continue

        entry = bundle["classes"][label]
        entry["raw_embeddings"] = np.vstack([entry["raw_embeddings"], embedding]).astype(np.float32)
        entry["weights"] = np.concatenate([entry["weights"], weight]).astype(np.float32)
        entry["qualities"] = np.concatenate([entry["qualities"], quality]).astype(np.float32)
        entry["crop_refs"] = list(entry["crop_refs"]) + crop_ref
        entry["mode_assignments"] = np.concatenate([entry["mode_assignments"], mode_assignments]).astype(np.int32)

        if entry["raw_embeddings"].shape[0] > max_memory_per_class:
            if keep_policy == "recent":
                sl = slice(-max_memory_per_class, None)
            else:
                sl = slice(0, max_memory_per_class)
            entry["raw_embeddings"] = entry["raw_embeddings"][sl].astype(np.float32)
            entry["weights"] = entry["weights"][sl].astype(np.float32)
            entry["qualities"] = entry["qualities"][sl].astype(np.float32)
            entry["crop_refs"] = list(entry["crop_refs"][sl])
            entry["mode_assignments"] = entry["mode_assignments"][sl].astype(np.int32)

        norms = np.linalg.norm(entry["raw_embeddings"], axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        entry["raw_embeddings"] = (entry["raw_embeddings"] / norms).astype(np.float32, copy=False)

    return bundle
