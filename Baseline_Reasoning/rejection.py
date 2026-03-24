from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from dfod_config import normalize_config


def resolve_rejection_thresholds(
    config: Dict[str, Any] | None = None,
    calibration: Dict[str, Any] | None = None,
) -> tuple[float, float]:
    cfg = normalize_config(config)
    reasoning_cfg = cfg["reasoning"]
    score_threshold = float(reasoning_cfg.get("score_threshold", float("-inf")))
    margin_threshold = float(reasoning_cfg.get("margin_threshold", 0.0))

    if calibration:
        score_threshold = float(calibration.get("score_threshold", score_threshold))
        margin_threshold = float(calibration.get("margin_threshold", margin_threshold))

    return score_threshold, margin_threshold


def apply_unknown_rejection(
    scores: np.ndarray,
    class_names: List[str],
    config: Dict[str, Any] | None = None,
    calibration: Dict[str, Any] | None = None,
    diagnostics: Dict[str, Any] | None = None,
) -> List[Dict[str, object]]:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D score matrix, got shape={scores.shape}")

    score_threshold, margin_threshold = resolve_rejection_thresholds(config=config, calibration=calibration)
    decisions: List[Dict[str, object]] = []

    N, C = scores.shape
    if N == 0:
        return []
    if C == 0:
        return [{
            "label": "unknown",
            "similarity": 0.0,
            "unknown": True,
            "top1_idx": -1,
            "top2_idx": -1,
            "top2_similarity": float("-inf"),
            "margin": float("-inf"),
            "rejection_reason": "empty_memory",
            "applied_score_threshold": score_threshold,
            "applied_margin_threshold": margin_threshold,
        } for _ in range(N)]

    if len(class_names) != C:
        raise ValueError(f"Expected {C} class names, got {len(class_names)}")

    for row in scores:
        order = np.argsort(row)
        top1_idx = int(order[-1])
        top1_score = float(row[top1_idx])
        if C == 1:
            top2_idx = -1
            top2_score = float("-inf")
        else:
            top2_idx = int(order[-2])
            top2_score = float(row[top2_idx])
        margin = top1_score - top2_score if np.isfinite(top2_score) else float("inf")

        is_unknown = False
        reason = "accepted"
        if top1_score < score_threshold:
            is_unknown = True
            reason = "score_threshold"
        elif margin < margin_threshold:
            is_unknown = True
            reason = "margin_threshold"

        decision = {
            "label": "unknown" if is_unknown else class_names[top1_idx],
            "similarity": top1_score,
            "unknown": is_unknown,
            "top1_idx": top1_idx,
            "top2_idx": top2_idx,
            "top2_similarity": top2_score,
            "margin": margin,
            "rejection_reason": reason,
            "applied_score_threshold": score_threshold,
            "applied_margin_threshold": margin_threshold,
        }
        if diagnostics:
            decision.update(diagnostics)
        decisions.append(decision)

    return decisions

