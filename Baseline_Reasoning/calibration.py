from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from dfod_config import normalize_config


CalibrationArtifact = Dict[str, Any]


def _candidate_thresholds(values: Sequence[float]) -> List[float]:
    finite_values = []
    for value in values:
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            finite_values.append(numeric)
    finite = sorted(set(finite_values))
    if not finite:
        return [float("-inf"), float("inf")]
    eps = 1e-6
    return [finite[0] - eps] + finite + [finite[-1] + eps]


def _record_accepts(record: Dict[str, Any], score_threshold: float, margin_threshold: float) -> bool:
    score = record.get("top_pred_score")
    margin = record.get("top_pred_margin")
    if score is None or margin is None:
        return False
    return float(score) >= float(score_threshold) and float(margin) >= float(margin_threshold)


def _search_rejection_thresholds(
    records: Sequence[Dict[str, Any]],
    known_floor: float,
) -> Dict[str, float]:
    score_candidates = _candidate_thresholds([record.get("top_pred_score") for record in records])
    margin_candidates = _candidate_thresholds([record.get("top_pred_margin") for record in records])
    known_total = sum(1 for record in records if record.get("eval_split") == "known")
    unknown_total = sum(1 for record in records if record.get("eval_split") == "unknown")

    best: tuple[float, float, float, float, float] | None = None
    fallback: tuple[float, float, float, float, float] | None = None

    for score_threshold in score_candidates:
        for margin_threshold in margin_candidates:
            correct_known = 0
            rejected_unknown = 0

            for record in records:
                accepted = _record_accepts(record, score_threshold, margin_threshold)
                if record.get("eval_split") == "known":
                    if accepted and str(record.get("top_pred_label", "")) == str(record.get("expected_label", "")):
                        correct_known += 1
                elif not accepted:
                    rejected_unknown += 1

            known_rate = float(correct_known) / float(known_total) if known_total else 0.0
            unknown_rate = float(rejected_unknown) / float(unknown_total) if unknown_total else 0.0
            overall = float(correct_known + rejected_unknown) / float(len(records) or 1)
            candidate = (overall, unknown_rate, known_rate, float(score_threshold), float(margin_threshold))

            if fallback is None or candidate > fallback:
                fallback = candidate
            if known_rate >= known_floor and (best is None or candidate > best):
                best = candidate

    chosen = best or fallback
    if chosen is None:
        return {
            "score_threshold": float("-inf"),
            "margin_threshold": 0.0,
            "known_rate": 0.0,
            "unknown_rejection_rate": 0.0,
            "overall_score": 0.0,
        }

    overall, unknown_rate, known_rate, score_threshold, margin_threshold = chosen
    return {
        "score_threshold": score_threshold,
        "margin_threshold": margin_threshold,
        "known_rate": known_rate,
        "unknown_rejection_rate": unknown_rate,
        "overall_score": overall,
    }


def _search_update_thresholds(
    records: Sequence[Dict[str, Any]],
    precision_floor: float,
    min_score_threshold: float,
    min_margin_threshold: float,
) -> Dict[str, float]:
    detectable = [
        record
        for record in records
        if record.get("top_pred_score") is not None and record.get("top_pred_margin") is not None
    ]
    score_candidates = [value for value in _candidate_thresholds([record.get("top_pred_score") for record in detectable]) if value >= min_score_threshold]
    margin_candidates = [value for value in _candidate_thresholds([record.get("top_pred_margin") for record in detectable]) if value >= min_margin_threshold]
    positives = [
        record for record in detectable
        if record.get("eval_split") == "known"
        and str(record.get("top_pred_label", "")) == str(record.get("expected_label", ""))
    ]
    total_positives = len(positives)

    best: tuple[float, float, int, float, float] | None = None
    fallback: tuple[float, float, int, float, float] | None = None

    for score_threshold in score_candidates:
        for margin_threshold in margin_candidates:
            accepted = [record for record in detectable if _record_accepts(record, score_threshold, margin_threshold)]
            if not accepted:
                continue
            true_positives = sum(
                1 for record in accepted
                if record.get("eval_split") == "known"
                and str(record.get("top_pred_label", "")) == str(record.get("expected_label", ""))
            )
            precision = float(true_positives) / float(len(accepted))
            recall = float(true_positives) / float(total_positives or 1)
            candidate = (precision, recall, len(accepted), float(score_threshold), float(margin_threshold))
            if fallback is None or candidate > fallback:
                fallback = candidate
            if precision >= precision_floor:
                shaped = (recall, precision, len(accepted), float(score_threshold), float(margin_threshold))
                if best is None or shaped > best:
                    best = shaped

    if best is not None:
        recall, precision, accepted_count, score_threshold, margin_threshold = best
        return {
            "update_score_threshold": score_threshold,
            "update_margin_threshold": margin_threshold,
            "update_precision": precision,
            "update_recall": recall,
            "update_accepted_count": accepted_count,
        }

    if fallback is None:
        return {
            "update_score_threshold": min_score_threshold,
            "update_margin_threshold": min_margin_threshold,
            "update_precision": 0.0,
            "update_recall": 0.0,
            "update_accepted_count": 0,
        }

    precision, recall, accepted_count, score_threshold, margin_threshold = fallback
    return {
        "update_score_threshold": score_threshold,
        "update_margin_threshold": margin_threshold,
        "update_precision": precision,
        "update_recall": recall,
        "update_accepted_count": accepted_count,
    }


def build_calibration_artifact(
    scores: np.ndarray,
    labels: Iterable[str],
    class_names: List[str],
    config: Dict[str, Any] | None = None,
) -> CalibrationArtifact:
    cfg = normalize_config(config)
    labels = list(labels)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D, got shape={scores.shape}")
    if scores.shape[0] != len(labels):
        raise ValueError("Number of labels must match number of score rows")

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    true_scores = []
    true_margins = []

    for row, label in zip(scores, labels):
        if label not in class_to_idx:
            continue
        idx = class_to_idx[label]
        true_score = float(row[idx])
        if row.shape[0] > 1:
            alt = np.delete(row, idx)
            alt_best = float(np.max(alt))
        else:
            alt_best = float("-inf")
        true_scores.append(true_score)
        true_margins.append(true_score - alt_best if np.isfinite(alt_best) else float("inf"))

    if not true_scores:
        raise ValueError("Calibration requires at least one labeled score")

    cal_cfg = cfg["calibration"]
    score_threshold = float(np.quantile(np.asarray(true_scores, dtype=np.float32), cal_cfg["known_score_quantile"]))
    finite_margins = np.asarray([margin for margin in true_margins if np.isfinite(margin)], dtype=np.float32)
    if finite_margins.size == 0:
        margin_threshold = 0.0
    else:
        margin_threshold = float(np.quantile(finite_margins, cal_cfg["known_margin_quantile"]))

    return {
        "score_threshold": score_threshold,
        "margin_threshold": margin_threshold,
        "class_names": list(class_names),
        "num_examples": len(true_scores),
    }


def build_openworld_calibration_artifact(
    records: Sequence[Dict[str, Any]],
    config: Dict[str, Any] | None = None,
) -> CalibrationArtifact:
    cfg = normalize_config(config)
    cal_cfg = cfg["calibration"]
    rejection = _search_rejection_thresholds(
        records=records,
        known_floor=float(cal_cfg.get("rejection_known_floor", 0.80)),
    )
    update = _search_update_thresholds(
        records=records,
        precision_floor=float(cal_cfg.get("update_precision_floor", 0.98)),
        min_score_threshold=float(rejection["score_threshold"]),
        min_margin_threshold=float(rejection["margin_threshold"]),
    )
    return {
        "score_threshold": float(rejection["score_threshold"]),
        "margin_threshold": float(rejection["margin_threshold"]),
        "update_score_threshold": float(update["update_score_threshold"]),
        "update_margin_threshold": float(update["update_margin_threshold"]),
        "known_rate": float(rejection["known_rate"]),
        "unknown_rejection_rate": float(rejection["unknown_rejection_rate"]),
        "overall_score": float(rejection["overall_score"]),
        "update_precision": float(update["update_precision"]),
        "update_recall": float(update["update_recall"]),
        "update_accepted_count": int(update["update_accepted_count"]),
        "num_records": len(records),
        "num_known": sum(1 for record in records if record.get("eval_split") == "known"),
        "num_unknown": sum(1 for record in records if record.get("eval_split") == "unknown"),
    }


def save_calibration(artifact: CalibrationArtifact, path: str) -> None:
    payload = np.array(json.dumps(dict(artifact), sort_keys=True), dtype=str)
    np.savez_compressed(path, calibration_json=payload)


def load_calibration(path: str) -> CalibrationArtifact:
    data = np.load(path, allow_pickle=False)
    if "calibration_json" not in data.files:
        raise ValueError("Invalid calibration file")
    return dict(json.loads(str(np.asarray(data["calibration_json"]).item())))


def resolve_calibration(
    config: Dict[str, Any] | None = None,
    memory_bundle: Dict[str, Any] | None = None,
) -> CalibrationArtifact | None:
    cfg = normalize_config(config)
    cal_cfg = cfg["calibration"]
    if cal_cfg.get("enabled") and cal_cfg.get("calibration_path"):
        return load_calibration(str(cal_cfg["calibration_path"]))
    if memory_bundle:
        calibration = dict(memory_bundle.get("calibration", {}))
        if calibration:
            return calibration
    return None


def resolve_update_thresholds(
    config: Dict[str, Any] | None = None,
    calibration: Dict[str, Any] | None = None,
) -> tuple[float, float]:
    cfg = normalize_config(config)
    update_cfg = cfg["updates"]
    score_threshold = float(update_cfg.get("score_threshold_min", float("-inf")))
    margin_threshold = float(update_cfg.get("margin_threshold_min", 0.0))

    if calibration:
        score_threshold = max(score_threshold, float(calibration.get("update_score_threshold", calibration.get("score_threshold", score_threshold))))
        margin_threshold = max(margin_threshold, float(calibration.get("update_margin_threshold", calibration.get("margin_threshold", margin_threshold))))

    return score_threshold, margin_threshold
