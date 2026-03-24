from __future__ import annotations

from typing import Any, Dict, Iterable

import numpy as np


def _ensure_2d(X: np.ndarray, name: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape={X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains NaN or inf")
    return X


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (X / norms).astype(np.float32, copy=False)


def cosine_score_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    E = _normalize_rows(_ensure_2d(embeddings, "embeddings"))
    P = _normalize_rows(_ensure_2d(prototypes, "prototypes"))
    if E.shape[1] != P.shape[1]:
        raise ValueError(f"Dim mismatch: embeddings D={E.shape[1]}, prototypes D={P.shape[1]}")
    return (E @ P.T).astype(np.float32, copy=False)


def mahalanobis_score_matrix(
    embeddings: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    E = _ensure_2d(embeddings, "embeddings")
    M = _ensure_2d(means, "means")
    V = _ensure_2d(variances, "variances")
    if E.shape[1] != M.shape[1]:
        raise ValueError(f"Dim mismatch: embeddings D={E.shape[1]}, means D={M.shape[1]}")
    if M.shape != V.shape:
        raise ValueError(f"Shape mismatch: means {M.shape} vs variances {V.shape}")
    if np.any(V <= 0.0):
        raise ValueError("variances must be positive")
    if E.shape[0] == 0 or M.shape[0] == 0:
        return np.zeros((E.shape[0], M.shape[0]), dtype=np.float32)
    diff = E[:, None, :] - M[None, :, :]
    quadratic = np.sum((diff * diff) / V[None, :, :], axis=2)
    log_det = np.sum(np.log(V[None, :, :]), axis=2)
    scores = -0.5 * (quadratic + log_det)
    return scores.astype(np.float32, copy=False)


def euclidean_distance_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    t = max(float(temperature), 1e-8)
    scores = euclidean_score_matrix(embeddings, prototypes)
    return (-scores / t).astype(np.float32, copy=False)


def euclidean_score_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    E = _ensure_2d(embeddings, "embeddings")
    P = _ensure_2d(prototypes, "prototypes")
    if E.shape[1] != P.shape[1]:
        raise ValueError(f"Dim mismatch: embeddings D={E.shape[1]}, prototypes D={P.shape[1]}")
    diff = E[:, None, :] - P[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    return (-dists).astype(np.float32, copy=False)


def manhattan_distance_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    t = max(float(temperature), 1e-8)
    scores = manhattan_score_matrix(embeddings, prototypes)
    return (-scores / t).astype(np.float32, copy=False)


def manhattan_score_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    E = _ensure_2d(embeddings, "embeddings")
    P = _ensure_2d(prototypes, "prototypes")
    if E.shape[1] != P.shape[1]:
        raise ValueError(f"Dim mismatch: embeddings D={E.shape[1]}, prototypes D={P.shape[1]}")
    dists = np.sum(np.abs(E[:, None, :] - P[None, :, :]), axis=2)
    return (-dists).astype(np.float32, copy=False)


def collapse_mode_scores(
    mode_scores: np.ndarray,
    mode_class_indices: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    mode_scores = _ensure_2d(mode_scores, "mode_scores")
    mode_class_indices = np.asarray(mode_class_indices, dtype=np.int32).reshape(-1)
    if mode_scores.shape[1] != mode_class_indices.shape[0]:
        raise ValueError("Mode score column count must match mode_class_indices length")

    N = mode_scores.shape[0]
    class_scores = np.full((N, num_classes), -np.inf, dtype=np.float32)
    best_mode_indices = np.full((N, num_classes), -1, dtype=np.int32)
    for mode_index, class_index in enumerate(mode_class_indices.tolist()):
        better = mode_scores[:, mode_index] > class_scores[:, class_index]
        class_scores[better, class_index] = mode_scores[better, mode_index]
        best_mode_indices[better, class_index] = int(mode_index)
    return class_scores.astype(np.float32, copy=False), best_mode_indices


def compute_metric_score_details(
    embeddings: np.ndarray,
    memory_bank: Dict[str, Any],
    metrics: Iterable[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    metrics = [str(metric).strip().lower() for metric in metrics]
    details: Dict[str, Dict[str, np.ndarray]] = {}
    num_classes = len(memory_bank["class_names"])

    for metric in metrics:
        if metric == "mahalanobis":
            mode_scores = mahalanobis_score_matrix(
                embeddings=embeddings,
                means=memory_bank["mode_means"],
                variances=memory_bank["mode_variances"],
            )
        elif metric == "cosine":
            mode_scores = cosine_score_matrix(
                embeddings=embeddings,
                prototypes=memory_bank["mode_prototypes"],
            )
        elif metric == "euclidean":
            mode_scores = euclidean_score_matrix(
                embeddings=embeddings,
                prototypes=memory_bank["mode_prototypes"],
            )
        elif metric == "manhattan":
            mode_scores = manhattan_score_matrix(
                embeddings=embeddings,
                prototypes=memory_bank["mode_prototypes"],
            )
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        class_scores, best_mode_indices = collapse_mode_scores(
            mode_scores=mode_scores,
            mode_class_indices=memory_bank["mode_class_indices"],
            num_classes=num_classes,
        )
        details[metric] = {
            "mode_scores": mode_scores.astype(np.float32, copy=False),
            "class_scores": class_scores.astype(np.float32, copy=False),
            "best_mode_indices": best_mode_indices.astype(np.int32, copy=False),
        }

    return details


def _softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    if scores.size == 0:
        return np.zeros_like(scores, dtype=np.float32)
    t = max(float(temperature), 1e-8)
    shifted = scores / t
    shifted = shifted - np.max(shifted, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    denom = np.maximum(np.sum(exp_scores, axis=1, keepdims=True), 1e-8)
    return (exp_scores / denom).astype(np.float32, copy=False)


def fuse_metric_probabilities(
    metric_details: Dict[str, Dict[str, np.ndarray]],
    metric_weights: Dict[str, float],
    temperature: float = 1.0,
) -> np.ndarray:
    if not metric_details:
        return np.zeros((0, 0), dtype=np.float32)

    fused = None
    total_weight = 0.0
    for metric, detail in metric_details.items():
        weight = float(metric_weights.get(metric, 1.0))
        if weight <= 0.0:
            continue
        probs = _softmax(detail["class_scores"], temperature=temperature)
        fused = probs * weight if fused is None else fused + probs * weight
        total_weight += weight

    if fused is None or total_weight <= 0.0:
        first = next(iter(metric_details.values()))
        fused = _softmax(first["class_scores"], temperature=temperature)
    else:
        fused = fused / total_weight

    return np.log(np.maximum(fused, 1e-8)).astype(np.float32, copy=False)

