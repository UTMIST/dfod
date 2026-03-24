from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from dfod_config import normalize_config
from Baseline_Reasoning.serialization import MemoryBundle, create_memory_bundle


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (X / norms).astype(np.float32, copy=False)


def compute_support_centrality(embeddings: np.ndarray) -> np.ndarray:
    X = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
    if X.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    sims = np.clip(X @ X.T, -1.0, 1.0)
    np.fill_diagonal(sims, 1.0)
    centrality = np.mean((sims + 1.0) * 0.5, axis=1)
    return centrality.astype(np.float32, copy=False)


def combine_support_weights(
    embeddings: np.ndarray,
    quality_scores: np.ndarray,
    temperature: float = 0.2,
) -> np.ndarray:
    X = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
    quality = np.asarray(quality_scores, dtype=np.float32).reshape(-1)
    if X.shape[0] != quality.shape[0]:
        raise ValueError("Quality score length must match embedding count")
    if X.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    centrality = compute_support_centrality(X)
    raw = np.maximum(quality, 1e-6) * np.maximum(centrality, 1e-6)
    t = max(float(temperature), 1e-6)
    logits = raw / t
    logits = logits - float(np.max(logits))
    weights = np.exp(logits)
    weights_sum = float(np.sum(weights))
    if weights_sum <= 0.0:
        return np.ones_like(raw, dtype=np.float32) / float(len(raw))
    return (weights / weights_sum).astype(np.float32, copy=False)


def _weighted_mean(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
    denom = max(float(np.sum(w)), 1e-8)
    return (np.sum(X * w, axis=0) / denom).astype(np.float32, copy=False)


def _weighted_variance(X: np.ndarray, weights: np.ndarray, mean: np.ndarray) -> np.ndarray:
    centered = X - mean[None, :]
    w = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
    denom = max(float(np.sum(w)), 1e-8)
    return (np.sum(w * centered * centered, axis=0) / denom).astype(np.float32, copy=False)


def _deterministic_kmeans(
    X: np.ndarray,
    weights: np.ndarray,
    num_clusters: int,
    seed: int,
    min_cluster_size: int,
    max_iters: int = 25,
) -> np.ndarray:
    if num_clusters <= 1 or X.shape[0] < num_clusters:
        return np.zeros(X.shape[0], dtype=np.int32)

    rng = np.random.default_rng(int(seed))
    Xn = _normalize_rows(X)
    centroid_indices = [int(np.argmax(weights))]
    while len(centroid_indices) < num_clusters:
        selected = Xn[centroid_indices]
        sims = Xn @ selected.T
        best_sim = np.max(sims, axis=1)
        penalties = (1.0 - best_sim) + rng.uniform(0.0, 1e-6, size=best_sim.shape[0])
        penalties[np.asarray(centroid_indices, dtype=np.int32)] = -1.0
        centroid_indices.append(int(np.argmax(penalties)))

    centroids = Xn[np.asarray(centroid_indices, dtype=np.int32)].copy()
    assignments = np.zeros(X.shape[0], dtype=np.int32)

    for _ in range(max_iters):
        sims = Xn @ centroids.T
        new_assignments = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_assignments, assignments):
            break
        assignments = new_assignments
        for cluster_idx in range(num_clusters):
            mask = assignments == cluster_idx
            if not np.any(mask):
                continue
            centroid = _weighted_mean(Xn[mask], weights[mask])
            norm = float(np.linalg.norm(centroid))
            if norm < 1e-8:
                continue
            centroids[cluster_idx] = centroid / norm

    counts = np.bincount(assignments, minlength=num_clusters)
    if np.any(counts < min_cluster_size):
        return np.zeros(X.shape[0], dtype=np.int32)
    return assignments.astype(np.int32, copy=False)


def _mode_order(assignments: np.ndarray, weights: np.ndarray, X: np.ndarray) -> Dict[int, int]:
    unique_modes = sorted(int(mode) for mode in np.unique(assignments))
    summaries = []
    for mode in unique_modes:
        mask = assignments == mode
        centroid = _weighted_mean(_normalize_rows(X[mask]), weights[mask])
        summaries.append((mode, -int(np.sum(mask)), -float(np.sum(weights[mask])), float(centroid[0])))
    ordered = [mode for mode, *_ in sorted(summaries, key=lambda item: (item[1], item[2], item[3]))]
    return {old_mode: new_mode for new_mode, old_mode in enumerate(ordered)}


def _remap_modes(assignments: np.ndarray, mapping: Dict[int, int]) -> np.ndarray:
    return np.asarray([mapping[int(mode)] for mode in assignments], dtype=np.int32)


def _build_mode_assignments(
    X: np.ndarray,
    weights: np.ndarray,
    cfg: Dict[str, Any],
) -> np.ndarray:
    memory_cfg = cfg["memory"]
    max_modes = int(memory_cfg["max_prototypes_per_class"])
    cluster_min_supports = int(memory_cfg["cluster_min_supports"])
    min_supports_per_mode = int(memory_cfg["min_supports_per_mode"])
    seed = int(memory_cfg["clustering_seed"])

    if X.shape[0] < cluster_min_supports or max_modes <= 1:
        return np.zeros(X.shape[0], dtype=np.int32)

    feasible_modes = max(1, min(max_modes, X.shape[0] // max(min_supports_per_mode, 1)))
    assignments = _deterministic_kmeans(
        X=X,
        weights=weights,
        num_clusters=feasible_modes,
        seed=seed,
        min_cluster_size=min_supports_per_mode,
    )
    mapping = _mode_order(assignments, weights, X)
    return _remap_modes(assignments, mapping)


def _ensure_bundle(memory: Dict[str, Any]) -> MemoryBundle:
    if isinstance(memory, dict) and "classes" in memory and "version" in memory:
        return memory  # type: ignore[return-value]
    return create_memory_bundle(memory)  # type: ignore[arg-type]


def compute_distributional_prototypes(
    memory: Dict[str, Any],
    alpha: float = 0.3,
    variance_floor: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    bundle = _ensure_bundle(memory)
    means_list: List[np.ndarray] = []
    vars_list: List[np.ndarray] = []
    class_names: List[str] = []
    residuals: List[np.ndarray] = []
    residual_weights: List[np.ndarray] = []

    for class_name, entry in sorted(bundle["classes"].items()):
        X = _normalize_rows(entry["raw_embeddings"])
        weights = np.asarray(entry["weights"], dtype=np.float32)
        mean = _weighted_mean(X, weights)
        var = _weighted_variance(X, weights, mean)
        means_list.append(mean.astype(np.float32, copy=False))
        vars_list.append(var.astype(np.float32, copy=False))
        class_names.append(class_name)
        residuals.append(X - mean[None, :])
        residual_weights.append(weights)

    means = np.stack(means_list, axis=0).astype(np.float32)
    per_class_vars = np.stack(vars_list, axis=0).astype(np.float32)
    pooled_residuals = np.concatenate(residuals, axis=0)
    pooled_weights = np.concatenate(residual_weights, axis=0)
    shared_var = _weighted_variance(pooled_residuals, pooled_weights, np.zeros(means.shape[1], dtype=np.float32))
    variances = alpha * per_class_vars + (1.0 - alpha) * shared_var[None, :]
    variances = np.maximum(variances, variance_floor).astype(np.float32, copy=False)
    return means, variances, class_names


def build_memory_bank(
    memory: Dict[str, Any],
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cfg = normalize_config(config)
    bundle = _ensure_bundle(memory)

    mode_records: List[Dict[str, Any]] = []
    residuals: List[np.ndarray] = []
    residual_weights: List[np.ndarray] = []
    class_names: List[str] = []

    for class_index, class_name in enumerate(sorted(bundle["classes"].keys())):
        entry = bundle["classes"][class_name]
        X = _normalize_rows(entry["raw_embeddings"])
        weights = np.asarray(entry["weights"], dtype=np.float32)
        weights = np.maximum(weights, 1e-8)
        weights = weights / max(float(np.sum(weights)), 1e-8)
        assignments = _build_mode_assignments(X, weights, cfg)
        bundle["classes"][class_name]["mode_assignments"] = assignments
        class_names.append(class_name)

        for mode_id in sorted(np.unique(assignments).tolist()):
            mask = assignments == int(mode_id)
            Xm = X[mask]
            wm = weights[mask]
            mode_mean = _weighted_mean(Xm, wm)
            point_prototype = mode_mean / max(float(np.linalg.norm(mode_mean)), 1e-8)
            mode_var = _weighted_variance(Xm, wm, mode_mean)
            residuals.append(Xm - mode_mean[None, :])
            residual_weights.append(wm)
            mode_records.append({
                "class_index": class_index,
                "class_name": class_name,
                "mode_id": int(mode_id),
                "prototype": point_prototype.astype(np.float32, copy=False),
                "mean": mode_mean.astype(np.float32, copy=False),
                "variance": mode_var.astype(np.float32, copy=False),
                "support_count": int(Xm.shape[0]),
                "weight_sum": float(np.sum(wm)),
            })

    if not mode_records:
        return {
            "bundle": bundle,
            "class_names": [],
            "mode_class_indices": np.zeros((0,), dtype=np.int32),
            "mode_prototypes": np.zeros((0, 0), dtype=np.float32),
            "mode_means": np.zeros((0, 0), dtype=np.float32),
            "mode_variances": np.zeros((0, 0), dtype=np.float32),
            "mode_ids": np.zeros((0,), dtype=np.int32),
        }

    pooled_residuals = np.concatenate(residuals, axis=0)
    pooled_weights = np.concatenate(residual_weights, axis=0)
    shared_var = _weighted_variance(
        pooled_residuals,
        pooled_weights,
        np.zeros(pooled_residuals.shape[1], dtype=np.float32),
    )

    alpha = float(cfg["memory"]["variance_alpha"])
    variance_floor = float(cfg["memory"]["variance_floor"])
    for record in mode_records:
        variance = alpha * record["variance"] + (1.0 - alpha) * shared_var
        record["variance"] = np.maximum(variance, variance_floor).astype(np.float32, copy=False)

    return {
        "bundle": bundle,
        "class_names": class_names,
        "mode_class_indices": np.asarray([record["class_index"] for record in mode_records], dtype=np.int32),
        "mode_prototypes": np.stack([record["prototype"] for record in mode_records], axis=0).astype(np.float32),
        "mode_means": np.stack([record["mean"] for record in mode_records], axis=0).astype(np.float32),
        "mode_variances": np.stack([record["variance"] for record in mode_records], axis=0).astype(np.float32),
        "mode_ids": np.asarray([record["mode_id"] for record in mode_records], dtype=np.int32),
        "mode_class_names": [record["class_name"] for record in mode_records],
        "mode_support_counts": np.asarray([record["support_count"] for record in mode_records], dtype=np.int32),
    }

