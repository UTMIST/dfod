from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


AcceptedUpdate = Tuple[str, np.ndarray]


def compute_dynamic_update_thresholds(
    decisions: List[Dict[str, object]],
    config: Dict[str, object],
) -> Tuple[float, float]:
    """
    Compute dynamic update thresholds from the current batch.

    Only use detections already classified as known.

    Returns
    -------
    tau_update_dynamic : float
    margin_update_dynamic : float
    """
    tau_update_min = float(config.get("tau_update_min", 0.75))
    margin_update_min = float(config.get("margin_update_min", 0.15))
    update_percentile = float(config.get("update_percentile", 90))
    margin_percentile = float(config.get("margin_percentile", 75))

    top1_sims = []
    margins = []

    for d in decisions:
        if bool(d.get("unknown", True)):
            continue

        top1 = float(d.get("similarity", 0.0))
        top2 = float(d.get("top2_similarity", -1.0))

        top1_sims.append(top1)

        if top2 >= 0.0:
            margins.append(top1 - top2)

    if len(top1_sims) == 0:
        return tau_update_min, margin_update_min

    tau_dynamic = max(
        tau_update_min,
        float(np.percentile(np.asarray(top1_sims, dtype=np.float32), update_percentile))
    )

    if len(margins) == 0:
        margin_dynamic = margin_update_min
    else:
        margin_dynamic = max(
            margin_update_min,
            float(np.percentile(np.asarray(margins, dtype=np.float32), margin_percentile))
        )

    return tau_dynamic, margin_dynamic


def select_pseudo_updates(
    detections: List[Dict[str, object]],
    embeddings: np.ndarray,
    decisions: List[Dict[str, object]],
    config: Dict[str, object],
) -> List[AcceptedUpdate]:
    """
    Select pseudo-labeled embeddings to add into memory.

    Rules:
    - must already be classified as known
    - top1 similarity >= dynamic tau_update
    - top1-top2 >= dynamic margin_update
    - detector confidence >= det_conf_update
    - at most one accepted update per class per image
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape={embeddings.shape}")
    if len(detections) != embeddings.shape[0]:
        raise ValueError(f"Mismatch: {len(detections)} detections vs {embeddings.shape[0]} embeddings")
    if len(decisions) != embeddings.shape[0]:
        raise ValueError(f"Mismatch: {len(decisions)} decisions vs {embeddings.shape[0]} embeddings")

    det_conf_update = float(config.get("det_conf_update", 0.70))
    max_updates_per_image = int(config.get("max_updates_per_image", 3))

    tau_update_dynamic, margin_update_dynamic = compute_dynamic_update_thresholds(
        decisions=decisions,
        config=config,
    )

    print(
        f"Dynamic update thresholds -> tau: {tau_update_dynamic:.4f}, "
        f"margin: {margin_update_dynamic:.4f}"
    )

    accepted_with_scores = []
    seen_classes = set()

    for det, emb, dec in zip(detections, embeddings, decisions):
        if bool(dec.get("unknown", True)):
            continue

        label = dec.get("label", None)
        if label is None or str(label) == "unknown":
            continue

        label = str(label)

        top1 = float(dec.get("similarity", 0.0))
        top2 = float(dec.get("top2_similarity", -1.0))
        gap = top1 - top2 if top2 >= 0.0 else float("inf")
        det_conf = float(det.get("conf", 0.0))

        if top1 < tau_update_dynamic:
            continue
        if gap < margin_update_dynamic:
            continue
        if det_conf < det_conf_update:
            continue

        # Guard rail: at most one update per class per image
        if label in seen_classes:
            continue

        vec = np.asarray(emb, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm < 1e-8:
            continue
        vec = vec / norm

        accepted_with_scores.append((top1, (label, vec.astype(np.float32, copy=False))))
        seen_classes.add(label)

    accepted_with_scores.sort(key=lambda x: x[0], reverse=True)
    accepted = [pair for _, pair in accepted_with_scores[:max_updates_per_image]]

    return accepted


def apply_memory_updates(
    memory: Dict[str, np.ndarray],
    accepted_updates: List[AcceptedUpdate],
    config: Dict[str, object],
) -> Dict[str, np.ndarray]:
    """
    Add accepted pseudo-labeled embeddings to memory and cap class memory size.
    """
    max_memory_per_class = int(config.get("max_memory_per_class", 20))
    memory_keep_policy = str(config.get("memory_keep_policy", "recent")).lower().strip()

    if memory_keep_policy not in {"recent", "first"}:
        raise ValueError(f"Unsupported memory_keep_policy: {memory_keep_policy}")

    updated_memory = {
        cls: np.asarray(X, dtype=np.float32).copy()
        for cls, X in memory.items()
    }

    for label, emb in accepted_updates:
        vec = np.asarray(emb, dtype=np.float32).reshape(1, -1)

        if label not in updated_memory:
            updated_memory[label] = vec
        else:
            updated_memory[label] = np.vstack([updated_memory[label], vec]).astype(np.float32)

        X = updated_memory[label]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        X = X / norms

        if X.shape[0] > max_memory_per_class:
            if memory_keep_policy == "recent":
                X = X[-max_memory_per_class:]
            else:
                X = X[:max_memory_per_class]

        updated_memory[label] = X.astype(np.float32, copy=False)

    return updated_memory
