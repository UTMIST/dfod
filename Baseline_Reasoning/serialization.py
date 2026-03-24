from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np


MemoryBundle = Dict[str, Any]


def _normalize_embeddings(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape={X.shape}")
    if X.shape[0] == 0:
        raise ValueError("Embedding matrix cannot be empty")
    if not np.all(np.isfinite(X)):
        raise ValueError("Embeddings contain NaN or inf")
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (X / norms).astype(np.float32, copy=False)


def _normalize_weights(weights: np.ndarray, length: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float32).reshape(-1)
    if w.shape[0] != length:
        raise ValueError(f"Weight length mismatch: expected {length}, got {w.shape[0]}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Weights contain NaN or inf")
    w = np.maximum(w, 0.0)
    if float(np.sum(w)) <= 0.0:
        w = np.ones(length, dtype=np.float32)
    return w.astype(np.float32, copy=False)


def _string_array(values: List[str]) -> np.ndarray:
    return np.asarray(values, dtype=str)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def create_memory_bundle(
    memory: Dict[str, np.ndarray],
    embedder_fingerprint: str = "legacy-v1",
    calibration: Dict[str, Any] | None = None,
    metadata: Dict[str, Any] | None = None,
) -> MemoryBundle:
    if not isinstance(memory, dict) or len(memory) == 0:
        raise ValueError("memory must be a non-empty dict[class_name -> (K, D)]")

    classes: Dict[str, Dict[str, Any]] = {}
    dim = None
    for class_name, raw_embeddings in sorted(memory.items()):
        X = _normalize_embeddings(np.asarray(raw_embeddings, dtype=np.float32))
        if dim is None:
            dim = int(X.shape[1])
        elif X.shape[1] != dim:
            raise ValueError(f"Dim mismatch for class '{class_name}': got {X.shape[1]}, expected {dim}")
        K = int(X.shape[0])
        classes[str(class_name)] = {
            "raw_embeddings": X,
            "weights": np.ones(K, dtype=np.float32),
            "qualities": np.ones(K, dtype=np.float32),
            "crop_refs": [""] * K,
            "mode_assignments": np.zeros(K, dtype=np.int32),
            "metadata": {},
        }

    return {
        "version": 2,
        "dim": int(dim),
        "embedder_fingerprint": str(embedder_fingerprint),
        "calibration": calibration or {},
        "metadata": metadata or {},
        "classes": classes,
    }


def _ensure_bundle(memory: Dict[str, Any]) -> MemoryBundle:
    if isinstance(memory, dict) and "classes" in memory and "version" in memory:
        bundle = memory
    else:
        bundle = create_memory_bundle(memory)  # type: ignore[arg-type]

    classes = bundle.get("classes", {})
    if not isinstance(classes, dict) or not classes:
        raise ValueError("Memory bundle must contain at least one class")

    dim = None
    normalized_classes: Dict[str, Dict[str, Any]] = {}
    for class_name, entry in sorted(classes.items()):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid class entry for '{class_name}'")
        X = _normalize_embeddings(entry.get("raw_embeddings"))
        if dim is None:
            dim = int(X.shape[1])
        elif X.shape[1] != dim:
            raise ValueError(f"Dim mismatch for class '{class_name}'")

        K = int(X.shape[0])
        weights = _normalize_weights(entry.get("weights", np.ones(K, dtype=np.float32)), K)
        qualities = _normalize_weights(entry.get("qualities", np.ones(K, dtype=np.float32)), K)
        crop_refs = list(entry.get("crop_refs", [""] * K))
        if len(crop_refs) != K:
            raise ValueError(f"Crop reference count mismatch for class '{class_name}'")
        mode_assignments = np.asarray(entry.get("mode_assignments", np.zeros(K, dtype=np.int32)), dtype=np.int32).reshape(-1)
        if mode_assignments.shape[0] != K:
            raise ValueError(f"Mode assignment count mismatch for class '{class_name}'")
        normalized_classes[str(class_name)] = {
            "raw_embeddings": X,
            "weights": weights,
            "qualities": qualities,
            "crop_refs": [str(ref) for ref in crop_refs],
            "mode_assignments": mode_assignments.astype(np.int32, copy=False),
            "metadata": dict(entry.get("metadata", {})),
        }

    return {
        "version": int(bundle.get("version", 2)),
        "dim": int(dim),
        "embedder_fingerprint": str(bundle.get("embedder_fingerprint", "legacy-v1")),
        "calibration": dict(bundle.get("calibration", {})),
        "metadata": dict(bundle.get("metadata", {})),
        "classes": normalized_classes,
    }


def _load_v1_memory(data: np.lib.npyio.NpzFile) -> MemoryBundle:
    if "__class_names__" not in data.files:
        raise ValueError("Invalid memory file: missing '__class_names__'")

    class_names = np.asarray(data["__class_names__"])
    if class_names.ndim != 1:
        raise ValueError("Invalid memory file: '__class_names__' must be 1D")

    classes: Dict[str, Dict[str, Any]] = {}
    dim = None
    for i, name in enumerate(class_names.tolist()):
        key = f"cls_{i}"
        if key not in data.files:
            raise ValueError(f"Invalid memory file: missing '{key}' for class '{name}'")
        X = _normalize_embeddings(np.asarray(data[key], dtype=np.float32))
        if dim is None:
            dim = int(X.shape[1])
        elif X.shape[1] != dim:
            raise ValueError(f"Dim mismatch for class '{name}'")
        K = int(X.shape[0])
        classes[str(name)] = {
            "raw_embeddings": X,
            "weights": np.ones(K, dtype=np.float32),
            "qualities": np.ones(K, dtype=np.float32),
            "crop_refs": [""] * K,
            "mode_assignments": np.zeros(K, dtype=np.int32),
            "metadata": {},
        }

    return {
        "version": 2,
        "dim": int(dim or 0),
        "embedder_fingerprint": "legacy-v1",
        "calibration": {},
        "metadata": {"upgraded_from": 1},
        "classes": classes,
    }


def load_memory_bundle(memory_path: str) -> MemoryBundle:
    data = np.load(memory_path, allow_pickle=False)
    version = int(np.asarray(data["__version__"]).item()) if "__version__" in data.files else 1

    if version <= 1:
        return _ensure_bundle(_load_v1_memory(data))

    if "__class_names__" not in data.files:
        raise ValueError("Invalid v2 memory file: missing '__class_names__'")

    class_names = np.asarray(data["__class_names__"])
    if class_names.ndim != 1:
        raise ValueError("Invalid v2 memory file: '__class_names__' must be 1D")

    meta_json = str(np.asarray(data["__meta_json__"]).item()) if "__meta_json__" in data.files else "{}"
    metadata = json.loads(meta_json)

    classes: Dict[str, Dict[str, Any]] = {}
    dim = None
    for i, name in enumerate(class_names.tolist()):
        prefix = f"cls_{i}"
        emb_key = f"{prefix}_embeddings"
        if emb_key not in data.files:
            raise ValueError(f"Invalid v2 memory file: missing '{emb_key}'")
        X = _normalize_embeddings(np.asarray(data[emb_key], dtype=np.float32))
        if dim is None:
            dim = int(X.shape[1])
        elif X.shape[1] != dim:
            raise ValueError(f"Dim mismatch for class '{name}'")
        K = int(X.shape[0])

        weights = _normalize_weights(data.get(f"{prefix}_weights", np.ones(K, dtype=np.float32)), K)
        qualities = _normalize_weights(data.get(f"{prefix}_qualities", np.ones(K, dtype=np.float32)), K)
        crop_refs = data.get(f"{prefix}_crop_refs", _string_array([""] * K)).tolist()
        mode_assignments = np.asarray(data.get(f"{prefix}_mode_assignments", np.zeros(K, dtype=np.int32)), dtype=np.int32).reshape(-1)
        class_meta_json = str(np.asarray(data.get(f"{prefix}_metadata", np.array("{}", dtype=str))).item())
        class_metadata = json.loads(class_meta_json)

        classes[str(name)] = {
            "raw_embeddings": X,
            "weights": weights,
            "qualities": qualities,
            "crop_refs": [str(ref) for ref in crop_refs],
            "mode_assignments": mode_assignments,
            "metadata": class_metadata,
        }

    bundle = {
        "version": 2,
        "dim": int(dim or metadata.get("dim", 0)),
        "embedder_fingerprint": str(metadata.get("embedder_fingerprint", "unknown")),
        "calibration": dict(metadata.get("calibration", {})),
        "metadata": dict(metadata.get("metadata", {})),
        "classes": classes,
    }
    return _ensure_bundle(bundle)


def load_memory(memory_path: str) -> Dict[str, np.ndarray]:
    bundle = load_memory_bundle(memory_path)
    return {
        class_name: np.asarray(entry["raw_embeddings"], dtype=np.float32)
        for class_name, entry in sorted(bundle["classes"].items())
    }


def save_memory(memory: Dict[str, Any], memory_path: str) -> None:
    bundle = _ensure_bundle(memory)
    class_names = sorted(bundle["classes"].keys())

    meta = {
        "dim": bundle["dim"],
        "embedder_fingerprint": bundle.get("embedder_fingerprint", "unknown"),
        "calibration": bundle.get("calibration", {}),
        "metadata": bundle.get("metadata", {}),
    }

    arrays: Dict[str, np.ndarray] = {
        "__version__": np.array(2, dtype=np.int32),
        "__dim__": np.array(bundle["dim"], dtype=np.int32),
        "__class_names__": _string_array(class_names),
        "__meta_json__": np.array(json.dumps(meta, sort_keys=True, default=_json_default), dtype=str),
    }

    for i, class_name in enumerate(class_names):
        prefix = f"cls_{i}"
        entry = bundle["classes"][class_name]
        arrays[f"{prefix}_embeddings"] = np.asarray(entry["raw_embeddings"], dtype=np.float32)
        arrays[f"{prefix}_weights"] = np.asarray(entry["weights"], dtype=np.float32)
        arrays[f"{prefix}_qualities"] = np.asarray(entry["qualities"], dtype=np.float32)
        arrays[f"{prefix}_crop_refs"] = _string_array([str(ref) for ref in entry["crop_refs"]])
        arrays[f"{prefix}_mode_assignments"] = np.asarray(entry["mode_assignments"], dtype=np.int32)
        arrays[f"{prefix}_metadata"] = np.array(
            json.dumps(dict(entry.get("metadata", {})), sort_keys=True, default=_json_default),
            dtype=str,
        )

    np.savez_compressed(memory_path, **arrays)

