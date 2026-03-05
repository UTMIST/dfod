from __future__ import annotations
from typing import Dict
import numpy as np


def load_memory(memory_path: str) -> Dict[str, np.ndarray]:
    """
    Load prototype memory from disk.

    Parameters
    ----------
    memory_path : str
        Path to serialized memory.

    Returns
    -------
    memory : Dict[str, np.ndarray]
        Map class_name -> support embeddings array of shape (K, D).
        dtype float32, each row L2-normalized.

    Notes
    -----
    For Phase 1, support can be small and manually created.
    """
    data = np.load(memory_path, allow_pickle=False)

    if "__class_names__" not in data.files:
        raise ValueError("Invalid memory file: missing '__class_names__'")

    class_names = np.asarray(data["__class_names__"])
    if class_names.ndim != 1:
        raise ValueError("Invalid memory file: '__class_names__' must be 1D")

    dim = None
    if "__dim__" in data.files:
        dim = int(np.asarray(data["__dim__"]).item())

    memory: Dict[str, np.ndarray] = {}

    for i, name in enumerate(class_names.tolist()):
        key = f"cls_{i}"
        if key not in data.files:
            raise ValueError(f"Invalid memory file: missing '{key}' for class '{name}'")

        X = np.asarray(data[key], dtype=np.float32)

        if X.ndim != 2:
            raise ValueError(f"Class '{name}' embeddings must be 2D (K, D), got shape={X.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"Class '{name}' has K=0 embeddings")
        if dim is not None and X.shape[1] != dim:
            raise ValueError(f"Dim mismatch for '{name}': expected D={dim}, got D={X.shape[1]}")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"Non-finite values found for class '{name}'")

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)):
            raise ValueError(f"Non-finite norms encountered for class '{name}'")
        norms = np.maximum(norms, 1e-6)
        X = X / norms

        memory[str(name)] = X.astype(np.float32, copy=False)

    if len(memory) == 0:
        raise ValueError("Loaded memory is empty")

    return memory



def save_memory(memory: Dict[str, np.ndarray], memory_path: str) -> None:
    """
    Save prototype memory to disk.

    Parameters
    ----------
    memory : Dict[str, np.ndarray]
        Map class_name -> (K, D) float32 array.
    memory_path : str
        Output path.

    Notes
    -----
    Implementation is open. Could be npz, pickle, json+bin, etc.
    """
    if not isinstance(memory, dict) or len(memory) == 0:
        raise ValueError("memory must be a non-empty dict[class_name -> (K, D)]")

    class_names = sorted(memory.keys())
    arrays = {}
    D = None

    for i, name in enumerate(class_names):
        X = np.asarray(memory[name], dtype=np.float32)

        if X.ndim != 2:
            raise ValueError(f"Memory for '{name}' must be 2D (K, D), got shape={X.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"Memory for '{name}' has K=0 embeddings")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"Non-finite values found for class '{name}'")

        if D is None:
            D = int(X.shape[1])
        elif X.shape[1] != D:
            raise ValueError(f"Dim mismatch: class '{name}' has D={X.shape[1]}, expected {D}")

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)):
            raise ValueError(f"Non-finite norms encountered for class '{name}'")
        norms = np.maximum(norms, 1e-6)
        X = X / norms

        arrays[f"cls_{i}"] = X.astype(np.float32, copy=False)

    meta = {
        "__version__": np.array(1, dtype=np.int32),
        "__dim__": np.array(D, dtype=np.int32),
        "__class_names__": np.array(class_names, dtype=str),
    }

    np.savez_compressed(memory_path, **meta, **arrays)
