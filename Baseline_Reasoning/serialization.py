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
    raise NotImplementedError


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
    raise NotImplementedError
