from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np


def compute_prototypes(memory: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """
    Compute normalized mean prototypes for each class.

    Parameters
    ----------
    memory : Dict[str, np.ndarray]
        class_name -> (K, D) float32 array of L2-normalized vectors.

    Returns
    -------
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    class_names : List[str]
        Length C list of class names aligned to prototypes rows.

    Notes
    -----
    Prototypes must be computed as mean followed by renormalization.
    """
    raise NotImplementedError
