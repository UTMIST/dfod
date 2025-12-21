from __future__ import annotations
from typing import Dict, List
import numpy as np


def apply_unknown_rejection(
    similarities: np.ndarray,
    class_names: List[str],
    config: Dict[str, object],
) -> List[Dict[str, object]]:
    """
    Apply unknown-class rejection based on similarity scores.

    Parameters
    ----------
    similarities : np.ndarray
        Shape (N, C). Higher means more similar.
    class_names : List[str]
        Length C list aligned with similarity columns.
    config : Dict[str, object]
        Expected keys:
            - "tau": float
                Reject if top1 similarity < tau
            - "margin": float
                Reject if (top1 - top2) < margin

    Returns
    -------
    decisions : List[Dict[str, object]]
        One entry per row.
        Each dict contains:
            - "label": str or None
            - "similarity": float (top1)
            - "unknown": bool
            - "top1_idx": int
            - "top2_idx": int
            - "top2_similarity": float
    """
    raise NotImplementedError
