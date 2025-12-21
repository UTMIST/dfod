from __future__ import annotations

from typing import List
import numpy as np


def extract_embeddings(crops: List[np.ndarray], device: str) -> np.ndarray:
    """
    Extract frozen-backbone embeddings from crops.

    Parameters
    ----------
    crops : List[np.ndarray]
        List of RGB uint8 crops, variable size.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    embeddings : np.ndarray
        Shape (N, D), dtype float32.
        Each row must be L2-normalized.

    Notes
    -----
    - This function owns resizing and normalization for the backbone.
    - Use eval mode, no gradients.
    - Embeddings must be deterministic for same crop input.
    """
    raise NotImplementedError
