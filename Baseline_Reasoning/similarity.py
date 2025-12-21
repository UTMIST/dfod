from __future__ import annotations
import numpy as np


def cosine_similarity_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Compute cosine similarity matrix between embeddings and prototypes.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), float32, L2-normalized per row.
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    temperature : float
        Temperature scaling. Similarities are divided by temperature.
        Must be > 0.

    Returns
    -------
    sims : np.ndarray
        Shape (N, C), float32.
        sims[i, j] = (embeddings[i] dot prototypes[j]) / temperature

    Notes
    -----
    Should be vectorized and fast.
    """
    raise NotImplementedError
