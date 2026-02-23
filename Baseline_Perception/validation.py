from __future__ import annotations

from typing import Dict, List
import numpy as np

Detection = Dict[str, object]


def validate_outputs(detections: List[Detection], embeddings: np.ndarray) -> None:
    """
    Validate output invariants for the perception pipeline.

    Invariants
    ----------
    - len(detections) == embeddings.shape[0]
    - embeddings is float32
    - embeddings is 2D
    - each row has norm approximately 1 (within tolerance)
    - each detection has:
        - "box" as a list of 4 ints
        - "conf" as a float in [0, 1]

    Raises
    ------
    AssertionError if any invariant fails.
    """
    raise NotImplementedError

# IMPLEMENTED VALIDATION
class ValidationError(Exception):
    pass

def validate(detections, embeddings, tol=1e-3):
    # Alligning Detection and Embedding Counts
    if len(detections) != embeddings.shape[0]:
        raise ValidationError(f"Count mismatch: {len(detections)} detections vs {embeddings.shape[0]} embeddings")

    # Embedding Validation
    # --------------------
    # Embedding Type Check
    if embeddings.dtype != np.float32:
        raise ValidationError(f"Embeddings must be float32, got {embeddings.dtype}")

    # Embeddings should be dimensions (N,D)
    # Batch by row vector i.e. the embedding
    if embeddings.ndim != 2:
        raise ValidationError(f"Embeddings must be 2D, got shape {embeddings.shape}")
    # Also check valid embedding length, the backbone should have returned length > 0
    N, D = embeddings.shape
    if D <= 0:
        raise ValidationError(f"Embedding dimension must be > 0, got {D}")

    # Check if L2 Normalization applied properly
    norms = np.linalg.norm(embeddings, axis=1)
    for i, n in enumerate(norms):
        if not np.isfinite(n):
            raise ValidationError(f"Embedding[{i}] has non-finite norm: {n}")

        if abs(n - 1.0) > tol:
            raise ValidationError(f"Embedding[{i}] norm is {n}, not within tolerance of 1.0 ± {tol}")

    # Detection Validation
    # --------------------
    '''
    checking for in bound boxes
    and proper config/formatting
    etc.
    '''

    return True # If all cases passed