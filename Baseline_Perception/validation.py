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
    validate(detections, embeddings)
    return None

# IMPLEMENTED VALIDATION
class ValidationError(Exception):
    pass

def validate(detections: List[Detection], embeddings: np.ndarray, tol: float = 1e-3) -> None:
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

    if not np.all(np.isfinite(embeddings)):
        raise ValidationError("Embeddings contain NaN or inf")

    # Check if L2 Normalization applied properly
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.isfinite(norms)):
        raise ValidationError("One or more embedding norms are non-finite")
    if not np.all(np.abs(norms - 1.0) <= tol):
        bad_idx = int(np.where(np.abs(norms - 1.0) > tol)[0][0])
        raise ValidationError(
            f"Embedding[{bad_idx}] norm is {float(norms[bad_idx])}, not within tolerance of 1.0 ± {tol}"
        )

    # Detection Validation
    # --------------------
    '''
    checking for in bound boxes
    and proper config/formatting
    etc.
    '''
    for i, d in enumerate(detections):
        if not isinstance(d, dict):
            raise ValidationError(f"Detection[{i}] must be a dict, got {type(d)}")
        if "box" not in d or "conf" not in d:
            raise ValidationError(f"Detection[{i}] must contain keys 'box' and 'conf'")

        box = d["box"]
        conf = d["conf"]

        # Confidence
        try:
            conf_f = float(conf)
        except Exception:
            raise ValidationError(f"Detection[{i}]['conf'] must be a float, got {conf}")
        if not (0.0 <= conf_f <= 1.0):
            raise ValidationError(f"Detection[{i}]['conf'] out of range [0,1]: {conf_f}")

        # Box
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValidationError(f"Detection[{i}]['box'] must be a length-4 list [x1,y1,x2,y2], got {box}")
        try:
            x1, y1, x2, y2 = [int(v) for v in box]
        except Exception:
            raise ValidationError(f"Detection[{i}]['box'] must contain integer coordinates, got {box}")

        # Exclusive convention invariant: x2 > x1 and y2 > y1
        if x2 <= x1 or y2 <= y1:
            raise ValidationError(f"Detection[{i}] has degenerate box: {box}")
