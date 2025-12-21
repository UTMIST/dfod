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
