from __future__ import annotations
from typing import Dict, List


def format_results(decisions: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    Convert internal decision dicts into the stable external schema.

    External schema (Phase 1)
    -------------------------
    Each output dict contains:
        - "label": str or None
        - "similarity": float
        - "unknown": bool

    Notes
    -----
    Keep this stable so notebooks and demos do not break.
    """
    raise NotImplementedError
