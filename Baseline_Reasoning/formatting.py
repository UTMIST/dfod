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
    formatted_outputs = []

    for d in decisions:
        # check if unknown or rejected and set is_unknown flag
        # default rejected to false if not present so no keyerror
        is_unknown = bool(d.get("unknown", d.get("rejected", False)))

        # get similarity score as float for JSON, check different keys in order for variations and default to 0.0 otherwise
        raw_sim = d.get("similarity", d.get("sim", d.get("score", 0.0)))
        similarity = float(raw_sim)

        # get label
        raw_label = d.get("label", d.get("class_name"))
        
        # ensure label is a string or none 
        # note: still passes input if it exists, even if unknown is true (like the best guess label)
        label = str(raw_label) if raw_label is not None else None

        # append to dict
        formatted_outputs.append({
            "label": label,
            "similarity": similarity,
            "unknown": is_unknown
        })

    return formatted_outputs