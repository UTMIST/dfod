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

    tau = config.get("tau", 0.5) # set default to 0.5
    margin = config.get("margin", 0.1)

    decisions = []

    assert similarities.ndim == 2, f"Expected 2D array, got {similarities.ndim}D" # ensure similarities is 2D

    if similarities.size == 0:
        return []
    
    N, C = similarities.shape

    assert len(class_names) == C, f"Mismatch: {len(class_names)} names for {C} columns" # ensure length of class names align w/ C

    # iterate through each detection in batch
    for i in range(N):
        row_scores = similarities[i]

        # safety check for empty memory(C=0)
        if C == 0:
            decisions.append({
                "label":"unknown",
                "similarity":0.0,
                "unknown": True,
                "top1_idx": -1,
                "top2_idx": -1,
                "top2_similarity": 0.0
            })

            continue
        
        # find top 1 and top 2
        if C == 1:
            # handle case where only one class exists, margin is impossible in this case
            top1_idx = 0
            top2_idx = -1
            top1_sim = float(row_scores[0])
            top2_sim = -1.0 # indicator value
        
        else:
            # sort indices by score ascending and take last two
            sorted_indices = np.argsort(row_scores) # array of sorted indices

            top1_idx = sorted_indices[-1] # top score index
            top2_idx = sorted_indices[-2] # second highest score index

            top1_sim = float(row_scores[top1_idx]) # top similarity score
            top2_sim = float(row_scores[top2_idx]) # second highest similarity score

        
        # apply rejection logic
        is_unknown = False

        # first rule: absolute threshold
        if top1_sim < tau:
            is_unknown = True
        
        # if margin smaller than margin parameter, mark conclusion as unknown 
        elif C > 1 and (top1_sim - top2_sim) < margin:
            is_unknown = True
        
        label = "unknown" if is_unknown else class_names[top1_idx] # set label

        decisions.append({
            "label":  label,
            "similarity": top1_sim,
            "unknown": is_unknown,
            "top1_idx": int(top1_idx),
            "top2_idx":int(top2_idx),
            "top2_similarity": top2_sim
        })

    return decisions








    






    raise NotImplementedError
