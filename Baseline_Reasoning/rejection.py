# changed from fixed cosine thresholds to log-likelihood rejection
#
# the old version used two hand-tuned heuristics: an absolute
# cosine similarity threshold (tau) and a margin between the top
# two cosine scores. both treated all classes identically no
# matter how spread out or tight they were in embedding space.
#
# the new version operates on log-likelihood scores from the
# mahalanobis distance module. the rejection rules have the same
# structure (absolute threshold + margin) but now they work on
# distributional scores. a tightly clustered class will naturally
# produce higher scores for matching queries and lower scores for
# non-matching ones, giving better rejection without needing
# per-class tuning.
#
# config keys changed:
#   tau -> ll_threshold (log-likelihood absolute threshold)
#   margin -> ll_margin (log-likelihood gap between top-1 and top-2)

from __future__ import annotations
from typing import Dict, List
import numpy as np


def apply_unknown_rejection(
    scores: np.ndarray,
    class_names: List[str],
    config: Dict[str, object],
) -> List[Dict[str, object]]:
    """
    Apply unknown-class rejection based on log-likelihood scores.

    Parameters:

    scores : np.ndarray
        Shape (N, C). higher means more likely (log-likelihood).
    class_names : List[str]
        Length C list aligned with score columns.
    config : Dict[str, object]
        Expected keys:
            - "ll_threshold": float
                reject if top-1 log-likelihood < this value.
            - "ll_margin": float
                reject if gap between top-1 and top-2 < this value.

    Returns:

    decisions : List[Dict[str, object]]
        One entry per row with label, similarity, unknown, etc.
    """

    # get threshold from config, default is very permissive (almost never rejects)
    ll_threshold = float(config.get("ll_threshold", -1e9))
    # get margin from config, default gap of 1.0 in log-likelihood space
    ll_margin = float(config.get("ll_margin", 1.0))

    # output list of decision dicts
    decisions = []

    # validate that scores is a 2d array
    assert scores.ndim == 2, f"expected 2d scores, got {scores.ndim}d"

    # handle empty input (no embeddings to classify)
    if scores.size == 0:
        return []

    # unpack number of queries (N) and number of classes (C)
    N, C = scores.shape

    # make sure class names align with score columns
    assert len(class_names) == C, f"mismatch: {len(class_names)} names for {C} columns"

    # iterate through each query embedding
    for i in range(N):
        # get this embeddings scores across all classes
        row = scores[i]

        # edge case: no classes in memory at all
        if C == 0:
            decisions.append({
                "label": "unknown",
                "similarity": 0.0,
                "unknown": True,
                "top1_idx": -1,
                "top2_idx": -1,
                "top2_similarity": 0.0,
            })
            # skip to next embedding
            continue

        # single-class case: margin check is impossible with only one class
        if C == 1:
            # only one class so it is automatically top-1
            top1_idx = 0
            # no second class exists
            top2_idx = -1
            # grab the score for the single class
            top1_score = float(row[0])
            # sentinel value for missing top-2
            top2_score = float("-inf")
        else:
            # sort indices by score ascending, grab last two
            sorted_idx = np.argsort(row)
            # highest scoring class index
            top1_idx = sorted_idx[-1]
            # second highest scoring class index
            top2_idx = sorted_idx[-2]
            # extract actual score values
            top1_score = float(row[top1_idx])
            top2_score = float(row[top2_idx])

        # default: assume this is a known class
        is_unknown = False

        # rule 1: if best log-likelihood is below absolute threshold, reject
        if top1_score < ll_threshold:
            is_unknown = True
        # rule 2: if top-1 and top-2 are too close, model is not confident
        elif C > 1 and (top1_score - top2_score) < ll_margin:
            is_unknown = True

        # assign label based on rejection decision
        label = "unknown" if is_unknown else class_names[top1_idx]

        # build decision dict matching the schema format_results expects
        decisions.append({
            "label": label,
            "similarity": top1_score,
            "unknown": is_unknown,
            "top1_idx": int(top1_idx),
            "top2_idx": int(top2_idx),
            "top2_similarity": top2_score,
        })

    # return all decisions for the batch
    return decisions
