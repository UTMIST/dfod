# changed from point prototype + cosine pipeline to distributional
# prototype + mahalanobis pipeline
#
# the old version computed a single mean per class, used cosine
# similarity to score embeddings, and applied fixed tau/margin
# rejection. this version uses diagonal gaussian prototypes
# (mean + variance per class), mahalanobis-based log-likelihood
# scoring, and likelihood-based rejection.
#
# the serialization and formatting modules are unchanged. the
# distributional parameters are computed at runtime from the raw
# support embeddings stored in memory.npz.

"""
DFOD: distributional prototype reasoning

consumes:
- embeddings from perception: (N, D), float32, l2-normalized

produces:
- per-embedding decisions using distributional prototypes
- unknown rejection using log-likelihood thresholds

all heavy logic lives in the module files in this package.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

# load raw support embeddings from disk (unchanged from baseline)
from Baseline_Reasoning.serialization import load_memory
# compute gaussian prototypes (mean + variance) from support embeddings
from Baseline_Reasoning.memory import compute_distributional_prototypes
# compute log-likelihood scores via mahalanobis distance
from Baseline_Reasoning.similarity import mahalanobis_score_matrix
# apply unknown rejection on log-likelihood scores
from Baseline_Reasoning.rejection import apply_unknown_rejection
# format decisions into stable output schema (unchanged from baseline)
from Baseline_Reasoning.formatting import format_results


def run_reasoning(
    embeddings: np.ndarray,
    memory_path: str,
    config: Dict[str, object],
) -> List[Dict[str, object]]:
    """
    Run distributional prototype reasoning on a batch of embeddings.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), dtype float32.
        Must be L2-normalized per row.
    memory_path : str
        Path to serialized memory on disk.
    config : Dict[str, object]
        Expected keys:
            - "ll_threshold": float
                log-likelihood threshold for unknown rejection.
            - "ll_margin": float
                minimum gap between top-1 and top-2 log-likelihoods.
            - "alpha": float (optional, default 0.3)
                blend weight for per-class vs shared variance.
            - "variance_floor": float (optional, default 1e-4)
                minimum variance to prevent numerical issues.

    Returns
    -------
    results : List[Dict[str, object]]
        One dict per row in embeddings, in order.
        Each dict contains:
            - "label": str or None
            - "similarity": float (log-likelihood score)
            - "unknown": bool
    """

    # load raw support embeddings from disk into class_name -> (K, D) dict
    memory = load_memory(memory_path=memory_path)

    # pull distributional config params from config dict with defaults
    alpha = float(config.get("alpha", 0.3))
    variance_floor = float(config.get("variance_floor", 1e-4))

    # compute gaussian prototypes: mean and variance per class
    means, variances, class_names = compute_distributional_prototypes(
        memory=memory,
        alpha=alpha,
        variance_floor=variance_floor,
    )

    # compute log-likelihood scores for each (query embedding, class) pair
    scores = mahalanobis_score_matrix(
        embeddings=embeddings,
        means=means,
        variances=variances,
    )

    # apply rejection logic on the log-likelihood scores
    decisions = apply_unknown_rejection(
        scores=scores,
        class_names=class_names,
        config=config,
    )

    # format into the stable output schema expected by downstream code
    return format_results(decisions=decisions)

def run_reasoning_detailed(
    embeddings: np.ndarray,
    memory_path: str,
    config: Dict[str, object],
):
    """
    Same as run_reasoning, but also returns internal decisions and similarity matrix
    for dynamic prototype updating.
    """
    memory = load_memory(memory_path=memory_path)

    prototypes, class_names = compute_prototypes(memory=memory)

    temperature = float(config.get("temperature", 1.0))
    sims = cosine_similarity_matrix(
        embeddings=embeddings,
        prototypes=prototypes,
        temperature=temperature,
    )

    decisions = apply_unknown_rejection(
        similarities=sims,
        class_names=class_names,
        config=config,
    )

    formatted = format_results(decisions=decisions)
    return formatted, decisions, sims, class_names
