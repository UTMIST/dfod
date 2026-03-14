"""
DFOD Phase 1: Baseline Reasoning (Team B)

Consumes:
- embeddings from perception: (N, D), float32, L2-normalized

Produces:
- per-embedding decisions using prototype memory + cosine similarity
- unknown rejection using thresholds and margin logic

All heavy logic lives in the module files in this package.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from Baseline_Reasoning.serialization import load_memory
from Baseline_Reasoning.memory import compute_prototypes
from Baseline_Reasoning.similarity import cosine_similarity_matrix
from Baseline_Reasoning.rejection import apply_unknown_rejection
from Baseline_Reasoning.formatting import format_results


def run_reasoning(
    embeddings: np.ndarray,
    memory_path: str,
    config: Dict[str, object],
) -> List[Dict[str, object]]:
    """
    Run DFOD Phase 1 reasoning on a batch of embeddings.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), dtype float32.
        Must be L2-normalized per row.
    memory_path : str
        Path to serialized memory on disk.
    config : Dict[str, object]
        Configuration dictionary. Expected keys:
            - "tau": float
                Absolute similarity threshold for unknown rejection.
            - "margin": float
                Minimum gap between top1 and top2 similarities.
            - "temperature": float (optional, default 1.0)
                Temperature scaling applied to similarity scores.

    Returns
    -------
    results : List[Dict[str, object]]
        One dict per row in embeddings, in order.
        Each dict contains:
            - "label": str or None
            - "similarity": float
            - "unknown": bool
            - "top2": List[Dict] (optional, if formatting includes it)
    """
    memory = load_memory(memory_path=memory_path)

    prototypes, class_names = compute_prototypes(memory=memory)

    temperature = float(config.get("temperature", 1.0))
    sims = cosine_similarity_matrix(embeddings=embeddings, prototypes=prototypes, temperature=temperature)

    decisions = apply_unknown_rejection(similarities=sims, class_names=class_names, config=config)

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
