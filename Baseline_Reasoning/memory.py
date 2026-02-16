from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np



def compute_prototypes(memory: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """
    Compute normalized mean prototypes for each class.

    Parameters
    ----------
    memory : Dict[str, np.ndarray]
        class_name -> (K, D) float32 array of L2-normalized vectors.

    Returns
    -------
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    class_names : List[str]
        Length C list of class names aligned to prototypes rows.

    Notes
    -----
    Prototypes must be computed as mean followed by renormalization.
    """

    
    if not memory: # handle empty memory
        return np.empty((0,0), dtype=np.float32), []

    prototypes_list = []
    class_names = []

    # sort keys for deterministic ordering
    for name, vectors in sorted(memory.items()):

        # compute mean vectors for each class
        # vector shape: (K, D) -> mean shape: (D,)
        mean_vector = np.mean(vectors, axis=0)

        # calculate L2 norm of mean vector
        norm = np.linalg.norm(mean_vector)


        # account for norm vector of 0:

        if norm > 0:
            normalized_mean_vector = mean_vector / norm
        else:
            normalized_mean_vector = mean_vector / (norm + 1e-6)

        prototypes_list.append(normalized_mean_vector)
        class_names.append(name)

    
    prototypes = np.stack(prototypes_list, axis=0).astype(np.float32)

    return prototypes, class_names # return prototype vector list, and class names




    #raise NotImplementedError
