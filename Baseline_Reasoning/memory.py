# changed from point prototypes to distributional prototypes
#
# the old version computed a single mean vector per class (point
# prototype) and renormalized it to unit length. this threw away
# all information about how spread out each class is.
#
# this new version computes a diagonal gaussian per class: a mean
# vector and a variance vector. the per-class variance is blended
# with a shared pooled variance across all classes to stabilize
# the estimate when K (number of support examples) is small.
#
# the blend is controlled by the alpha parameter. low alpha trusts
# the shared variance more (safer for small K like 5). high alpha
# trusts per-class variance more (needs larger K to be reliable).
#
# references:
# - fort, "gaussian prototypical networks" (2017)
# - yang et al., "distribution calibration" (iclr 2021)

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np


def compute_distributional_prototypes(
    memory: Dict[str, np.ndarray],
    alpha: float = 0.3,
    variance_floor: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Compute diagonal gaussian prototypes from support embeddings.

    Parameters:
    memory : Dict[str, np.ndarray]
        class_name -> (K, D) float32 support embeddings.
    alpha : float
        blend weight for per-class vs shared variance.
        0.0 = fully shared, 1.0 = fully per-class.
    variance_floor : float
        minimum variance value to prevent division by zero.

    Returns:
    
    means : np.ndarray
        shape (C, D), per-class mean vectors.
    variances : np.ndarray
        shape (C, D), per-class blended diagonal variances.
    class_names : List[str]
        length C list aligned to rows of means and variances.
    """

    # handle empty memory edge case
    if not memory:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
            [],
        )

    # lists to accumulate per-class results before stacking
    means_list = []
    vars_list = []
    class_names = []
    # collect centered residuals from all classes for shared variance
    all_residuals = []

    # sort class names so ordering is deterministic across runs
    for name, vectors in sorted(memory.items()):
        # vectors is (K, D) where K = number of support examples for this class

        # per-class mean: average of K support embeddings, shape (D,)
        mu = np.mean(vectors, axis=0)
        # store the mean for this class
        means_list.append(mu)
        # track the class name in order
        class_names.append(name)

        # per-class variance: element-wise variance across K supports, shape (D,)
        # ddof=0 gives population variance, fine here since K is tiny anyway
        var = np.var(vectors, axis=0)
        # store the per-class variance
        vars_list.append(var)

        # subtract class mean from each support to get centered residuals
        residuals = vectors - mu[np.newaxis, :]
        # accumulate residuals for shared variance computation later
        all_residuals.append(residuals)

    # stack per-class means into (C, D) matrix
    means = np.stack(means_list, axis=0).astype(np.float32)
    # stack per-class variances into (C, D) matrix
    per_class_vars = np.stack(vars_list, axis=0).astype(np.float32)

    # pool all centered residuals across every class, shape (total_K, D)
    all_residuals = np.concatenate(all_residuals, axis=0)
    # shared variance from pooled residuals, shape (D,)
    shared_var = np.var(all_residuals, axis=0).astype(np.float32)

    # blend per-class and shared variance using alpha
    # low alpha = rely more on shared estimate (safer for small K)
    # high alpha = rely more on per-class estimate (needs larger K)
    variances = (
        alpha * per_class_vars
        + (1.0 - alpha) * shared_var[np.newaxis, :]
    )

    # clamp to floor so no variance is ever zero or negative
    variances = np.maximum(variances, variance_floor).astype(np.float32)

    # return means, variances, and ordered class names
    return means, variances, class_names
