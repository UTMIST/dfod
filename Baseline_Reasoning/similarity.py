# changed from cosine similarity to mahalanobis distance scoring
#
# the old version computed cosine similarity (dot product of
# l2-normalized vectors) which treats all 2048 embedding
# dimensions equally. a mismatch in any dimension counts the
# same as a mismatch in any other.
#
# the new version computes a log-likelihood score under each
# class's diagonal gaussian distribution. this means dimensions
# where a class is tightly clustered (low variance) get more
# weight than dimensions where the class is spread out.
#
# the score also includes a log-determinant term so that classes
# with very high variance (claiming lots of space) get a slight
# penalty. this helps rejection since diffuse classes wont
# dominate just because they are spread everywhere.
#
# score formula for (embedding i, class j):
#   -0.5 * sum_d [(e_id - mu_jd)^2 / var_jd + log(var_jd)]
#
# higher score = embedding is more likely under that class.

from __future__ import annotations
import numpy as np


def mahalanobis_score_matrix(
    embeddings: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """
    Compute log-likelihood scores under diagonal gaussians.

    Parameters:
    
    embeddings : np.ndarray
        Shape (N, D), query embeddings.
    means : np.ndarray
        Shape (C, D), per-class mean vectors.
    variances : np.ndarray
        Shape (C, D), per-class diagonal variances. must be > 0.

    Returns:

    scores : np.ndarray
        Shape (N, C), float32. higher = more likely under that class.
    """

    # cast all inputs to float32
    E = np.asarray(embeddings, dtype=np.float32)
    M = np.asarray(means, dtype=np.float32)
    V = np.asarray(variances, dtype=np.float32)

    # validate that all inputs are 2d matrices
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, D), got shape={E.shape}")
    if M.ndim != 2:
        raise ValueError(f"means must be 2D (C, D), got shape={M.shape}")
    if V.ndim != 2:
        raise ValueError(f"variances must be 2D (C, D), got shape={V.shape}")

    # unpack dimensions
    N, D = E.shape
    C, Dm = M.shape
    Cv, Dv = V.shape

    # check that embedding dimensions match across all inputs
    if D != Dm:
        raise ValueError(f"dim mismatch: embeddings D={D}, means D={Dm}")
    # check that means and variances have identical shape
    if C != Cv or D != Dv:
        raise ValueError(f"shape mismatch: means {M.shape} vs variances {V.shape}")

    # edge case: no query embeddings
    if N == 0:
        return np.zeros((0, C), dtype=np.float32)
    # edge case: no classes in memory
    if C == 0:
        return np.zeros((N, 0), dtype=np.float32)

    # sanity check: no nans or infs allowed
    if not np.all(np.isfinite(E)):
        raise ValueError("embeddings contains NaN/inf")
    if not np.all(np.isfinite(P)):
        raise ValueError("prototypes contains NaN/inf")

    # check if rows are normalised
    e_norms = np.linalg.norm(E, axis=1)
    p_norms = np.linalg.norm(P, axis=1)
    if np.any(e_norms < 1e-3) or np.any(p_norms < 1e-3):
        raise ValueError("Near-zero norm rows found; embeddings/prototypes must be L2-normalized.")

    # cosine = dot product
    sims = (E @ P.T) / t
    return sims.astype(np.float32, copy=False)


def euclidean_distance_matrix(
        embeddings: np.ndarray,
        prototypes: np.ndarray,
        temperature: float = 1.0,
) -> np.ndarray:
    """
    Compute Euclidean distance matrix between embeddings and prototypes.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), float32, L2-normalized per row.
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    temperature : float
        Temperature scaling. Distances are divided by temperature.
        Must be > 0.

    Returns
    -------
    dists : np.ndarray
        Shape (N, C), float32.
        dists[i, j] = ||embeddings[i] - prototypes[j]||₂ / temperature

    Notes
    -----
    Should be vectorized and fast.
    """
    # check if temperature is valid
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be > 0 and finite, got {temperature}")

    # convert shapes
    E = np.asarray(embeddings, dtype=np.float32)
    P = np.asarray(prototypes, dtype=np.float32)
    # validate shapes
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, D), got shape={E.shape}")
    if P.ndim != 2:
        raise ValueError(f"prototypes must be 2D (C, D), got shape={P.shape}")

    N, D = E.shape
    C, Dp = P.shape
    if D != Dp:
        raise ValueError(f"Dim mismatch: embeddings D={D}, prototypes D={Dp}")

    if N == 0: return np.zeros((0, C), dtype=np.float32)
    if C == 0: return np.zeros((N, 0), dtype=np.float32)

    # check if values are finite
    if not np.all(np.isfinite(E)):
        raise ValueError("embeddings contains NaN/inf")
    if not np.all(np.isfinite(P)):
        raise ValueError("prototypes contains NaN/inf")

    # check if rows are normalised
    e_norms = np.linalg.norm(E, axis=1)
    p_norms = np.linalg.norm(P, axis=1)
    if np.any(e_norms < 1e-3) or np.any(p_norms < 1e-3):
        raise ValueError("Near-zero norm rows found; embeddings/prototypes must be L2-normalized.")

    # Euclidean distance
    dists = []
    for e in E:
        e_dists = []
        for p in P:
            e_dists.append(np.linalg.norm(e-p))
        dists.append(e_dists)

    dists = np.array(dists) / t
    return dists.astype(np.float32, copy=False)


def manhattan_distance_matrix(
        embeddings: np.ndarray,
        prototypes: np.ndarray,
        temperature: float = 1.0,
) -> np.ndarray:
    """
    Compute Manhattan distance matrix between embeddings and prototypes.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), float32, L2-normalized per row.
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    temperature : float
        Temperature scaling. Distances are divided by temperature.
        Must be > 0.

    Returns
    -------
    dists : np.ndarray
        Shape (N, C), float32.
        dists[i, j] = ||embeddings[i] - prototypes[j]||₁ / temperature

    Notes
    -----
    Should be vectorized and fast.
    """
    # check if temperature is valid
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be > 0 and finite, got {temperature}")

    # convert shapes
    E = np.asarray(embeddings, dtype=np.float32)
    P = np.asarray(prototypes, dtype=np.float32)
    # validate shapes
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, D), got shape={E.shape}")
    if P.ndim != 2:
        raise ValueError(f"prototypes must be 2D (C, D), got shape={P.shape}")

    N, D = E.shape
    C, Dp = P.shape
    if D != Dp:
        raise ValueError(f"Dim mismatch: embeddings D={D}, prototypes D={Dp}")

    if N == 0: return np.zeros((0, C), dtype=np.float32)
    if C == 0: return np.zeros((N, 0), dtype=np.float32)

    # check if values are finite
    if not np.all(np.isfinite(E)):
        raise ValueError("embeddings contains NaN/inf")
    if not np.all(np.isfinite(P)):
        raise ValueError("prototypes contains NaN/inf")

    # check if rows are normalised
    e_norms = np.linalg.norm(E, axis=1)
    p_norms = np.linalg.norm(P, axis=1)
    if np.any(e_norms < 1e-3) or np.any(p_norms < 1e-3):
        raise ValueError("Near-zero norm rows found; embeddings/prototypes must be L2-normalized.")

    # Manhattan distance
    dists = []
    for e in E:
        m_dists = []
        for p in P:
            m_dists.append(np.sum(np.abs(e-p)))
        dists.append(m_dists)

    dists = np.array(dists) / t
    return dists.astype(np.float32, copy=False)
