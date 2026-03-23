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
        raise ValueError("embeddings contain nan or inf")
    if not np.all(np.isfinite(M)):
        raise ValueError("means contain nan or inf")
    if not np.all(np.isfinite(V)):
        raise ValueError("variances contain nan or inf")
    # variances must be strictly positive for division and log
    if np.any(V <= 0):
        raise ValueError("variances must be strictly positive")

    # precompute inverse of variance per class, shape (C, D)
    inv_V = 1.0 / V

    # precompute sum of log(variance) per class for the log-det term, shape (C,)
    log_var_sum = np.sum(np.log(V), axis=1)

    # compute squared mahalanobis distance for all (embedding, class) pairs
    # expanding (e_d - mu_d)^2 / var_d into three terms for vectorized computation:
    #   e_d^2 / var_d - 2 * e_d * mu_d / var_d + mu_d^2 / var_d

    # term 1: sum_d e_id^2 / var_jd = (E^2) @ (1/V)^T, shape (N, C)
    term1 = (E ** 2) @ inv_V.T
    # term 2: -2 * sum_d e_id * mu_jd / var_jd, shape (N, C)
    term2 = -2.0 * E @ (M * inv_V).T
    # term 3: sum_d mu_jd^2 / var_jd, shape (C,), broadcast across N rows
    term3 = np.sum((M ** 2) * inv_V, axis=1)

    # combine into squared mahalanobis distance, shape (N, C)
    sq_mahal = term1 + term2 + term3[np.newaxis, :]

    # log-likelihood score = -0.5 * (squared_mahal + log_det)
    # higher score means the embedding fits better under that class gaussian
    scores = -0.5 * (sq_mahal + log_var_sum[np.newaxis, :])

    # return as float32
    return scores.astype(np.float32)
