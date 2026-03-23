from __future__ import annotations
import numpy as np


def cosine_similarity_matrix(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Compute cosine similarity matrix between embeddings and prototypes.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), float32, L2-normalized per row.
    prototypes : np.ndarray
        Shape (C, D), float32, L2-normalized per row.
    temperature : float
        Temperature scaling. Similarities are divided by temperature.
        Must be > 0.

    Returns
    -------
    sims : np.ndarray
        Shape (N, C), float32.
        sims[i, j] = (embeddings[i] dot prototypes[j]) / temperature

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
    
    if N==0: return np.zeros((0, C), dtype=np.float32)
    if C==0 :return np.zeros((N, 0), dtype=np.float32)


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