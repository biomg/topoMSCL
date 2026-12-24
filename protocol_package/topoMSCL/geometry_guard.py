"""Post-hoc geometry-preservation candidate; not part of the frozen router.

The guard is restricted to datasets routed to ``g27s10``. It compares the
label-free KMeans silhouette of the learned embedding with that of the PCA32
input. PCA32 is returned when learning fails to improve this geometry. The
annotated cluster count ``k`` is used exactly as in the frozen readout; cell
labels and direction values are never used by the guard.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def kmeans_silhouette(
    embedding: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    max_cells: int = 5000,
) -> float:
    """Return KMeans silhouette, with deterministic subsampling for large N."""
    z = np.asarray(embedding, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 3:
        raise ValueError("embedding must be a two-dimensional array with N >= 3")
    if not 2 <= int(k) < z.shape[0]:
        raise ValueError("k must satisfy 2 <= k < N")
    if z.shape[0] > max_cells:
        rng = np.random.RandomState(seed)
        keep = np.sort(rng.choice(z.shape[0], size=max_cells, replace=False))
        z = z[keep]
    labels = KMeans(n_clusters=int(k), n_init=20, random_state=seed).fit_predict(z)
    if np.unique(labels).size < 2:
        return -1.0
    return float(silhouette_score(z, labels))


def geometry_guard(
    pca32: np.ndarray,
    learned: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    margin: float = 0.0,
    max_cells: int = 5000,
) -> dict:
    """Choose the learned embedding only if its silhouette exceeds PCA32.

    Returns a dictionary containing the selected representation, its array,
    both silhouette scores and the decision margin. ``margin=0`` is the
    evaluated candidate; positive values make fallback to PCA32 more frequent.
    """
    p = np.asarray(pca32, dtype=np.float64)
    z = np.asarray(learned, dtype=np.float64)
    if p.shape[0] != z.shape[0]:
        raise ValueError("PCA32 and learned embedding must have the same cells")
    p_sil = kmeans_silhouette(p, k, seed=seed, max_cells=max_cells)
    z_sil = kmeans_silhouette(z, k, seed=seed, max_cells=max_cells)
    use_learned = bool(z_sil > p_sil + float(margin))
    return {
        "selected": "topoMSCL" if use_learned else "PCA32",
        "embedding": z if use_learned else p,
        "learned_silhouette": z_sil,
        "pca32_silhouette": p_sil,
        "margin": float(margin),
    }


def _standardize(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(0)) / (a.std(0) + 1e-12)


def blend_embedding(
    pca32: np.ndarray,
    learned: np.ndarray,
    w: float,
) -> np.ndarray:
    """Convex mix of standardized PCA32 and standardized learned (first 32 dims).

    ``w=0`` is pure PCA32, ``w=1`` is the pure learned embedding.
    """
    if not 0.0 <= float(w) <= 1.0:
        raise ValueError("w must lie in [0, 1]")
    p = _standardize(pca32)
    z = _standardize(np.asarray(learned)[:, : p.shape[1]])
    return (1.0 - float(w)) * p + float(w) * z


def select_blend_weight(
    pca32: np.ndarray,
    learned: np.ndarray,
    k: int,
    *,
    grid=None,
    seed: int = 0,
    max_cells: int = 5000,
) -> dict:
    """Label-free blend weight: maximize KMeans silhouette over a w-grid.

    No labels are used; the same annotated ``k`` as the frozen readout defines
    the KMeans fit. Falls back to the pure PCA32 guard rule: if even the best
    blend does not beat PCA32 silhouette, ``w=0`` is returned.
    """
    if grid is None:
        grid = [round(0.1 * i, 1) for i in range(11)]
    pca32 = np.asarray(pca32, dtype=np.float64)
    sils = {}
    for w in grid:
        a = blend_embedding(pca32, learned, w)
        sils[float(w)] = kmeans_silhouette(a, k, seed=seed, max_cells=max_cells)
    w_star = max(sils, key=sils.get)
    return {
        "w_star": float(w_star),
        "silhouettes": sils,
        "selected": blend_embedding(pca32, learned, w_star),
        "embedding": blend_embedding(pca32, learned, w_star),
    }


def _rms_norm(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    rms = np.sqrt(np.mean(np.sum(a ** 2, axis=1)))
    return a / max(float(rms), 1e-12)


def pca_residual_fusion(
    pca32: np.ndarray,
    learned: np.ndarray,
    alpha: float = 0.25,
    *,
    mode: str = "add",
) -> np.ndarray:
    """PCA-geometry-preserving readout fusion (label-free, fixed alpha).

    Both representations are RMS-normalized so scale differences do not let the
    learned embedding dominate the PCA32 global geometry. ``mode='add'`` uses
    the first ``pca32.shape[1]`` dimensions of ``learned`` (dropping the 2-D
    input-neighbourhood prediction head); ``mode='concat'`` keeps all dims.
    ``alpha=0.25`` is a fixed, label-free choice validated on an independent
    external dev cohort (8 sets) and reported on the prospective 12-set cohort
    (24 rows); no label-based or prospective-ARI-based selection of alpha is
    performed. The canonical backbone is an ``nh0all``-trained embedding, so
    all 24 rows are covered without any ``--lam_global`` retraining (that flag
    remains an optional, dormant training regularizer with default 0.0).
    """
    p = _rms_norm(pca32)
    z = _rms_norm(learned)
    a = float(alpha)
    if a < 0:
        raise ValueError("alpha must be non-negative")
    if mode == "concat":
        return np.hstack([p, a * z])
    if mode == "add":
        d = min(p.shape[1], z.shape[1])
        return p + a * _rms_norm(z[:, :d])
    raise ValueError("mode must be 'add' or 'concat'")


def orthogonal_residual_fusion(
    pca32: np.ndarray,
    learned: np.ndarray,
    alpha: float = 0.25,
) -> np.ndarray:
    """Fuse only the component of ``learned`` orthogonal to PCA32's span.

    Removes the PCA-aligned part of the learned embedding (the main source of
    geometry distortion) before injecting it at fixed, label-free ``alpha``.
    The residual is RMS-normalized so its scale cannot dominate PCA32. On the
    independent 8-set dev cohort this improves over PCA32 for alpha in
    [0.05, 0.15], while alpha=0.25 is the dev-selected best ensemble variant.
    """
    p = np.asarray(pca32, dtype=np.float64)
    z = np.asarray(learned, dtype=np.float64)[:, : p.shape[1]]
    a = float(alpha)
    if a < 0:
        raise ValueError("alpha must be non-negative")
    pn = _rms_norm(p)
    q, _ = np.linalg.qr(pn)
    residual = z - q @ (q.T @ z)
    return pn + a * _rms_norm(residual)


def procrustes_seed_ensemble(embeddings: list[np.ndarray], *, sub: int = 3000) -> np.ndarray:
    """Label-free orthogonal-Procrustes alignment and averaging of seed embeddings."""
    if not embeddings:
        raise ValueError("embeddings must be non-empty")
    zs = [np.asarray(z, dtype=np.float64) for z in embeddings]
    n = zs[0].shape[0]
    idx = np.linspace(0, n - 1, min(int(sub), n)).astype(int)
    ref = zs[0]
    b = ref[idx] - ref[idx].mean(0, keepdims=True)
    aligned = [ref]
    for z in zs[1:]:
        a = z[idx] - z[idx].mean(0, keepdims=True)
        u, _, vt = np.linalg.svd(a.T @ b)
        aligned.append(z @ (u @ vt))
    return np.mean(aligned, axis=0)


def density_equalized_pca(
    pca32: np.ndarray,
    *,
    knn: int = 30,
    gamma: float = 0.25,
    qclip: float = 95.0,
) -> np.ndarray:
    """Label-free local-density equalization of PCA32 coordinates.

    On datasets where one dominant cluster occupies most cells, KMeans squared
    distance spends centroids splitting the dense dominant cluster instead of
    separating sparse minor populations. Let ``sigma_i`` be the distance from
    cell ``i`` to its ``knn``-th nearest neighbour in centred PCA32, capped at
    the ``qclip``-th percentile ``c``. The readout is

        E = RMS( (P - mean P) * (min(sigma, c) / c)**gamma ),  gamma = 0.25.

    Dense (dominant-cluster) cells are compressed and sparse (minor-cluster)
    cells are expanded, so KMeans allocates centroids more evenly. No labels,
    cluster count, routing or prospective-set tuning enter the transform.
    """
    from sklearn.neighbors import NearestNeighbors

    p = np.asarray(pca32, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 4:
        raise ValueError("pca32 must be a 2-D array with at least 4 cells")
    k = int(knn)
    if not 1 <= k < p.shape[0]:
        raise ValueError("knn must satisfy 1 <= knn < N")
    g = float(gamma)
    if g < 0:
        raise ValueError("gamma must be non-negative")
    pc = p - p.mean(0, keepdims=True)
    if g == 0.0:
        return _rms_norm(pc)
    dist, _ = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(pc).kneighbors(pc)
    sigma = np.maximum(dist[:, -1], 1e-8)
    cap = float(np.percentile(sigma, float(qclip)))
    scale = (np.minimum(sigma, cap) / max(cap, 1e-12)) ** g
    return _rms_norm(pc * scale[:, None])


def density_equalized_residual_fusion(
    pca32: np.ndarray,
    learned: np.ndarray,
    *,
    knn: int = 30,
    gamma: float = 0.25,
    alpha: float = 0.25,
) -> np.ndarray:
    """Density-equalized PCA32 trunk plus orthogonal direction-guided residual.

    Combines :func:`density_equalized_pca` with the fixed-alpha orthogonal
    residual of :func:`orthogonal_residual_fusion`, re-orthogonalized against
    the density-equalized trunk. Fully label-free and parameter-fixed.
    """
    e = density_equalized_pca(pca32, knn=knn, gamma=gamma)
    z = np.asarray(learned, dtype=np.float64)[:, : e.shape[1]]
    q, _ = np.linalg.qr(e)
    residual = z - q @ (q.T @ z)
    return e + float(alpha) * _rms_norm(residual)
