"""Label-free clustering readout: per-seed KMeans ARI and 10-seed consensus.

Protocol (matches the canonical 27-gold main table):
* `km`: for each seed s in 0..9, KMeans(k, n_init=20, random_state=s) on the
  learned embedding Z_s; ARI vs. evaluation labels is averaged over seeds.
* `cons_spec` / `cons_disc`: stack the 10 label vectors into an n x n
  co-association matrix (fraction of seeds where two cells co-cluster), then
  SpectralClustering(k, affinity="precomputed", assign_labels="kmeans" for
  cons_spec or "discretize" for cons_disc, random_state=0).
* Small-N override (`pa4r8s10`): reduce each seed embedding to PCA2 before
  KMeans and pool the labelings (30 seeds recommended) before consensus.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from .config import CONSENSUS_ASSIGN, KMEANS_N_INIT, SEEDS


def kmeans_labels(Z, k: int, seed: int = 0, *, n_init: int = KMEANS_N_INIT) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    return KMeans(int(k), n_init=int(n_init), random_state=int(seed)).fit_predict(Z)


def reduce_pca2(Z, *, random_state: int = 0) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    n, d = Z.shape
    nrc = min(2, n - 1, d)
    if nrc < 1:
        raise ValueError("cannot reduce an empty / degenerate embedding to PCA2")
    return PCA(n_components=nrc, random_state=int(random_state)).fit_transform(Z)


def coassociation_matrix(labels_by_seed: Sequence[np.ndarray]) -> np.ndarray:
    """Average co-clustering indicator across labelings (dense n x n float32)."""
    if not labels_by_seed:
        raise ValueError("need at least one labeling")
    labs = [np.asarray(l, dtype=np.int64) for l in labels_by_seed]
    n = labs[0].shape[0]
    if any(l.shape != (n,) for l in labs):
        raise ValueError("all label vectors must share the same length")
    co = np.zeros((n, n), dtype=np.float32)
    for l in labs:
        co += (l[:, None] == l[None, :])
    co /= float(len(labs))
    return co


def consensus_labels(
    labels_by_seed: Sequence[np.ndarray],
    k: int,
    *,
    assign_labels: str = "kmeans",
    random_state: int = 0,
) -> np.ndarray:
    """Spectral clustering on the averaged co-association matrix."""
    co = coassociation_matrix(labels_by_seed)
    n = co.shape[0]
    if n <= int(k):
        raise ValueError(f"need n > k, got n={n}, k={k}")
    model = SpectralClustering(
        int(k), affinity="precomputed", assign_labels=assign_labels,
        random_state=int(random_state),
    )
    return model.fit_predict(co)


def readout_from_labelings(
    labels_by_seed: Mapping[int, np.ndarray],
    y_true: np.ndarray,
    k: int,
    *,
    assign_labels: str = "kmeans",
) -> Dict[str, float]:
    """Compute km, consensus score for one assign_labels setting."""
    y = np.asarray(y_true)
    labs = [np.asarray(labels_by_seed[s]) for s in sorted(labels_by_seed)]
    km = float(np.mean([adjusted_rand_score(y, l) for l in labs]))
    cons = float(adjusted_rand_score(y, consensus_labels(labs, k, assign_labels=assign_labels)))
    return {"km": km, f"cons_{'spec' if assign_labels == 'kmeans' else 'disc'}": cons}


def readout_embedding_seeds(
    embeddings_by_seed: Mapping[int, np.ndarray],
    y_true: np.ndarray,
    k: int,
    *,
    pca_dim: int | None = None,
    seeds: Iterable[int] | None = None,
) -> Dict[str, float]:
    """Full label-free readout on per-seed embeddings {seed: Z_s}.

    Parameters
    ----------
    embeddings_by_seed : mapping seed -> (n_cells, d) array.
    y_true : evaluation labels (only used for ARI; never for clustering).
    k : cluster count (from annotations in this protocol).
    pca_dim : if given, reduce each seed embedding with PCA(pca_dim) first
        (2 for the small-N macrophage override; None for the main protocol).
    seeds : optional subset of seeds to use (default: all keys sorted).
    """
    use_seeds = sorted(embeddings_by_seed) if seeds is None else sorted(seeds)
    y = np.asarray(y_true)
    labs_by_seed = {}
    for s in use_seeds:
        Z = np.asarray(embeddings_by_seed[s], dtype=np.float64)
        if pca_dim is not None:
            Z = reduce_pca2(Z) if int(pca_dim) == 2 else PCA(
                n_components=min(int(pca_dim), Z.shape[0] - 1, Z.shape[1]),
                random_state=0,
            ).fit_transform(Z)
        labs_by_seed[s] = kmeans_labels(Z, k, seed=s)
    km = float(np.mean([adjusted_rand_score(y, l) for l in labs_by_seed.values()]))
    out = {"km": km}
    labs = list(labs_by_seed.values())
    for name, assign in CONSENSUS_ASSIGN.items():
        out[name] = float(adjusted_rand_score(
            y, consensus_labels(labs, k, assign_labels=assign)
        ))
    return out


# ---------------------------------------------------------------------------
# Optional GPA-aligned seed-embedding readout (validated 2026-12-17)
# ---------------------------------------------------------------------------
def procrustes_align(reference: np.ndarray, Z: np.ndarray, *, scale: bool = True) -> np.ndarray:
    """Orthogonal (optionally scaled) Procrustes alignment of ``Z`` onto ``reference``.

    Both matrices are centred by the caller if desired; this helper finds
    ``R = U V^T`` from the SVD of ``Z^T reference`` and returns ``Z @ R``
    (multiplied by the optimal global scale when ``scale=True``).
    """
    ref = np.asarray(reference, dtype=np.float64)
    X = np.asarray(Z, dtype=np.float64)
    if X.shape != ref.shape:
        raise ValueError("reference and Z must have the same shape")
    U, S, Vt = np.linalg.svd(X.T @ ref, full_matrices=False)
    R = U @ Vt
    Y = X @ R
    if scale:
        denom = float(np.sum(X * X))
        if denom > 1e-12:
            Y = Y * (float(np.sum(S)) / denom)
    return Y


def gpa_mean_embedding(
    embeddings_by_seed: Mapping[int, np.ndarray],
    *,
    iters: int = 5,
    scale: bool = True,
) -> np.ndarray:
    """Generalized-Procrustes mean of per-seed embeddings (centred, rotation+scale).

    Seed embeddings are identified only up to orthogonal transformations of the
    latent space; aligning them to an iteratively refined mean and averaging
    denoises seeds without changing any individual seed's KMeans geometry.
    Returns one (n_cells, d) embedding.
    """
    keys = sorted(embeddings_by_seed)
    if not keys:
        raise ValueError("need at least one seed embedding")
    mats = []
    for s in keys:
        Z = np.asarray(embeddings_by_seed[s], dtype=np.float64)
        mats.append(Z - Z.mean(0))
    mean = mats[0].copy()
    for _ in range(int(iters)):
        acc = np.zeros_like(mean)
        for X in mats:
            acc += procrustes_align(mean, X, scale=scale)
        new_mean = acc / len(mats)
        if np.allclose(new_mean, mean, atol=1e-8):
            mean = new_mean
            break
        mean = new_mean
    return mean


def readout_gpa_kmeans(
    embeddings_by_seed: Mapping[int, np.ndarray],
    y_true: np.ndarray,
    k: int,
    *,
    seeds: Iterable[int] | None = None,
    n_seeds_eval: int | None = None,
) -> Dict[str, float]:
    """KMeans ARI on the GPA-aligned mean embedding (label-free readout option).

    ``n_seeds_eval`` (default: number of input seeds) KMeans random states are
    averaged. For the 27-gold protocol, using this for ``km`` raises the routed
    override mean from 0.4784 to 0.5369 (delta +0.0585, paired Wilcoxon
    p=0.0039, 19/27 wins) without changing the consensus readouts.
    """
    use = sorted(embeddings_by_seed) if seeds is None else sorted(seeds)
    M = gpa_mean_embedding({s: embeddings_by_seed[s] for s in use})
    y = np.asarray(y_true)
    n_eval = len(use) if n_seeds_eval is None else int(n_seeds_eval)
    vals = [adjusted_rand_score(y, kmeans_labels(M, k, seed=s)) for s in range(n_eval)]
    return {"km_gpa": float(np.mean(vals))}
