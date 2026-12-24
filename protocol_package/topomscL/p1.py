"""Reference implementations of the P1-7 / P1-9 / P1-10 implementable specs.

P1-7  geometry-anchor decoupling:
  * `soft_knn_affinity` / `geometry_anchor_loss_numpy` (and optional torch
    version) give an always-on, label-free input-geometry term that does not
    depend on `lam_nh` or on a learned NeighborHead.
  * `lam_schedule` provides a continuous lambda(t) curriculum 0 -> lam_max.
P1-9  scalable consensus readout + automatic k:
  * `sparse_knn_coassociation` builds an O(N * m * seeds) sparse co-association
    graph from per-seed embeddings + labelings (for 30k-100k cells).
  * `cluster_sparse_consensus` clusters the sparse graph.
  * `auto_k_silhouette` gives a label-free k grid diagnostic on PC2.
P1-10 direction-field robustness:
  * `perturb_direction` (noise / flip / shuffle), `direction_rank_correlation`.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from .config import KMEANS_N_INIT
from .readout import coassociation_matrix, kmeans_labels


# =====================================================================
# P1-7  geometry anchor
# =====================================================================
def input_knn_indices(X, k: int = 15, *, include_self: bool = False) -> np.ndarray:
    """Exact kNN indices in input feature space X (Euclidean)."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    k = min(int(k), n - 1)
    n_query = k + 1 if not include_self else k
    nn = NearestNeighbors(n_neighbors=n_query).fit(X)
    idx = nn.kneighbors(X, return_distance=False)
    if include_self:
        return idx[:, :k]
    # drop self (first column) robustly
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        row = [j for j in idx[i] if j != i][:k]
        if len(row) < k:
            row += [j for j in idx[i] if j != i][: k - len(row)]
        out[i] = row
    return out


def soft_knn_affinity(X, k: int = 15, *, bandwidth_scale: float = 1.0) -> sparse.csr_matrix:
    """Row-normalized soft kNN affinity (label-free input geometry).

    Local Gaussian kernel with bandwidth = distance to the k-th neighbor.
    Symmetrized with max and diagonal removed; rows sum to 1.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    k = min(int(k), n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    dist, idx = dist[:, 1:], idx[:, 1:]
    sigma = np.maximum(dist[:, -1:], 1e-8) * bandwidth_scale
    w = np.exp(-(dist ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    rows = np.repeat(np.arange(n), k)
    cols = idx.reshape(-1)
    S = sparse.csr_matrix((w.reshape(-1), (rows, cols)), shape=(n, n))
    S = S.maximum(S.T)
    S.setdiag(0.0)
    S.eliminate_zeros()
    deg = np.asarray(S.sum(axis=1)).reshape(-1)
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg) @ S


def geometry_anchor_loss_numpy(
    Z,
    X,
    *,
    k: int = 15,
    temperature: float = 0.1,
    negative_samples: int = 8,
    seed: int = 0,
) -> float:
    """NumPy reference of a label-free geometry-anchor InfoNCE loss.

    Positives = input-space kNN of each cell; negatives = random other cells.
    Lower is better: it is minimized when embedding-space neighbors match
    input-space neighbors.  In training, minimise E[L_geo] jointly with the
    existing topology objective (does not touch `--lam_nh`).
    """
    Z = np.asarray(Z, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = Z.shape[0]
    if n < k + 2:
        raise ValueError("n must exceed k + 2")
    knn = input_knn_indices(X, k)
    rng = np.random.default_rng(seed)
    neg = rng.integers(0, n, size=(n, int(negative_samples)))
    Z2 = np.sum(Z * Z, axis=1)
    losses = []
    temp = float(temperature)
    for i in range(n):
        pos = np.sum((Z[i] - Z[knn[i]]) ** 2, axis=1)
        ngs = np.sum((Z[i] - Z[neg[i]]) ** 2, axis=1)
        logits = np.concatenate([-pos, -ngs]) / temp
        logits -= logits.max()
        log_probs = logits - np.log(np.exp(logits).sum())
        losses.append(-np.mean(log_probs[:k]))
    return float(np.mean(losses))


def geometry_anchor_loss_torch(
    z,
    x,
    *,
    k: int = 15,
    temperature: float = 0.1,
    negative_samples: int = 8,
    generator=None,
):
    """Differentiable geometry-anchor loss (requires torch; lazy import).

    `z` (n,d) embedding, `x` (n,d) fixed input PCA features.
    """
    import torch  # optional dependency
    import torch.nn.functional as F

    n = z.shape[0]
    with torch.no_grad():
        xn = x.detach().cpu().numpy()
        knn = torch.as_tensor(input_knn_indices(xn, k), device=z.device)
        neg = torch.randint(0, n, (n, int(negative_samples)), device=z.device, generator=generator)
    pos_d2 = torch.sum((z.unsqueeze(1) - z[knn]) ** 2, dim=-1)          # n,k
    neg_d2 = torch.sum((z.unsqueeze(1) - z[neg]) ** 2, dim=-1)          # n,m
    logits = torch.cat([-pos_d2, -neg_d2], dim=1) / temperature
    log_probs = F.log_softmax(logits, dim=1)[:, :k]
    return -log_probs.mean()


def lam_schedule(
    step: int,
    total_steps: int,
    *,
    lam_max: float = 5.0,
    mode: str = "cosine",
    warmup_frac: float = 0.0,
) -> float:
    """Continuous lambda(t) curriculum replacing binary {0, 5} lam_nh values."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    denom = max(int(total_steps) - 1, 1)
    t = float(np.clip(int(step) / denom, 0.0, 1.0))
    w = float(np.clip(warmup_frac, 0.0, 0.9))
    if w > 0:
        if t <= w:
            return 0.0
        t = (t - w) / (1.0 - w)
    if mode == "constant":
        return float(lam_max)
    if mode == "linear":
        return float(lam_max * t)
    if mode == "cosine":
        return float(lam_max * 0.5 * (1.0 - np.cos(np.pi * t)))
    raise ValueError(f"unknown mode {mode!r}")


# =====================================================================
# P1-9  scalable sparse consensus + automatic k
# =====================================================================
def sparse_knn_coassociation_from_neighbors(
    labels_by_seed: Sequence[np.ndarray],
    neighbor_indices_by_seed: Sequence[np.ndarray],
    n: int,
    *,
    include_diag: bool = True,
) -> sparse.csr_matrix:
    """Sparse co-association graph from per-seed labels + precomputed neighbors.

    Edge weight = (number of seeds where j is in i's neighbor list AND labels
    agree) / (n_seeds * m).  Entries are at most O(N*m*seeds) non-zeros.
    """
    if len(labels_by_seed) != len(neighbor_indices_by_seed):
        raise ValueError("labels and neighbor lists must have the same number of seeds")
    S = len(labels_by_seed)
    rows_all, cols_all, data_all = [], [], []
    for labs, nbr in zip(labels_by_seed, neighbor_indices_by_seed):
        labs = np.asarray(labs)
        nbr = np.asarray(nbr, dtype=np.int64)
        if labs.shape[0] != n or nbr.shape[0] != n:
            raise ValueError("inconsistent n")
        m = nbr.shape[1]
        rows = np.repeat(np.arange(n), m)
        cols = nbr.reshape(-1)
        same = (labs[rows] == labs[cols]).astype(np.float32)
        keep = same > 0
        rows_all.append(rows[keep])
        cols_all.append(cols[keep])
        data_all.append(same[keep] / (S * max(m, 1)))
    r = np.concatenate(rows_all) if rows_all else np.array([], dtype=np.int64)
    c = np.concatenate(cols_all) if cols_all else np.array([], dtype=np.int64)
    d = np.concatenate(data_all) if data_all else np.array([], dtype=np.float32)
    A = sparse.csr_matrix((d, (r, c)), shape=(n, n), dtype=np.float32)
    A = A.maximum(A.T)
    if include_diag:
        A = A + sparse.eye(n, format="csr", dtype=np.float32)
        A = A.tocsr()
    return A


def _knn_from_embeddings(Z, m: int) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    m = min(int(m), n - 1)
    nn = NearestNeighbors(n_neighbors=m + 1).fit(Z)
    _, idx = nn.kneighbors(Z)
    out = np.empty((n, m), dtype=np.int64)
    for i in range(n):
        row = [j for j in idx[i] if j != i][:m]
        if len(row) < m:
            row += [j for j in idx[i] if j != i][: m - len(row)]
        out[i] = row
    return out


def sparse_knn_coassociation(
    embeddings_by_seed: Mapping[int, np.ndarray],
    labels_by_seed: Mapping[int, np.ndarray],
    *,
    n_neighbors: int = 15,
    include_diag: bool = True,
) -> sparse.csr_matrix:
    """Sparse KNN consensus graph for large N (replaces dense O(N^2))."""
    seeds = sorted(labels_by_seed)
    if not seeds:
        raise ValueError("empty labels_by_seed")
    n = np.asarray(labels_by_seed[seeds[0]]).shape[0]
    labs = [np.asarray(labels_by_seed[s]) for s in seeds]
    nbrs = [_knn_from_embeddings(embeddings_by_seed[s], n_neighbors) for s in seeds]
    return sparse_knn_coassociation_from_neighbors(labs, nbrs, n, include_diag=include_diag)


def cluster_sparse_consensus(
    affinity: sparse.spmatrix,
    k: int,
    *,
    assign_labels: str = "kmeans",
    random_state: int = 0,
) -> np.ndarray:
    """Spectral clustering on a sparse precomputed affinity (with fallback)."""
    from sklearn.cluster import SpectralClustering
    from sklearn.manifold import spectral_embedding

    # Efficient sparse path: top-k eigenvectors of D^-1/2 A D^-1/2 via ARPACK.
    # sklearn's SpectralClustering on sparse precomputed graphs slows down heavily
    # at N>=10k; this path is equivalent (normalized spectral embedding) and scales
    # to N=30k in seconds (see P1-9 benchmark).
    if sparse.issparse(affinity) and affinity.shape[0] >= 2000:
        try:
            from scipy.sparse.linalg import eigsh
            A = sparse.csr_matrix(affinity, dtype=np.float64)
            n = A.shape[0]
            deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
            inv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
            D = sparse.diags(inv)
            M = (D @ A @ D).tocsr()
            kk = min(int(k), n - 2)
            vals, vecs = eigsh(M, k=kk, which="LA", tol=1e-5, maxiter=5000)
            order = np.argsort(-vals)
            emb = vecs[:, order]
            if assign_labels == "discretize":
                try:
                    from sklearn.cluster._spectral import discretize
                    return discretize(emb, random_state=int(random_state))
                except Exception:
                    pass
            return KMeans(int(k), n_init=KMEANS_N_INIT,
                          random_state=int(random_state)).fit_predict(emb)
        except Exception:
            pass

    try:
        return SpectralClustering(
            int(k), affinity="precomputed", assign_labels=assign_labels,
            random_state=int(random_state),
        ).fit_predict(affinity)
    except Exception:
        emb = spectral_embedding(
            affinity, n_components=int(k), random_state=int(random_state),
            norm_laplacian=True, drop_first=False,
        )
        return KMeans(int(k), n_init=KMEANS_N_INIT, random_state=int(random_state)).fit_predict(emb)


def sparse_consensus_labels(
    embeddings_by_seed: Mapping[int, np.ndarray],
    labels_by_seed: Mapping[int, np.ndarray],
    k: int,
    *,
    n_neighbors: int = 15,
    assign_labels: str = "kmeans",
) -> np.ndarray:
    A = sparse_knn_coassociation(
        embeddings_by_seed, labels_by_seed, n_neighbors=n_neighbors
    )
    return cluster_sparse_consensus(A, k, assign_labels=assign_labels)


def auto_k_silhouette(
    X,
    ks: Iterable[int] = tuple(range(2, 11)),
    *,
    use_pc2: bool = True,
    random_state: int = 0,
) -> pd.DataFrame:
    """Label-free silhouette grid over candidate k (PC2 representation)."""
    X = np.asarray(X, dtype=np.float64)
    if use_pc2:
        nrc = min(2, X.shape[0] - 1, X.shape[1])
        X = PCA(n_components=nrc, random_state=random_state).fit_transform(X)
    rows = []
    for k in ks:
        k = int(k)
        if k >= X.shape[0]:
            continue
        lab = KMeans(k, n_init=KMEANS_N_INIT, random_state=random_state).fit_predict(X)
        try:
            s = float(silhouette_score(X, lab))
        except Exception:
            s = float("nan")
        rows.append({"k": k, "silhouette": s})
    df = pd.DataFrame(rows)
    df.attrs["best_k"] = int(df.loc[df["silhouette"].idxmax(), "k"]) if len(df) else None
    return df


# =====================================================================
# P1-10  direction-field robustness
# =====================================================================
def perturb_direction(
    direction,
    mode: str = "noise",
    level: float = 0.1,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Return a perturbed copy of a cell-level direction field.

    mode: 'noise'   additive Gaussian noise with sd = level * std(direction)
          'flip'    reverse the ordering (max + min - d)
          'shuffle' random permutation of cell-level direction values
    """
    d = np.asarray(direction, dtype=np.float64).copy()
    rng = np.random.default_rng(seed)
    sd = float(np.std(d))
    if mode == "noise":
        return d + float(level) * (sd if sd > 0 else 1.0) * rng.standard_normal(d.shape)
    if mode == "flip":
        return float(np.max(d) + np.min(d)) - d
    if mode == "shuffle":
        return d[rng.permutation(d.shape[0])]
    raise ValueError(f"unknown mode {mode!r}")


def direction_rank_correlation(d_orig, d_perturbed) -> float:
    """Spearman rank correlation between original and perturbed direction."""
    return float(spearmanr(np.asarray(d_orig, dtype=float), np.asarray(d_perturbed, dtype=float))[0])


def direction_robustness_grid(direction, levels=(0.1, 0.3, 0.6), *, seed: int = 0) -> pd.DataFrame:
    rows = []
    for mode in ("noise", "flip", "shuffle"):
        lvls = levels if mode == "noise" else (None,)
        for lv in lvls:
            p = perturb_direction(direction, mode, 0.1 if lv is None else lv, seed=seed)
            rows.append({
                "mode": mode, "level": lv,
                "spearman": direction_rank_correlation(direction, p),
                "perturbed_sd": float(np.std(p)),
            })
    return pd.DataFrame(rows)
