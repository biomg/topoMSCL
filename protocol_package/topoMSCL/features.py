"""Cluster-count-guided routing feature `pc2_sil`.

Definition (no cell-level labels, no direction field; uses annotated k):
    X centered -> PCA(32) -> PCA(2) -> KMeans(k, n_init=20, random_state=0)
    -> silhouette coefficient of the 2-D partition.
"""
from __future__ import annotations

from typing import Union

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .config import KMEANS_N_INIT, PC2_DIM, PC2_KMEANS_SEED, PC2_PCA_DIM


def _to_dense_float32(X) -> np.ndarray:
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def pc2_sil_from_expression(X, k: int) -> float:
    """Compute `pc2_sil` from a cells x genes expression matrix.

    Matches the reference implementation used for the 27-gold feature table:
    centered expression, `PCA(n_components=min(32, n-1, d), random_state=0)`,
    `PCA(2, random_state=0)`, `KMeans(k, n_init=20, random_state=0)` and the
    silhouette score.
    """
    X = _to_dense_float32(X)
    n, d = X.shape
    k = int(k)
    if n < 3:
        raise ValueError(f"need at least 3 cells, got {n}")
    if not (2 <= k <= n - 1):
        raise ValueError(f"k must satisfy 2 <= k <= n-1, got k={k}, n={n}")
    Xc = X - X.mean(0, keepdims=True)
    nc = min(PC2_PCA_DIM, n - 1, d)
    Zp = PCA(n_components=nc, random_state=PC2_KMEANS_SEED).fit_transform(Xc)
    n2 = min(PC2_DIM, Zp.shape[1], n - 1)
    Z2 = PCA(n_components=n2, random_state=PC2_KMEANS_SEED).fit_transform(Zp)
    labels = KMeans(k, n_init=KMEANS_N_INIT, random_state=PC2_KMEANS_SEED).fit_predict(Z2)
    return float(silhouette_score(Z2, labels))


def pc2_sil_from_h5ad(path: Union[str, "object"], k: int, *, layer: str | None = None) -> float:
    """Compute `pc2_sil` directly from an `.h5ad` file (requires `scanpy`)."""
    import scanpy as sc  # lazy optional dependency

    ad = sc.read_h5ad(str(path))
    if layer is not None:
        X = ad.layers[layer]
    else:
        X = ad.X
    return pc2_sil_from_expression(X, k)


def pc2_sil_feature_table(features: pd.DataFrame, raw_dir, *, k_col: str = "k") -> pd.DataFrame:
    """Fill/verify `pc2_sil` for every dataset in `features` from raw h5ad files."""
    from pathlib import Path

    out = features.copy()
    vals = []
    for ds, row in out.iterrows():
        p = Path(raw_dir) / f"{ds}.h5ad"
        if not p.exists():
            raise FileNotFoundError(p)
        vals.append(pc2_sil_from_h5ad(p, int(row[k_col])))
    out["pc2_sil"] = vals
    return out
