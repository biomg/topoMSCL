# -*- coding: utf-8 -*-
import numpy as np
import pytest
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from topoMSCL.p1 import (
    auto_k_silhouette, cluster_sparse_consensus, direction_rank_correlation,
    direction_robustness_grid, geometry_anchor_loss_numpy, input_knn_indices,
    lam_schedule, perturb_direction, soft_knn_affinity,
    sparse_consensus_labels, sparse_knn_coassociation,
    sparse_knn_coassociation_from_neighbors,
)
from topoMSCL.readout import kmeans_labels


def test_soft_knn_affinity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    S = soft_knn_affinity(X, k=8)
    assert sparse.issparse(S)
    assert S.shape == (60, 60)
    assert S.nnz <= 60 * 8 * 2
    row_sums = np.asarray(S.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 1.0, atol=1e-5)
    assert np.allclose(S.diagonal(), 0.0)


def test_geometry_anchor_loss_prefers_aligned_embedding():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(70, 6))
    idx = input_knn_indices(X, 6)
    assert idx.shape == (70, 6)
    assert all(i not in idx[i] for i in range(70))
    loss_aligned = geometry_anchor_loss_numpy(X, X, k=6, seed=0)
    Z_bad = rng.normal(size=X.shape) * 10
    loss_bad = geometry_anchor_loss_numpy(Z_bad, X, k=6, seed=0)
    assert np.isfinite(loss_aligned) and np.isfinite(loss_bad)
    assert loss_aligned < loss_bad
    assert loss_aligned == geometry_anchor_loss_numpy(X, X, k=6, seed=0)


def test_geometry_anchor_torch_optional():
    torch = pytest.importorskip("torch")
    from topoMSCL.p1 import geometry_anchor_loss_torch
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    z = torch.tensor(X, requires_grad=True)
    x = torch.tensor(X)
    loss = geometry_anchor_loss_torch(z, x, k=4, negative_samples=4)
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_lam_schedule():
    assert lam_schedule(0, 100, mode="linear") == 0.0
    assert abs(lam_schedule(99, 100, mode="linear") - 5.0) < 1e-9
    vals = [lam_schedule(i, 50, mode="cosine") for i in range(50)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
    assert lam_schedule(10, 100, mode="constant", lam_max=3.0) == 3.0
    assert lam_schedule(0, 100, mode="linear", warmup_frac=0.2) == 0.0
    with pytest.raises(ValueError):
        lam_schedule(1, 10, mode="bogus")


def _toy():
    rng = np.random.default_rng(3)
    n_per, d = 25, 5
    centers = np.array([[0, 0], [5, 0], [0, 5]])
    X = np.vstack([np.hstack([c + rng.normal(0, 0.2, size=(n_per, 2)),
                              rng.normal(0, 0.2, size=(n_per, d - 2))]) for c in centers])
    y = np.repeat([0, 1, 2], n_per)
    embs = {s: X + rng.normal(0, 0.1, size=X.shape) for s in range(3)}
    labs = {s: kmeans_labels(embs[s], 3, s) for s in embs}
    return embs, labs, y


def test_sparse_coassociation_and_clustering():
    embs, labs, y = _toy()
    A = sparse_knn_coassociation(embs, labs, n_neighbors=10)
    assert sparse.issparse(A)
    assert A.shape == (len(y), len(y))
    assert A.nnz < len(y) ** 2
    assert abs(A - A.T).nnz == 0
    assert np.allclose(A.diagonal(), 1.0)
    assert A.data.min() >= 0 and A.data.max() <= 1.0 + 1e-6
    for assign in ("kmeans", "discretize"):
        pred = sparse_consensus_labels(embs, labs, 3, n_neighbors=10, assign_labels=assign)
        assert pred.shape == y.shape
        assert adjusted_rand_score(y, pred) > 0.75
    pred2 = cluster_sparse_consensus(A, 3)
    assert pred2.shape == y.shape


def test_sparse_from_neighbors_matches_shape():
    embs, labs, y = _toy()
    n = len(y)
    labs_list = [labs[s] for s in sorted(labs)]
    nbrs = [np.tile(np.arange(n).reshape(-1, 1), (1, 4)) * 0 for _ in labs_list]
    # identity-ish neighbors (excluding self not required for shape test)
    A = sparse_knn_coassociation_from_neighbors(labs_list, nbrs, n)
    assert sparse.issparse(A) and A.shape == (n, n)


def test_auto_k_silhouette_finds_three():
    embs, labs, y = _toy()
    df = auto_k_silhouette(embs[0], ks=range(2, 7), use_pc2=False)
    assert list(df.columns) == ["k", "silhouette"]
    assert df.attrs["best_k"] == 3


def test_direction_perturbation():
    rng = np.random.default_rng(4)
    d = np.sort(rng.normal(size=100))
    p1 = perturb_direction(d, "noise", 0.1, seed=7)
    p2 = perturb_direction(d, "noise", 0.1, seed=7)
    assert np.array_equal(p1, p2)
    assert len(p1) == len(d)
    assert direction_rank_correlation(d, p1) > 0.8
    flip = perturb_direction(d, "flip")
    assert direction_rank_correlation(d, flip) < -0.99
    shuf = perturb_direction(d, "shuffle", seed=1)
    assert np.array_equal(np.sort(shuf), np.sort(d))
    grid = direction_robustness_grid(d)
    assert set(grid["mode"]) == {"noise", "flip", "shuffle"}
    with pytest.raises(ValueError):
        perturb_direction(d, "nope")
