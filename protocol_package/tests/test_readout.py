# -*- coding: utf-8 -*-
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from topoMSCL.readout import (
    coassociation_matrix, consensus_labels, kmeans_labels, readout_embedding_seeds,
    readout_from_labelings, reduce_pca2,
)


def _toy_embeddings(n_per=20, d=6, seeds=(0, 1, 2), noise=0.15):
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [4, 0], [0, 4]])
    blocks = [np.hstack([c + rng.normal(0, noise, size=(n_per, 2)),
                         rng.normal(0, noise, size=(n_per, d - 2))]) for c in centers]
    X = np.vstack(blocks)
    y = np.repeat([0, 1, 2], n_per)
    embs = {s: X + np.random.default_rng(100 + s).normal(0, noise, size=X.shape) for s in seeds}
    return embs, y


def test_kmeans_labels_deterministic():
    embs, y = _toy_embeddings()
    a = kmeans_labels(embs[0], 3, seed=0)
    b = kmeans_labels(embs[0], 3, seed=0)
    assert np.array_equal(a, b)
    assert adjusted_rand_score(y, a) > 0.9


def test_coassociation_properties():
    embs, y = _toy_embeddings()
    labs = [kmeans_labels(embs[s], 3, s) for s in sorted(embs)]
    co = coassociation_matrix(labs)
    n = len(y)
    assert co.shape == (n, n)
    assert np.allclose(co, co.T)
    assert np.allclose(np.diag(co), 1.0)
    assert co.min() >= 0.0 and co.max() <= 1.0


def test_consensus_and_full_readout():
    embs, y = _toy_embeddings()
    labs = [kmeans_labels(embs[s], 3, s) for s in sorted(embs)]
    for assign in ("kmeans", "discretize"):
        pred = consensus_labels(labs, 3, assign_labels=assign)
        assert pred.shape == y.shape
        assert adjusted_rand_score(y, pred) > 0.85
    out = readout_embedding_seeds(embs, y, 3)
    assert set(out) == {"km", "cons_spec", "cons_disc"}
    assert all(v > 0.8 for v in out.values())
    out2 = readout_embedding_seeds(embs, y, 3, pca_dim=2)
    assert set(out2) == {"km", "cons_spec", "cons_disc"}
    assert all(v > 0.8 for v in out2.values())


def test_readout_from_labelings():
    embs, y = _toy_embeddings()
    labs = {s: kmeans_labels(embs[s], 3, s) for s in sorted(embs)}
    out = readout_from_labelings(labs, y, 3)
    assert set(out) == {"km", "cons_spec"}
    assert out["km"] == pytest.approx(out["cons_spec"], abs=0.5)


def test_reduce_pca2_shape():
    embs, _ = _toy_embeddings()
    z2 = reduce_pca2(embs[0])
    assert z2.shape == (embs[0].shape[0], 2)


def test_gpa_readout_recovers_rotated_seeds():
    from topoMSCL.readout import gpa_mean_embedding, procrustes_align, readout_gpa_kmeans

    rng = np.random.default_rng(7)
    n_per, d = 25, 6
    centers = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]])
    base = np.vstack([
        np.hstack([c + rng.normal(0, 0.25, size=(n_per, 3)),
                   rng.normal(0, 0.25, size=(n_per, d - 3))])
        for c in centers
    ])
    y = np.repeat([0, 1, 2], n_per)
    embs = {}
    for s in range(6):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        embs[s] = base @ Q + rng.normal(0, 0.08, size=base.shape)

    # alignment removes a known rotation when scale is off
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Zrot = base @ Q
    rec = procrustes_align(base, Zrot, scale=False)
    assert np.linalg.norm(rec - base) <= np.linalg.norm(Zrot - base) + 1e-6

    M = gpa_mean_embedding(embs, iters=5, scale=True)
    assert M.shape == base.shape
    out = readout_gpa_kmeans(embs, y, 3)
    assert set(out) == {"km_gpa"}
    assert out["km_gpa"] > 0.85
