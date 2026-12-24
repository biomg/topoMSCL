# -*- coding: utf-8 -*-
import numpy as np
import pytest
from scipy import sparse

from topomscL.features import pc2_sil_from_expression


def _blobs(n_per=40, d=10, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]])
    blocks = []
    for c in centers:
        b = rng.normal(0, 0.3, size=(n_per, d))
        b[:, :3] += c
        blocks.append(b)
    return np.vstack(blocks)


def test_pc2_sil_basic_and_deterministic():
    X = _blobs()
    v1 = pc2_sil_from_expression(X, 3)
    v2 = pc2_sil_from_expression(X, 3)
    assert np.isfinite(v1)
    assert -1.0 <= v1 <= 1.0
    assert v1 == v2
    assert v1 > 0.5


def test_pc2_sil_center_invariance_and_sparse():
    X = _blobs(seed=1)
    v = pc2_sil_from_expression(X, 3)
    v_shift = pc2_sil_from_expression(X + 100.0, 3)
    assert np.isclose(v, v_shift, atol=1e-5)
    v_sparse = pc2_sil_from_expression(sparse.csr_matrix(X), 3)
    assert np.isclose(v, v_sparse, atol=1e-6)


def test_pc2_sil_invalid_k():
    X = _blobs(n_per=5)
    with pytest.raises(ValueError):
        pc2_sil_from_expression(X, 1)
    with pytest.raises(ValueError):
        pc2_sil_from_expression(X, X.shape[0])
