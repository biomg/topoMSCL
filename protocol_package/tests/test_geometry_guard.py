import numpy as np

from topoMSCL.geometry_guard import (
    blend_embedding,
    density_equalized_pca,
    density_equalized_residual_fusion,
    geometry_guard,
    kmeans_silhouette,
    orthogonal_residual_fusion,
    pca_residual_fusion,
    procrustes_seed_ensemble,
    select_blend_weight,
)


def _clusters():
    rng = np.random.RandomState(7)
    return np.vstack([
        rng.normal(loc, 0.08, size=(40, 2))
        for loc in [(-3.0, -3.0), (0.0, 3.0), (3.0, -3.0)]
    ])


def test_guard_retains_better_learned_geometry():
    learned = _clusters()
    rng = np.random.RandomState(11)
    pca = rng.normal(size=learned.shape)
    result = geometry_guard(pca, learned, 3)
    assert result["selected"] == "topoMSCL"
    assert result["learned_silhouette"] > result["pca32_silhouette"]
    assert result["embedding"] is learned


def test_guard_falls_back_when_learning_damages_geometry():
    pca = _clusters()
    rng = np.random.RandomState(11)
    learned = rng.normal(size=pca.shape)
    result = geometry_guard(pca, learned, 3)
    assert result["selected"] == "PCA32"
    assert result["pca32_silhouette"] > result["learned_silhouette"]
    assert result["embedding"] is pca


def test_large_input_is_deterministically_subsampled():
    rng = np.random.RandomState(3)
    z = rng.normal(size=(80, 3))
    a = kmeans_silhouette(z, 2, max_cells=40)
    b = kmeans_silhouette(z, 2, max_cells=40)
    assert a == b


def test_blend_endpoints_are_pure_representations():
    pca = _clusters()
    learned = pca + np.random.RandomState(5).normal(0, 0.01, size=pca.shape)
    p0 = blend_embedding(pca, learned, 0.0)
    p1 = blend_embedding(pca, learned, 1.0)
    # standardized, so equality is up to sign per column
    np.testing.assert_allclose(np.abs(p0), np.abs((pca - pca.mean(0)) / (pca.std(0) + 1e-12)), atol=1e-8)
    z = learned[:, :2]
    np.testing.assert_allclose(np.abs(p1), np.abs((z - z.mean(0)) / (z.std(0) + 1e-12)), atol=1e-8)


def test_blend_weight_out_of_range_raises():
    pca = _clusters()
    try:
        blend_embedding(pca, pca, 1.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError for w > 1")


def test_select_blend_weight_prefers_cleaner_side():
    clean = _clusters()
    rng = np.random.RandomState(9)
    noisy = rng.normal(size=clean.shape)
    out = select_blend_weight(noisy, clean, 3, grid=[0.0, 0.5, 1.0])
    assert out["w_star"] == 1.0
    assert out["silhouettes"][1.0] > out["silhouettes"][0.0]


def test_select_blend_weight_falls_back_to_pca_when_learned_degrades():
    clean = _clusters()
    rng = np.random.RandomState(9)
    noisy = rng.normal(size=clean.shape)
    out = select_blend_weight(clean, noisy, 3, grid=[0.0, 0.5, 1.0])
    assert out["w_star"] == 0.0



def test_pca_residual_fusion_is_scale_invariant_and_alpha_zero_is_pca():
    pca = _clusters()
    learned = pca * 100.0 + np.random.RandomState(2).normal(0, 0.1, size=pca.shape)
    fused = pca_residual_fusion(pca, learned, alpha=0.0, mode="add")
    rms = np.sqrt(np.mean(np.sum(pca ** 2, axis=1)))
    np.testing.assert_allclose(fused, pca / rms, atol=1e-10)
    # scaling learned by a large factor does not change the normalized result
    fused2 = pca_residual_fusion(pca, learned * 7.0, alpha=0.25, mode="add")
    fused3 = pca_residual_fusion(pca, learned, alpha=0.25, mode="add")
    np.testing.assert_allclose(fused2, fused3, atol=1e-10)


def test_pca_residual_fusion_concat_keeps_extra_dims_and_rejects_bad_args():
    rng = np.random.RandomState(4)
    pca = rng.normal(size=(30, 4))
    learned = rng.normal(size=(30, 6))
    assert pca_residual_fusion(pca, learned, alpha=0.5, mode="concat").shape == (30, 10)
    assert pca_residual_fusion(pca, learned, alpha=0.5, mode="add").shape == (30, 4)
    for kwargs in (dict(alpha=-0.1), dict(mode="bad")):
        try:
            pca_residual_fusion(pca, learned, **kwargs)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for " + str(kwargs))


def test_orthogonal_residual_fusion_removes_pca_aligned_component():
    rng = np.random.RandomState(12)
    pca = rng.normal(size=(60, 4))
    q, _ = np.linalg.qr(pca / np.sqrt(np.mean(np.sum(pca ** 2, axis=1))))
    aligned = q @ rng.normal(size=(4, 4))
    out = orthogonal_residual_fusion(pca, aligned, alpha=0.25)
    rms = np.sqrt(np.mean(np.sum(pca ** 2, axis=1)))
    # aligned component contributes nothing; residual is at the 1e-12 RMS floor
    np.testing.assert_allclose(out, pca / rms, atol=1e-3)
    # with a genuine orthogonal residual, injected structure is non-trivial and scale-invariant
    ortho = rng.normal(size=pca.shape)
    ortho -= q @ (q.T @ ortho)
    learned = aligned + ortho
    a = orthogonal_residual_fusion(pca, learned, alpha=0.25)
    b = orthogonal_residual_fusion(pca, learned * 13.0, alpha=0.25)
    np.testing.assert_allclose(a, b, atol=1e-10)
    assert np.linalg.norm(a - pca / rms) > 0.1


def test_procrustes_seed_ensemble_is_orthogonal_invariant():
    rng = np.random.RandomState(6)
    z = rng.normal(size=(40, 5))
    u, _, vt = np.linalg.svd(rng.normal(size=(5, 5)))
    rot = u @ vt
    ens = procrustes_seed_ensemble([z, z @ rot + 0.01 * rng.normal(size=z.shape)])
    assert ens.shape == z.shape
    # after Procrustes alignment the rotated seed matches z, so the mean is near z
    assert np.mean(np.abs(ens - z)) < 0.02


def test_density_equalized_pca_expands_sparse_minority():
    rng = np.random.RandomState(21)
    major = rng.normal(loc=0.0, scale=0.05, size=(200, 3))
    minor = rng.normal(loc=4.0, scale=0.4, size=(20, 3))
    p = np.vstack([major, minor])
    pc = p - p.mean(0, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(pc ** 2, axis=1)))
    np.testing.assert_allclose(density_equalized_pca(p, gamma=0.0), pc / rms, atol=1e-10)
    e = density_equalized_pca(p)
    # minority cluster occupies a larger share of total squared radius after equalization
    before = np.sum((minor - p.mean(0)) ** 2) / np.sum((p - p.mean(0)) ** 2)
    after = np.sum(e[200:] ** 2) / np.sum(e ** 2)
    assert after > before
    for kwargs in (dict(knn=0), dict(gamma=-0.1)):
        try:
            density_equalized_pca(p, **kwargs)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for " + str(kwargs))


def test_density_equalized_residual_fusion_is_scale_invariant():
    rng = np.random.RandomState(23)
    p = rng.normal(size=(60, 4))
    e = density_equalized_pca(p)
    q, _ = np.linalg.qr(e)
    ortho = rng.normal(size=p.shape)
    ortho -= q @ (q.T @ ortho)
    learned = ortho + q @ rng.normal(size=(4, 4))
    a = density_equalized_residual_fusion(p, learned)
    b = density_equalized_residual_fusion(p, learned * 17.0)
    np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(density_equalized_residual_fusion(p, learned, alpha=0.0), e, atol=1e-10)
    assert np.linalg.norm(a - e) > 0.1
