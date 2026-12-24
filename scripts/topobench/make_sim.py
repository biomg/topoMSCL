# -*- coding: utf-8 -*-
"""Generate dyngen-style topology skeletons with controlled nuisance factors.

This is a lightweight Python fallback for Phase 0 (fast, deterministic, with
ground-truth roles). The R/dyngen generator is kept separately and should be
used for the final paper-grade benchmark.

Topologies: branch (trifurcating), loop (cycle), converge (bifurcating+converging).
Outputs h5ad with:
  obs: cell_type / stage_code / pseudotime / direction / role / branch_id
  layers: counts
  X: log1p(counts / sf * median_lib)
"""
import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse


def _zinb_counts(rng, mu, dropout, disp=20.0):
    lam = rng.gamma(shape=disp, scale=mu / disp)
    cnt = rng.poisson(lam).astype(np.float32)
    keep = rng.random(cnt.shape) > (dropout * np.exp(-mu / 30.0))
    return (cnt * keep).astype(np.float32)


def simulate(topology, n_cells, n_genes, sparsity, noise, seed, n_arms=3):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, n_cells).astype(np.float32)
    branch = rng.integers(0, n_arms, n_cells).astype(np.int32)

    if topology == 'loop':
        theta = rng.uniform(-np.pi, np.pi, n_cells).astype(np.float32)
        direction = theta
        base = np.sin(theta)[:, None] * np.linspace(-2, 2, n_genes)[None, :]
        base += np.cos(theta)[:, None] * np.linspace(2, -2, n_genes)[None, :]
        cell_type = np.digitize(theta, np.linspace(-np.pi, np.pi, 4)[1:-1]).astype(str)
        role = np.zeros(n_cells, dtype=np.int32)
    elif topology == 'branch':
        direction = t.copy()
        # trunk shared program + arm-specific programs after split at t=0.35
        base = t[:, None] * np.linspace(-1.5, 1.5, n_genes)[None, :]
        for b in range(n_arms):
            sel = (branch == b) & (t > 0.35)
            base[sel] += (t[sel, None] - 0.35) * np.sin(
                np.linspace(0, np.pi * (b + 1), n_genes))[None, :] * 3.0
        cell_type = np.array(['trunk' if x <= 0.35 else 'arm%d' % b
                              for x, b in zip(t, branch)])
        role = (np.abs(t - 0.35) < 0.06).astype(np.int32)
    elif topology == 'converge':
        direction = t.copy()
        base = np.zeros((n_cells, n_genes), dtype=np.float32)
        for b in range(n_arms):
            sel = branch == b
            base[sel] += np.cos(np.linspace(0, np.pi * (b + 1), n_genes))[None, :] * \
                np.minimum(t[sel, None] / 0.65, 1.0) * 3.0
        merge = t > 0.65
        base[merge] += ((t[merge, None] - 0.65) * 4.0 *
                        np.linspace(-1, 1, n_genes)[None, :])
        cell_type = np.array(['arm%d' % b if x <= 0.65 else 'merged'
                              for x, b in zip(t, branch)])
        role = 2 * (np.abs(t - 0.65) < 0.06).astype(np.int32)
    else:
        raise ValueError(topology)

    base = base + rng.normal(0, noise, base.shape).astype(np.float32)
    mu = np.exp(np.clip(base, -6, 6)) + 0.2
    counts = _zinb_counts(rng, mu, sparsity)
    sf = counts.sum(1) / max(1, np.median(counts.sum(1)))
    X = np.log1p(counts / np.maximum(sf[:, None], 1e-6))

    obs = pd.DataFrame(dict(
        cell_type=cell_type,
        stage_code=pd.factorize(cell_type)[0] + 1,
        pseudotime=t,
        direction=direction,
        role=role,
        branch_id=branch,
        sf=sf.astype(np.float32),
        lib_size=counts.sum(1),
        topology=topology,
        sparsity=sparsity,
        noise=noise,
        seed=seed))
    obs.index = ['%s_s%d_c%d' % (topology, seed, i) for i in range(n_cells)]
    var = pd.DataFrame(index=['g%d' % i for i in range(n_genes)])
    var['gene_axis_rank'] = np.arange(n_genes)
    var['gene_axis_order'] = 'genomic'
    a = ad.AnnData(X=sparse.csr_matrix(X.astype(np.float32)), obs=obs, var=var)
    a.layers['counts'] = sparse.csr_matrix(counts)
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir', default='/data/data/topobench')
    p.add_argument('--topology', choices=['branch', 'loop', 'converge'], required=True)
    p.add_argument('--n_cells', type=int, default=900)
    p.add_argument('--n_genes', type=int, default=512)
    p.add_argument('--sparsity', type=float, default=0.3)
    p.add_argument('--noise', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_arms', type=int, default=3)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    adata = simulate(a.topology, a.n_cells, a.n_genes, a.sparsity,
                     a.noise, a.seed, a.n_arms)
    path = os.path.join(a.out_dir, '%s_s%d_sp%.2f_no%.2f_n%d.h5ad' %
                        (a.topology, a.seed, a.sparsity, a.noise, a.n_cells))
    adata.write_h5ad(path)
    print(path)


if __name__ == '__main__':
    main()
