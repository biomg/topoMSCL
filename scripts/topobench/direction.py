# -*- coding: utf-8 -*-
"""External direction-field estimators for non-cyclic trajectories.

Methods:
  ground_truth  obs[direction_key], only for simulated ground truth
  principal_curve  first PCA axis after expression preprocessing
  dpt  diffusion pseudotime on a scanpy kNN graph; root = extreme of PC1
"""
import argparse

import numpy as np
import scanpy as sc


def principal_curve_direction(adata, n_comps=20, key='direction_pc'):
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=min(n_comps, min(a.shape) - 1), svd_solver='arpack')
    pc = a.obsm['X_pca'][:, 0]
    # orient by lib_size so direction has a consistent biological polarity
    if 'lib_size' in a.obs.columns:
        if np.corrcoef(pc, a.obs['lib_size'])[0, 1] < 0:
            pc = -pc
    v = (pc - np.min(pc)) / max(np.ptp(pc), 1e-12)
    adata.obs[key] = v.astype(np.float32)
    return v


def dpt_direction(adata, key='direction_dpt', n_comps=15, n_neighbors=15):
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=min(n_comps, min(a.shape) - 1), svd_solver='arpack')
    sc.pp.neighbors(a, n_neighbors=n_neighbors, use_rep='X_pca')
    sc.tl.diffmap(a, n_comps=min(n_neighbors + 1, a.n_obs - 1))
    pc = a.obsm['X_pca'][:, 0]
    root = int(np.argmin(pc))
    a.uns['iroot'] = root
    sc.tl.dpt(a)
    v = np.asarray(a.obs['dpt_pseudotime'], dtype=np.float32)
    v = np.nan_to_num(v, nan=0.5)
    adata.obs[key] = v
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in_file', required=True)
    p.add_argument('--out_file', required=True)
    p.add_argument('--method', choices=['principal_curve', 'dpt'], required=True)
    a = p.parse_args()
    adata = sc.read_h5ad(a.in_file)
    if a.method == 'principal_curve':
        principal_curve_direction(adata)
    else:
        dpt_direction(adata)
    adata.write_h5ad(a.out_file)
    print(a.out_file)


if __name__ == '__main__':
    main()
