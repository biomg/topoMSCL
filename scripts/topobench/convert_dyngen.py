# -*- coding: utf-8 -*-
"""Convert dyngen CSV exports to the h5ad contract used by run_exp.py."""
import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--counts', required=True)
    p.add_argument('--meta', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--label_key', default='cell_type')
    p.add_argument('--direction_key', default='direction')
    a = p.parse_args()

    cnt = pd.read_csv(a.counts)
    meta = pd.read_csv(a.meta)
    Xc = cnt.to_numpy(dtype=np.float32)
    if Xc.shape[0] != meta.shape[0] and Xc.shape[1] == meta.shape[0]:
        Xc = Xc.T
    if Xc.shape[0] != meta.shape[0]:
        raise SystemExit('[FATAL] counts/meta cell dimension mismatch')

    sf = Xc.sum(1) / max(1, np.median(Xc.sum(1)))
    X = np.log1p(Xc / np.maximum(sf[:, None], 1e-8))

    if 'from' in meta.columns and 'to' in meta.columns:
        # Branch-aware ground truth: milestone edge (from -> to), plus progression.
        edge = meta['from'].astype(str) + '->' + meta['to'].astype(str)
        lab = pd.factorize(edge)[0] + 1
    else:
        lab_col = pick_col(meta, [a.label_key, 'milestone_id', 'group_id', 'cell_type'])
        lab = (pd.factorize(meta[lab_col].astype(str))[0] + 1
               if lab_col is not None else np.ones(len(meta), dtype=int))

    if 'time' in meta.columns and np.issubdtype(meta['time'].dtype, np.number):
        # dyngen per-edge progression in [0,1]; suitable for principal-curve direction.
        direction = meta['time'].to_numpy(dtype=np.float32)
    else:
        dir_col = pick_col(meta, [a.direction_key, 'pseudotime', 'sim_time', 'milestone_percentages'])
        direction = (meta[dir_col].to_numpy(dtype=np.float32)
                     if dir_col is not None and np.issubdtype(meta[dir_col].dtype, np.number)
                     else np.linspace(0, 1, len(meta), dtype=np.float32))

    obs = pd.DataFrame(index=['cell%d' % i for i in range(len(meta))])
    for c in meta.columns:
        obs[c] = meta[c].to_numpy()
    obs['stage_code'] = lab.astype(np.int64)
    obs['sf'] = sf.astype(np.float32)
    obs[a.direction_key] = direction
    var = pd.DataFrame(index=['g%d' % i for i in range(Xc.shape[1])])
    var['gene_axis_rank'] = np.arange(Xc.shape[1])
    var['gene_axis_order'] = 'dyngen'

    adata = ad.AnnData(X=sparse.csr_matrix(X.astype(np.float32)), obs=obs, var=var)
    adata.layers['counts'] = sparse.csr_matrix(Xc)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    adata.write_h5ad(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
