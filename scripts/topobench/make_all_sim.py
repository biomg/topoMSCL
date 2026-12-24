# -*- coding: utf-8 -*-
"""Generate the full Phase 0 simulation grid with inferred direction fields."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_sim import simulate
from direction import principal_curve_direction, dpt_direction


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='bench/config_phase0.json')
    p.add_argument('--out_dir', default='/data/data/topobench')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    cfg = json.load(open(a.config))
    ng = cfg['nuisance_grid']
    made = []
    for topo in cfg['topologies']:
        for sp in ng['sparsity']:
            for no in ng['noise']:
                for nc in ng['n_cells']:
                    adata = simulate(topo, nc, 512, sp, no, a.seed, 3)
                    if topo != 'loop':
                        principal_curve_direction(adata)
                        dpt_direction(adata)
                    path = os.path.join(a.out_dir, '%s_s%d_sp%.2f_no%.2f_n%d.h5ad'
                                        % (topo, a.seed, sp, no, nc))
                    adata.write_h5ad(path)
                    made.append(path)
    print('generated', len(made))
    for pth in made[:5]:
        print(pth)


if __name__ == '__main__':
    main()
