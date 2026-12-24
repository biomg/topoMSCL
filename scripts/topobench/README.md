# TopoBench generation scripts

These scripts generate the synthetic TopoBench benchmark used for the initial external
validation (`N=900` branch, converge and loop datasets) and for the 24 high-score
`N=2,500` variants analysed in the manuscript.

| file | purpose |
|---|---|
| `make_sim.py` | Python generator: topology skeletons (`branch`, `converge`, `loop`) with controlled nuisance factors (sparsity, noise, cell number), ZINB counts, log-normalised `X`, `layers["counts"]` and the `obs` contract used by `run_exp.py` (`cell_type`, `stage_code`, `pseudotime`, `direction`, `role`, `branch_id`, `sf`, ...). |
| `make_all_sim.py` | Generates the full Phase-0 grid from `config_phase0.json` and adds the external direction fields (`principal_curve_direction`, `dpt_direction`) for `branch` and `converge`. |
| `direction.py` | External direction-field estimators (`principal_curve_direction`, `dpt_direction`). |
| `config_phase0.json` | Topology and nuisance grid: topologies `branch`, `loop`, `converge`; sparsity `[0.1, 0.3, 0.6]`; noise `[0.05, 0.2, 0.5]`; `n_cells` `[300, 900, 2500]`. |
| `make_dyngen.R`, `convert_dyngen.py` | Optional R/dyngen trajectory generator and its CSV-to-`.h5ad` converter (kept for provenance of the dyngen-style simulation; the reported TopoBench datasets were generated with `make_sim.py` / `make_all_sim.py`). |

## Usage (Python generator)

```bash
# single dataset
python make_sim.py --topology branch --n_cells 900 --n_genes 512 \
    --sparsity 0.10 --noise 0.05 --seed 0 --out_dir ./topobench

# full grid from the config (81 datasets: 3 topologies x 3 sparsity x 3 noise x 3 sizes)
python make_all_sim.py --config config_phase0.json --out_dir ./topobench --seed 0
```

File names follow `<topology>_s<seed>_sp<sparsity:.2f>_no<noise:.2f>_n<cells>.h5ad`
(for example `branch_s0_sp0.10_no0.05_n900.h5ad`), matching the data files used in the
manuscript. The `N=2,500` high-score variants are the `*_n2500.h5ad` entries of the same
grid. The generated `.h5ad` files can be passed directly to
`run_exp.py --data_file <file> --label_key cell_type --direction_source ground_truth
--direction_key direction` (synthetic direction values are exact by construction).