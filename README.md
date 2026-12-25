# topoMSCL

**Direction-field-guided contrastive learning with cluster-count-guided routing for single-cell trajectory representations**

This repository contains the training code, the frozen routing/readout protocol package, the figure-generation scripts, the figure source data and the regression tests for the topoMSCL manuscript. It is the archival code companion of the paper (Shusen Zhou, Tong Liu, Qingjun Wang, Mujun Zang, Chanjuan Liu; Ludong University, Yantai, China).

## Note on naming

The method, the GPU training package (`topoMSCL/`) and the frozen routing/readout protocol package (`protocol_package/topoMSCL/`) all use the single name `topoMSCL`, matching the manuscript. The two packages are **not** interchangeable: `topoMSCL/` holds the PyTorch model, losses and training loop, whereas `protocol_package/topoMSCL/` holds the cluster-count-guided routing rule, readout helpers and statistical checks and is run from `protocol_package/` (`python -m topoMSCL verify`).

## Table of contents

- [Method overview](#method-overview)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Input data format](#input-data-format)
- [Reproducing the paper's results](#reproducing-the-papers-results)
- [Note on numerical reproducibility](#note-on-numerical-reproducibility)
- [Command-line reference](#command-line-reference)
- [Output files](#output-files)
- [Metric conventions](#metric-conventions)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Method overview

topoMSCL separates representation learning, configuration selection and clustering readout into three explicit stages.

- **S1. Preprocessing.** Centred log-normalised expression is reduced with PCA to 32 principal components; the encoder consumes these 32 inputs.
- **S2. Direction-field-guided training.** A fully connected encoder (256 → 64 → 32) produces a 32-dimensional latent vector that is concatenated with a two-unit phase vector, giving a 34-dimensional embedding. Reconstruction is disabled in the final protocol; training combines two augmented-view contrastive objectives, local direction alignment, global pseudotime ranking, branch separation, circular-phase regularisation and an input-neighbourhood auxiliary head. The direction field is weak supervision and never enters routing or readout.
- **S3. Cluster-count-guided routing.** One scalar, `pc2_sil` - the silhouette coefficient of KMeans clusters in PCA2 of the PCA32 representation - together with the cell number `N` selects one of four frozen configurations (`g27s10`, `pa1e4all`, `nh0all`, `pa4r8s10`). The annotated cluster count `k` is required to compute the score; milestone identities and direction values are not used.
- **S4. Multi-seed readout.** Ten independently seeded embeddings are read out by per-seed KMeans, by a co-association matrix followed by spectral clustering (`cons_spec`, `cons_disc`), or by generalised Procrustes alignment of the seed embeddings before KMeans.

Optional extensions implemented as reference code in `protocol_package/topoMSCL/p1.py` are geometry-anchor decoupling (P1-7), sparse consensus with automatic `k` (P1-9, the 0.43 GB vs 31.3 GB memory result at 30,000 cells) and direction-perturbation robustness (P1-10). They are not required for the frozen numbers.

## Repository layout

```
topoMSCL/
├── run_exp.py                  # GPU training / evaluation entry point
├── eval_metrics.py             # align_and_score, knn_indices, neighborhood_f1, ...
├── topoMSCL/                   # PyTorch training package (model, losses, augment, train)
├── protocol_package/           # frozen cluster-count-guided routing + readout package (import name topoMSCL)
│   ├── topoMSCL/               # config, routing, features, readout, stats, protocol, p1, cli
│   ├── data/frozen/            # frozen feature/readout tables, reference main tables, MANIFEST.csv
│   ├── tests/                  # pytest suite (43 tests)
│   ├── pyproject.toml
│   └── README.md               # detailed description of the frozen protocol
├── make_figures.py             # regenerates every main and supplementary figure from data/figure_inputs
├── data/figure_inputs/         # 9 CSV tables read by make_figures.py
├── data/derived/               # source-processed .h5ad matrices (CD8, SHARE-seq, perturbation)
├── scripts/topobench/          # TopoBench simulation generators and config
├── figures/                    # 16 figures x (PNG + PDF) produced by make_figures.py
├── example/                    # minimal runnable example (protocol + figure regeneration)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Requirements

- Python 3.10 (tested 3.10.16)
- GPU training (`run_exp.py`): `torch` (CUDA), `scanpy`, `numpy`, `pandas`, `scipy`, `scikit-learn`; an NVIDIA V100 was used in the paper.
- Protocol package (`protocol_package/`): `numpy`, `pandas`, `scipy`, `scikit-learn`, `tabulate` (for the `main-table` Markdown output); `scanpy` only for reading `.h5ad` input; `pytest` for the test suite.
- Figure scripts: `matplotlib`, `pandas`, `numpy`, `openpyxl` (to read `.xlsx` inputs).

## Installation

```bash
git clone https://github.com/biomg/topoMSCL.git
cd topoMSCL
python -m pip install -r requirements.txt
```

The frozen protocol package can be installed in editable mode (optional):

```bash
cd protocol_package
python -m pip install -e .
```

## Quick start

Verify the frozen protocol without any GPU, data download or network access:

```bash
cd protocol_package
python -m topoMSCL verify        # -> VERIFY_RESULT: ALL_PASS
python -m pytest -q              # -> 43 passed
python -m topoMSCL route --pc2-sil 0.52 --n 500
```

Regenerate all figures from the shipped CSV inputs:

```bash
python make_figures.py           # writes figures/*.png and figures/*.pdf
```

Run the bundled example script (protocol self-check plus figure regeneration):

```bash
bash example/run_example.sh
```

## Input data format

GPU training expects `.h5ad` files under the directory given by `TOPOSC_DATA_DIR` (default `/data/data/toposc`), one file per dataset. The loader reads:

- the expression matrix from `adata.X` (log-normalised, cells x genes);
- cluster labels from `adata.obs[label_key]` (default `cell_type`), used only for `k` in routing and for evaluation;
- the direction field from `adata.obsm[direction_key]` (default `phase`), used only as weak supervision during training.

`run_exp.py` accepts `--data_file` (or `TOPOSC_DATA_FILE`) to evaluate one arbitrary `.h5ad`, and `TOPOSC_DATA_DIR` to relocate the dataset directory.

## Source-processed matrices and TopoBench generators

`data/derived/` ships the source-processed `.h5ad` matrices used for the external validation, the 12-dataset stress test and the perturbation analyses: `cd8_chronic.h5ad` (13,410 x 7,170, compact re-export of the original analysis object, `X` unchanged), `hair_shareseq_32231.h5ad` (32,231 x 2,000 HVG, SHARE-seq), `hair_epi_15602.h5ad` (15,602 x 2,000 HVG, SHARE-seq epidermis), and the perturbation/cell-cycle matrices `hct116_dmso.h5ad`, `hct116_nutlin.h5ad`, `gse121265_iPSC_FUCCI.h5ad` and `gse146773_U2OS_FUCCI.h5ad`. Each file stores log-normalised expression in `adata.X`, evaluation labels in `adata.obs["milestone"]` and the direction field in `adata.obs["direction"]`; see `data/derived/README.md` for per-file dimensions and provenance.

`scripts/topobench/` contains the TopoBench simulation generators (`make_sim.py`, `make_all_sim.py`, `direction.py`, `config_phase0.json` and the optional dyngen scripts) used to produce the `N=900` initial-validation datasets and the 24 `N=2,500` high-score variants; see `scripts/topobench/README.md` for usage and the output naming scheme.

## Reproducing the paper's results

| Result | How to reproduce |
|---|---|
| 27-gold routed protocol (cons_disc 0.5279 / cons_spec 0.5306; with macrophage override 0.5341 / 0.5366) | `cd protocol_package && python -m topoMSCL verify` regenerates `data/frozen/route_main_table.csv` and `route_main_table_macoverride.csv` byte-for-byte |
| Leave-one-dataset-out cross-validation (cons_disc 0.5150, cons_spec 0.5182, km 0.4687; wins 23/27, 23/27, 22/27) | `python -m topoMSCL loocv --metric cons_km_disc` (`--metric cons_km_spec`, `--metric ari_km`) |
| Main and supplementary figures | `python make_figures.py` (inputs in `data/figure_inputs/`) |
| Routing rule on a new dataset | `python -m topoMSCL route --pc2-sil <value> --n <cells>`; the score itself is computed by `topoMSCL.features.pc2_sil_from_h5ad` |
| GPU training of one configuration | see [Command-line reference](#command-line-reference) |

Training example for the default configuration on 10 seeds:

```bash
python -u run_exp.py --tag main --gene_order sorted --arch conv --seeds 0-9 --device cuda:0
```

The frozen configurations differ only in the extra training flags (`--contrast`, `--topo`, `--branch`, `--conv_loss`, `--cycle`, `--phase_topo`, `--lam_*`, `--weighting`, `--role_head`, ...); the exact strings for each configuration are in `protocol_package/topoMSCL/config.py` (`CONFIGS`).

## Note on numerical reproducibility

- The protocol package is deterministic: `verify` checks byte-identical regeneration of the two reference main tables, canonical means, configuration counts, LOOCV values, external decisions, threshold robustness on the interval `(0.50782, 0.51339)` and the SHA-256 manifest `data/frozen/MANIFEST.csv`.
- GPU training is not bit-wise deterministic across hardware: results in the paper are means over 10 seeds (0-9) on a single V100; reading out a new run reproduces the protocol, not necessarily the last decimal of each ARI.
- `scanpy` is imported lazily and is only needed when reading `.h5ad` files; `torch` is optional for `protocol_package` (one torch-dependent test is skipped when it is absent).
- `make_figures.py` writes PNG and PDF versions of the same panels; fonts are embedded in the PDFs.

## Command-line reference

### `python -m topoMSCL <command>` (inside `protocol_package/`)

| command | key options | purpose |
|---|---|---|
| `verify` | - | full self-check against frozen values |
| `route` | `--pc2-sil`, `--n`, `--command-preview`, `--dataset-file`, `--tag`, `--no-small-n` | apply the frozen 4-branch rule; optionally print the training command |
| `features` | `--h5ad`, `--k`, `--layer` | compute `pc2_sil` for an `.h5ad` file (needs `scanpy`) |
| `main-table` | `--out-prefix` (required), `--small-n-override` | rebuild the main routing table from frozen features/readouts |
| `loocv` | `--metric` (e.g. `cons_km_disc`), `--feature` (default `pc2_sil`), `--out` | leave-one-dataset-out evaluation of the rule |
| `manifest` | `--out` | write the SHA-256 manifest of frozen inputs |
| `info` | - | print environment and frozen configuration |

### `run_exp.py` (GPU training and evaluation)

Selected options; `python run_exp.py --help` lists all of them.

| option | default | meaning |
|---|---|---|
| `--tag` | `exp` | run name; outputs go to `results/<tag>/` |
| `--data_file` | env `TOPOSC_DATA_FILE` | single `.h5ad` to evaluate |
| `--label_key` | `cell_type` | `obs` column with cluster labels (for `k` and ARI) |
| `--direction_source` / `--direction_key` | `phase` / `direction` | where the weak-supervision direction field is read from |
| `--arch` | `conv` | encoder type (`conv` / `mlp`) |
| `--seeds` | `0-9` | seed list or range |
| `--device` | `cuda:0` | torch device |
| `--d` / `--base` / `--ch_max` / `--n_down` | `32` / `32` / - / - | latent dimension and encoder widths |
| `--epochs` / `--lr` | `3000` / `1e-3` | optimisation budget |
| `--loss` | `zinb` | reconstruction loss (disabled in the final protocol) |
| `--contrast`, `--topo`, `--branch`, `--conv_loss`, `--cycle`, `--phase_topo` | off | topology and direction terms |
| `--lam_phase`, `--lam_ps`, `--lam_pe`, `--lam_dir_align` | - | weights of the direction terms |
| `--weighting` | `fixed` | fixed weights or `kendall` uncertainty weighting |
| `--role_head`, `--role_pos`, `--role_key` | off | input-neighbourhood auxiliary head (`NeighborHead`) |
| `--deconv`, `--phase`, `--cyclic`, `--d_lin` | - | decoder / phase-vector options |

### `make_figures.py`

No arguments. Reads `data/figure_inputs/*.csv` and writes `figures/topomscl_*.{png,pdf}`.

## Output files

| path | content |
|---|---|
| `results/<tag>/seed<k>.json` | per-seed metrics for one run |
| `results/<tag>/seed<k>_emb.npz` | per-seed embedding and labels |
| `results/<tag>/summary.json` | mean and spread over seeds |
| `figures/topomscl_fig*_*.png` / `.pdf` | main figures 1-6 (overview, gold performance, mechanism, trajectory comparison, external validation, GPA readout) |
| `figures/topomscl_supp_fig*_*.png` / `.pdf` | supplementary figures 1-10 |

## Metric conventions

| metric | definition |
|---|---|
| `km` | adjusted Rand index (ARI) of `KMeans(k, n_init=20, random_state=seed)` on one seed embedding |
| `cons_spec` | ARI of spectral clustering (`assign_labels="kmeans"`) on the 10-seed co-association matrix |
| `cons_disc` | ARI of spectral clustering (`assign_labels="discretize"`) on the same co-association matrix |
| `cons_km_disc` | consensus readout after KMeans discretisation, as used in the main table |
| `pc2_sil` | silhouette of KMeans in PCA2 of the PCA32 representation; uses the annotated cluster count `k` but no cell-level labels |
| `N` | number of cells in the dataset |

Two caveats. First, `pc2_sil` uses the annotated cluster count `k`, so routing is cluster-count-guided rather than label-free; it uses no cell-level labels but is not `k`-free, and a wrong `k` changes both routing and readout. Second, the Procrustes-aligned readout (`topoMSCL.readout.readout_gpa_kmeans`) is an optional analysis and does not replace the frozen consensus numbers.

## Citation

Zhou, S., Liu, T., Wang, Q., Zang, M. & Liu, C. Direction-field-guided contrastive learning with cluster-count-guided routing for single-cell trajectory representations. *Nature Communications* (submitted, 2026).

A machine-readable `CITATION.cff` will be added once the paper is accepted.

## License

MIT License. See [LICENSE](LICENSE).

## Contact

Shusen Zhou - zhoushusen@ldu.edu.cn
School of Computer and Artificial Intelligence, Ludong University, Yantai, China.

Issues and questions about reproducing the results are welcome through the GitHub issue tracker.
