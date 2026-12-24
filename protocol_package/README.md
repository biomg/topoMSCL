# topomscL — reproducible routing/readout protocol package

Frozen 2026-12-16 (τ = 0.51). This package consolidates the scattered `output/` and
`tmp/` scripts into one installable, testable Python package and adds reference
implementations for the P1-7 / P1-9 / P1-10 specs.

## Quick start

```bash
cd protocol_package
python -m pip install -e .          # optional; or just run with PYTHONPATH=.
python -m topomscL verify           # full self-check -> VERIFY_RESULT: ALL_PASS
python -m pytest -q                 # 43 passed, 1 optional torch test skipped if torch absent
```

No-install usage from the package root:

```bash
python -m topomscL route --pc2-sil 0.52 --n 500
python -m topomscL route --pc2-sil 0.40 --n 2000 --command-preview --dataset-file data/x.h5ad --tag demo
python -m topomscL main-table --out-prefix out/route_main_table --small-n-override data/frozen/macrophage_override.csv
python -m topomscL loocv --metric cons_km_disc
python -m topomscL manifest
python -m topomscL info
```

## Frozen rule (τ = 0.51)

```python
if N < 80:                cfg = "pa4r8s10"  # small-N override (in 27 gold: macrophage N=60)
elif pc2_sil > 0.51:      cfg = "g27s10"    # default / high-side
elif N > 1500:            cfg = "nh0all"    # large-N low-side safeguard
else:                     cfg = "pa1e4all"  # low-side default
```

* `pc2_sil`: centered expression → PCA32 → PCA2 → `KMeans(k, n_init=20, random_state=0)` → silhouette (label-free).
* Threshold `0.51` lies in the robust interval `(0.50782, 0.51339)` over which all 32
  evaluated datasets (27 gold + 5 external) keep identical routing decisions.
* `train_args` = `BASE_TRAIN_ARGS + CONFIGS[cfg]` (exact strings in `topomscL/config.py`).
* Readout: per-seed `KMeans(k, n_init=20, random_state=seed)` (`km`); 10-seed
  co-association matrix + `SpectralClustering(k, affinity="precomputed",
  assign_labels="kmeans" → cons_spec / "discretize" → cons_disc)`.

## Frozen outputs reproduced by `verify`

| quantity | value |
|---|---:|
| routed cons_disc / cons_spec / km (no override) | 0.5279 / 0.5306 / 0.4730 |
| routed + macrophage override | 0.5341 / 0.5366 / 0.4784 |
| config counts (no override / override) | 19+8 / 19+7+1 |
| PCA32 baseline km (same readout cons_disc / cons_spec: 0.3296 / 0.3301) | 0.3259 |
| LOOCV cons_disc / cons_spec (fixed `pc2_sil`, wins 23/27) | 0.5150 / 0.5182 |
| external rule decisions consistent | 5/5 |

`verify` checks byte-identical regeneration of `route_main_table.csv` and
`route_main_table_macoverride.csv` from frozen inputs, all canonical means,
config counts, LOOCV values, external decisions, threshold robustness, and the
SHA-256 manifest (`data/frozen/MANIFEST.csv`).


## Optional GPA readout (validated 2026-12-17)

`topomscL.readout` also provides a label-free Procrustes-aligned seed readout for
`km`: `procrustes_align`, `gpa_mean_embedding`, `readout_gpa_kmeans`. Aligning the
per-seed embeddings (generalized Procrustes, 5 iterations, global scale) before
averaging and running KMeans raises the routed `km` from 0.4784 to 0.5369 on the
27 gold datasets (+0.0585, paired Wilcoxon p=0.0039, 19/27 wins) and validates
externally on paul15 (+0.0266) and cd8_chronic (+0.0557). It does not replace the
frozen consensus readouts; canonical values in this package remain unchanged.
The corresponding evaluation is reported in the manuscript (GPA readout section and Supplementary Note 14).

## Layout

| path | purpose |
|---|---|
| `topomscL/config.py` | frozen constants, train args, protocol fingerprint |
| `topomscL/routing.py` | 4-branch label-free rule, `route_config`, `train_command` |
| `topomscL/features.py` | `pc2_sil` from expression matrix / `.h5ad` (lazy scanpy) |
| `topomscL/readout.py` | KMeans labels, co-association matrix, consensus spectral clustering |
| `topomscL/stats.py` | paired bootstrap CI, Wilcoxon/Holm, fixed-feature LOOCV |
| `topomscL/protocol.py` | 27-gold main table + override table + summaries |
| `topomscL/p1.py` | P1-7/9/10 reference implementations (below) |
| `topomscL/provenance.py` | SHA-256 manifests, environment/run records |
| `topomscL/cli.py` | CLI (`python -m topomscL ...`) |
| `data/frozen/` | frozen feature/readout tables, reference main tables, manifest |
| `tests/` | pytest suite (routing boundaries, features, readout, protocol, stats, P1, provenance) |

## P1 reference implementations (`topomscL/p1.py`)

* **P1-7 geometry-anchor decoupling**: `soft_knn_affinity`,
  `geometry_anchor_loss_numpy`, optional `geometry_anchor_loss_torch`
  (InfoNCE over input-space kNN positives vs random negatives, independent of
  `lam_nh`), and `lam_schedule` (linear / cosine / warmup continuous λ(t)).
* **P1-9 scalable consensus + auto-k**: `sparse_knn_coassociation` /
  `sparse_knn_coassociation_from_neighbors` (O(N·m·seeds) sparse graph),
  `cluster_sparse_consensus` (sparse spectral clustering with fallback),
  `sparse_consensus_labels`, and `auto_k_silhouette` (label-free silhouette grid).
* **P1-10 direction robustness**: `perturb_direction` (noise / flip / shuffle),
  `direction_rank_correlation`, `direction_robustness_grid`.

These modules are reference implementations ready to wire into `run_exp.py` /
GPU pipelines; the frozen 27-gold route/readout results in this package do not
depend on them. Note (documented negative result): equal-weight dual-config soft
routing (P1-8) was tested and underperformed hard routing (0.466 vs
0.5306/0.5279).

## Relation to previous scripts

`output/route_protocol.py` remains the legacy reference; this package reproduces
its canonical CSVs byte-for-byte. Older exploratory scripts in `output/` and
`tmp/` are superseded by this package and the registry files in `output/`.
