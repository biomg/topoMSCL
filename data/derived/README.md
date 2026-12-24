# Source-processed expression matrices

This directory contains the source-processed `AnnData` (`.h5ad`) matrices used for the
external-validation, stress-test and perturbation analyses of the manuscript. Each matrix
stores log-normalised expression (or the prepared expression matrix used by `run_exp.py`)
in `adata.X` (cells x genes, sparse CSR, float32, gzip-compressed), the evaluation labels
in `adata.obs["milestone"]` (used only for scoring and for the cluster count `k`), and the
direction field in `adata.obs["direction"]` (used only as weak supervision during training).

| file | cells | genes | role in the manuscript |
|---|---|---|---|
| `cd8_chronic.h5ad` | 13,410 | 7,170 | CD8 chronic LCMV infection (initial real external validation) |
| `hair_shareseq_32231.h5ad` | 32,231 | 2,000 (HVG) | SHARE-seq hair follicle (12-dataset stress test) |
| `hair_epi_15602.h5ad` | 15,602 | 2,000 (HVG) | SHARE-seq epidermis (screened external candidate) |
| `hct116_dmso.h5ad` | 2,831 | 306 | HCT116 DMSO control (perturbation dataset) |
| `hct116_nutlin.h5ad` | 3,097 | 306 | HCT116 Nutlin-3-treated (perturbation dataset) |
| `gse121265_iPSC_FUCCI.h5ad` | 888 | 94 | GSE121265 iPSC FUCCI cell-cycle dataset |
| `gse146773_U2OS_FUCCI.h5ad` | 1,067 | 96 | GSE146773 U2OS FUCCI cell-cycle dataset |

## Notes on individual files

- `cd8_chronic.h5ad` is a compact re-export of the analysis object
  (`cd8_chronic_topo.h5ad`, 13,410 x 7,170; `X` identical to the original log-normalised
  matrix, 17,998,683 non-zeros). The original object is a 5.4 GB file whose size comes from
  redundant dense layers (`Ms`, `Mu`, `scaled`, `velocity`, spliced/unspliced, etc.) that are
  not read by the reported topoMSCL protocol; the re-export keeps `X`, the gene index and
  `obs` columns `milestone`, `direction`, `annot`, `pseudotime`, `latent_time` and `sampleID`.
  The six annotated milieus are `early`, `eff_like`, `int_exh`, `mem_like`, `prolif`,
  `term_exh`.
- `hair_shareseq_32231.h5ad` and `hair_epi_15602.h5ad` are the 2,000-HVG SHARE-seq
  preparations described in the manuscript and Supplementary Data 4.
- `hct116_dmso.h5ad`, `hct116_nutlin.h5ad`, `gse121265_iPSC_FUCCI.h5ad` and
  `gse146773_U2OS_FUCCI.h5ad` are the source-processed perturbation and cell-cycle matrices
  from the public archives named in the file names / Supplementary Data 4.
- All matrices were processed with the same protocol: the stored `X` is the input consumed
  by `run_exp.py --data_file <file> --label_key milestone --direction_source dpt
  --direction_key direction`.