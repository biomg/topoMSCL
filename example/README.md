# Minimal example

Two self-contained checks that need no GPU and no dataset download.

## 1. Protocol self-check (CPU, seconds)

```bash
cd ../protocol_package
python -m topomscL verify
python -m pytest -q
```

`verify` rebuilds the two reference routing tables from the frozen inputs and
compares them byte-for-byte with the shipped copies; `pytest` runs the 43-test
suite.

## 2. Regenerate the figures (CPU, ~30 s)

```bash
cd ..
python make_figures.py
```

Reads the nine CSV tables in `data/figure_inputs/` and rewrites the 16
PNG/PDF pairs under `figures/`.

## 3. Route one dataset

```bash
cd ../protocol_package
python -m topomscL route --pc2-sil 0.52 --n 500 --command-preview
```

prints the selected configuration (`g27s10`) and the corresponding
`run_exp.py` command line.
