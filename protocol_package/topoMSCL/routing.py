"""Cluster-count-guided routing rule for topoMSCL configurations.

The rule uses the annotated cluster count k to compute pc2_sil; it uses no
cell-level labels or direction values.

Rule (frozen, tau = 0.51):
    N < 80                      -> pa4r8s10  (small-N override)
    pc2_sil > 0.51              -> g27s10    (default / high-side config)
    N > 1500 (and sil <= 0.51)  -> nh0all    (large-N low-side safeguard)
    otherwise                   -> pa1e4all  (low-side default)
The small-N branch requires the separate macrophage override readout and is
therefore optional in `route_config(..., include_small_n=False)` so that the
27-gold main table without override reproduces the canonical 19/8 split.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from .config import BASE_TRAIN_ARGS, CONFIGS, N_LARGE, N_SMALL, TAU


def route_config(
    pc2_sil: float,
    n_cells: int,
    *,
    include_small_n: bool = True,
    tau: float = TAU,
) -> str:
    """Map (pc2_sil, N) to a configuration name using no labels."""
    if include_small_n and int(n_cells) < N_SMALL:
        return "pa4r8s10"
    if float(pc2_sil) > float(tau):
        return "g27s10"
    if int(n_cells) > N_LARGE:
        return "nh0all"
    return "pa1e4all"


def train_args_for(cfg: str, *, base: str = BASE_TRAIN_ARGS) -> str:
    if cfg not in CONFIGS:
        raise KeyError(f"unknown configuration {cfg!r}; choose from {sorted(CONFIGS)}")
    return f"{base} {CONFIGS[cfg]}"


def route_dataset(
    pc2_sil: float,
    n_cells: int,
    *,
    include_small_n: bool = True,
    tau: float = TAU,
) -> Tuple[str, str]:
    """Return (config_name, full training argument string)."""
    cfg = route_config(pc2_sil, n_cells, include_small_n=include_small_n, tau=tau)
    return cfg, train_args_for(cfg)


def route_frame(
    features: pd.DataFrame,
    *,
    include_small_n: bool = True,
    tau: float = TAU,
) -> pd.DataFrame:
    """Add `cfg` and `train_args` columns to a feature frame with N/pc2_sil."""
    required = {"N", "pc2_sil"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"features missing columns: {sorted(missing)}")
    out = features.copy()
    out["cfg"] = [
        route_config(s, n, include_small_n=include_small_n, tau=tau)
        for s, n in zip(out["pc2_sil"].values, out["N"].values)
    ]
    out["train_args"] = out["cfg"].map(train_args_for)
    return out


def train_command(
    cfg: str,
    data_file: str,
    tag: str,
    *,
    python: str = "python",
    script: str = "run_exp.py",
    extra: str = "",
) -> str:
    """Build a shell-ready training command for one dataset (for provenance)."""
    args = train_args_for(cfg)
    extra = (" " + extra.strip()) if extra.strip() else ""
    return f"{python} -u {script} --tag {tag} --data_file {data_file} {args}{extra}"


def decision_table(features: pd.DataFrame, *, include_small_n: bool = True) -> pd.DataFrame:
    """Compact routing decisions table: dataset,N,k,pc2_sil,cfg,train_args."""
    f = route_frame(features, include_small_n=include_small_n)
    cols = [c for c in ["N", "k", "pc2_sil", "cfg", "train_args"] if c in f.columns]
    out = f[cols].copy()
    out.insert(0, "dataset", f.index.values)
    return out.reset_index(drop=True)
