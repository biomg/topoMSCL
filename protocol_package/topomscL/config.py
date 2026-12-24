"""Frozen configuration of the topoMSCL protocol (do not tune on new data).

All constants in this module define the *frozen* protocol.  Any change here
invalidates the canonical 27-gold numbers and must be treated as a new version.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Tuple

# ---------------------------------------------------------------- paths
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
FROZEN_DIR = PROJECT_DIR / "data" / "frozen"

# ---------------------------------------------------------------- threshold rule
TAU = 0.51
#: Robust interval on 27 gold + 5 external datasets (strict interior keeps all
#: 32 decisions unchanged).  Exact edges: cd8_chronic max over 20 KMeans
#: random states (0.50782) and cellbench-SC1 (0.51339).
TAU_ROBUST = (0.50782, 0.51339)
TAU_ROBUST_ROUNDED = (0.5078, 0.5134)
#: 27-gold-only threshold plateau (no external datasets).
TAU_PLATEAU_GOLD = (0.50188, 0.51339)
TAU_ROBUST_MIDPOINT = 0.51061
N_LARGE = 1500  # N > 1500 -> nh0all (never fires on 27 gold; max N = 1289)
N_SMALL = 80    # N < 80 -> pa4r8s10 (in 27 gold only macrophage, N = 60)

# ---------------------------------------------------------------- seeds / readout
SEEDS: Tuple[int, ...] = tuple(range(10))
KMEANS_N_INIT = 20
PC2_PCA_DIM = 32
PC2_DIM = 2
PC2_KMEANS_SEED = 0
CONSENSUS_ASSIGN = {"cons_spec": "kmeans", "cons_disc": "discretize"}
METRICS = ("cons_disc", "cons_spec", "km")

# ---------------------------------------------------------------- training configs
# Base arguments shared by every configuration.  `--direction_source dpt
# --direction_key direction` is external cell-level weak supervision (gold
# milestone arrival time / DPT pseudotime), never used by routing or readout.
BASE_TRAIN_ARGS = (
    "--arch mlp --pca_input 32 --no_recon 1 --role_head 0 --conv_loss 0 "
    "--branch 1 --direction_source dpt --direction_key direction "
    "--seeds 0,1,2,3,4,5,6,7,8,9 --verbose 0"
)

CONFIGS = {
    # name: extra training arguments appended to BASE_TRAIN_ARGS
    "g27s10": "--lam_nh 5.0 --lam_rank 3.0 --n_arms 3 --epochs 300",
    "nh0all": "--lam_nh 0 --lam_rank 3.0 --n_arms 3 --epochs 300",
    "pa1e4all": "--lam_nh 0 --n_arms 1 --epochs 400",
    "pa4r8s10": "--pca_adapt 4 --svd_rank 8 --svd_scale 1.0",
}

# Canonical candidate configurations used in LOOCV selection (kept in this
# order because argmax ties break by column order).
LOOCV_TAGS = ("g27s10", "nh0all", "pa4all", "rk0all", "pa1e4all")

#: Soft / dual-config routing baseline (P1-8) is a documented negative result;
#: kept only for reference in reports, not part of the protocol.


@dataclass(frozen=True)
class FrozenProtocol:
    tau: float = TAU
    tau_robust: Tuple[float, float] = TAU_ROBUST
    tau_plateau_gold: Tuple[float, float] = TAU_PLATEAU_GOLD
    n_large: int = N_LARGE
    n_small: int = N_SMALL
    seeds: Tuple[int, ...] = SEEDS
    kmeans_n_init: int = KMEANS_N_INIT
    configs: dict = field(default_factory=lambda: dict(CONFIGS))
    base_train_args: str = BASE_TRAIN_ARGS


def protocol_dict() -> dict:
    return asdict(FrozenProtocol())


def protocol_fingerprint() -> str:
    payload = json.dumps(protocol_dict(), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def default_data_dir() -> Path:
    return FROZEN_DIR
