"""27-gold protocol table builder (main table, override table, summaries)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .config import N_SMALL, TAU, TAU_ROBUST, default_data_dir
from .readout import coassociation_matrix
from .routing import route_frame, train_args_for
from .stats import pivot_metric


DEFAULT_READOUT_FILES = (
    "rp27_20.csv",
    "readout_pa1e4_pa4_merged.csv",
    "readout_rk0all.csv",
)
TASK_TAGS = ("g27s10", "nh0all", "pa1e4all")
METRIC_COLS = ("cons_km_disc", "cons_km_spec", "ari_km")


def load_frozen_inputs(data_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load features, stacked readout table and PCA32 baseline series."""
    d = Path(data_dir) if data_dir is not None else default_data_dir()
    features = pd.read_csv(d / "route_features.csv").set_index("dataset")
    readout = pd.concat(
        [pd.read_csv(d / f) for f in DEFAULT_READOUT_FILES], ignore_index=True
    ).drop_duplicates(["dataset", "tag"])
    pca = pd.read_csv(d / "pca32_seedwise.csv").set_index("dataset")["ari_pca"]
    return features, readout, pca


def build_main_table(
    features: pd.DataFrame,
    readout: pd.DataFrame,
    pca: pd.Series,
    small_n_override: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build the 27-gold routed main table.

    Without `small_n_override`, the table reproduces the canonical 3-branch
    routing (19 pa1e4all + 8 g27s10).  With an override table (macrophage
    N=60 -> pa4r8s10), N<80 datasets are re-routed and their routed metrics
    are taken from the override readout while per-config columns are kept.
    """
    # 3-branch routing first; small-N override handled explicitly below
    F = route_frame(features, include_small_n=False)
    ov = None
    if small_n_override is not None:
        ov = small_n_override.set_index("dataset") if "dataset" in small_n_override.columns else small_n_override.copy()
        for ds in ov.index:
            if ds in F.index and float(F.loc[ds, "N"]) < N_SMALL:
                F.loc[ds, "cfg"] = "pa4r8s10"
                F.loc[ds, "train_args"] = train_args_for("pa4r8s10")

    P = pca.reindex(F.index)
    out = pd.DataFrame(index=F.index)
    out["N"] = F["N"].astype(int)
    out["k"] = F["k"].astype(int)
    out["pc2_sil"] = F["pc2_sil"].astype(float)
    out["cfg"] = F["cfg"]
    out["ari_pca"] = P
    for tag in TASK_TAGS:
        for m in METRIC_COLS:
            col = f"{tag}_{m}"
            out[col] = pivot_metric(readout, m, F.index)[tag] if tag in readout["tag"].unique() else np.nan

    # routed columns
    piv = {m: pivot_metric(readout, m, F.index) for m in METRIC_COLS}
    for m in METRIC_COLS:
        vals = []
        for ds in F.index:
            cfg = F.loc[ds, "cfg"]
            if cfg == "pa4r8s10" and ov is not None and ds in ov.index:
                vals.append(float(ov.loc[ds, m]))
            else:
                vals.append(float(piv[m].loc[ds, cfg]))
        out[f"routed_{m}"] = vals
    out["delta_pca_cons_disc"] = out["routed_cons_km_disc"] - out["ari_pca"]
    out["delta_pca_cons_spec"] = out["routed_cons_km_spec"] - out["ari_pca"]
    out["delta_default_cons_disc"] = out["routed_cons_km_disc"] - out["g27s10_cons_km_disc"]
    return out


def summary_rows(out: pd.DataFrame) -> pd.DataFrame:
    """Per-policy mean, wins vs PCA32 and Wilcoxon p (two-sided, as in main report)."""
    rows = []
    base = out["ari_pca"].values
    cols = [
        "routed_cons_km_disc", "routed_cons_km_spec", "routed_ari_km",
        "g27s10_cons_km_disc", "pa1e4all_cons_km_disc",
        "g27s10_ari_km", "pa1e4all_ari_km",
    ]
    for col in cols:
        if col not in out:
            continue
        v = out[col].values
        try:
            p = float(stats.wilcoxon(v, base).pvalue)
        except Exception:
            p = float("nan")
        rows.append({"policy": col, "mean": float(np.mean(v)),
                     "wins_pca": int(np.sum(v > base)), "p_vs_pca": p})
    return pd.DataFrame(rows)


def decision_table(out: pd.DataFrame, features: pd.DataFrame, *, include_small_n: bool) -> pd.DataFrame:
    """Routing decisions with the correct per-dataset train_args."""
    F = route_frame(features, include_small_n=include_small_n)
    # Apply the same N<80 override as the table
    cfg = out["cfg"].copy()
    args = [train_args_for(c) for c in cfg]
    dec = pd.DataFrame({
        "dataset": out.index,
        "N": out["N"].astype(int).values,
        "k": out["k"].astype(int).values,
        "pc2_sil": out["pc2_sil"].round(4).values,
        "cfg": cfg.values,
        "train_args": args,
    })
    return dec


def write_main_table_markdown(out: pd.DataFrame, path_prefix: Path, *, override: bool = False) -> None:
    """Write human-readable markdown companion (schema mirrors canonical file)."""
    title = "# topoMSCL 无监督路由主表（27 gold datasets）" + (" + macrophage override" if override else "")
    cols = [
        "N", "k", "pc2_sil", "cfg", "ari_pca", "g27s10_cons_km_disc",
        "pa1e4all_cons_km_disc", "routed_cons_km_disc", "routed_cons_km_spec",
        "routed_ari_km", "delta_pca_cons_disc",
    ]
    with open(str(path_prefix) + ".md", "w", encoding="utf-8") as fh:
        fh.write(title + "\n\n")
        fh.write(
            f"规则：`pc2_sil > {TAU}` -> `g27s10`；`pc2_sil <= {TAU}` 且 `N > 1500` -> `nh0all`；"
            f"否则 `pa1e4all`；`N < 80` -> `pa4r8s10`（小样本 override）。"
            f"稳健区间 {TAU_ROBUST}。\n\n"
        )
        fh.write(out[cols].round(3).to_markdown() + "\n\n")
        fh.write("## Summary\n\n" + summary_rows(out).round(4).to_markdown(index=False) + "\n")


def canon_numbers_check(out: pd.DataFrame, override_out: Optional[pd.DataFrame] = None) -> dict:
    """Return the canonical means for quick assertions."""
    res = {
        "routed_disc": float(out["routed_cons_km_disc"].mean()),
        "routed_spec": float(out["routed_cons_km_spec"].mean()),
        "routed_km": float(out["routed_ari_km"].mean()),
        "pca_km": float(out["ari_pca"].mean()),
        "cfg_counts": out["cfg"].value_counts().to_dict(),
    }
    if override_out is not None:
        res.update({
            "override_disc": float(override_out["routed_cons_km_disc"].mean()),
            "override_spec": float(override_out["routed_cons_km_spec"].mean()),
            "override_km": float(override_out["routed_ari_km"].mean()),
        })
    return res
