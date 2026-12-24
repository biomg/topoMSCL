"""Statistics and fixed-feature LOOCV reproduction for the 27-gold protocol."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .config import LOOCV_TAGS


def paired_bootstrap_ci(
    diff: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261216,
    alpha: float = 0.05,
) -> dict:
    """Dataset-level paired bootstrap CI for the mean difference."""
    d = np.asarray(diff, dtype=float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("diff must be a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(n_boot), d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_boot_le0": float((means <= 0).mean()),
        "n": int(d.size),
        "n_boot": int(n_boot),
    }


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def wilcoxon_greater(diff: Sequence[float]) -> float:
    try:
        return float(stats.wilcoxon(np.asarray(diff, dtype=float), alternative="greater").pvalue)
    except ValueError:
        return float("nan")


def wilcoxon_two_sided(diff: Sequence[float]) -> float:
    try:
        return float(stats.wilcoxon(np.asarray(diff, dtype=float)).pvalue)
    except ValueError:
        return float("nan")


# ------------------------------------------------------------------ LOOCV
def pivot_metric(readout: pd.DataFrame, metric: str, datasets: Iterable[str]) -> pd.DataFrame:
    p = readout.pivot_table(index="dataset", columns="tag", values=metric, aggfunc="first")
    return p.reindex(list(datasets))


def load_readouts(paths: Sequence[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["dataset", "tag"])


def _search_single_split(C: pd.DataFrame, F: pd.DataFrame, feature_cols: Sequence[str]):
    """Find best single config or ordered (feature threshold -> config pair).

    Returns (score, rule) where rule is ("cfg", name) or
    ("split", feature, threshold, A, B). Exact port of the reference
    implementation so LOOCV numbers reproduce to 4 decimals.
    """
    y = C.index.tolist()
    arr = C.values
    n = len(y)
    names = C.columns.tolist()

    sums = arr.sum(0)
    bi = int(np.argmax(sums))
    best = (float(sums[bi] / n), ("cfg", names[bi]))
    for col in feature_cols:
        v = F.loc[y, col].astype(float).values
        u = np.unique(v)
        if len(u) < 2:
            continue
        for thr in (u[:-1] + u[1:]) / 2:
            left = v <= thr
            right = ~left
            if left.sum() == 0 or right.sum() == 0:
                continue
            ls = arr[left].sum(0)
            rs = arr[right].sum(0)
            for a in range(len(names)):
                cand = ls[a] + rs
                cand[a] = -1
                b = int(np.argmax(cand))
                val = float((ls[a] + rs[b]) / n)
                if val > best[0]:
                    best = (val, ("split", col, float(thr), names[a], names[b]))
    return best


def _apply_rule(rule, ds: str, F: pd.DataFrame) -> str:
    if rule[0] == "cfg":
        return rule[1]
    _, col, thr, a, b = rule
    return a if float(F.loc[ds, col]) <= thr else b


def run_loocv(
    features: pd.DataFrame,
    readout: pd.DataFrame,
    metric: str = "cons_km_disc",
    feature: str | None = "pc2_sil",
    *,
    tags: Sequence[str] = LOOCV_TAGS,
    verbose: bool = False,
) -> pd.DataFrame:
    """Leave-one-dataset-out CV with a fixed feature set (default `pc2_sil`).

    Parameters
    ----------
    features : DataFrame indexed by dataset, containing candidate feature
        columns plus `pc2_sil`.
    readout : long readout table with columns dataset, tag, and <metric>.
    metric : readout column, e.g. `cons_km_disc` / `cons_km_spec`.
    feature : fixed feature name; None/'all' searches all numeric features
        (the 26-feature search is known to overfit, documented for audit).
    """
    F = features.copy()
    P = pivot_metric(readout, metric, F.index)
    C = pd.DataFrame({t: P[t] for t in tags if t in P.columns}).dropna(axis=1)
    if C.empty:
        raise ValueError(f"no readout tags found for metric {metric!r}")
    if feature in (None, "all"):
        cols = [
            c for c in F.columns
            if c != "emb_dim" and pd.api.types.is_numeric_dtype(F[c]) and F[c].notna().all()
        ]
    else:
        if feature not in F.columns:
            raise KeyError(feature)
        cols = [feature]
    dss = C.index.tolist()
    val, rule = _search_single_split(C, F, cols)
    preds = {}
    for d in dss:
        tr = [x for x in dss if x != d]
        _, rl = _search_single_split(C.loc[tr], F, cols)
        preds[d] = _apply_rule(rl, d, F)
    loo = np.array([C.loc[d, preds[d]] for d in dss], dtype=float)
    if verbose:
        print(f"[LOOCV {metric}] in-sample={val:.4f} rule={rule} loocv_mean={loo.mean():.4f}")
    return pd.DataFrame({"loocv_cfg": pd.Series(preds), "loocv_ari": loo}, index=dss)


def loocv_summary(
    features: pd.DataFrame,
    readout: pd.DataFrame,
    pca: pd.Series,
    metrics: Sequence[tuple[str, str]] = (("cons_km_disc", "cons_disc"), ("cons_km_spec", "cons_spec")),
    *,
    feature: str | None = "pc2_sil",
) -> pd.DataFrame:
    """Run LOOCV for several metrics and add paired bootstrap / Wilcoxon stats."""
    rows = []
    for col, label in metrics:
        ld = run_loocv(features, readout, metric=col, feature=feature)
        base = pca.reindex(ld.index).astype(float)
        diff = ld["loocv_ari"].values - base.values
        b = paired_bootstrap_ci(diff)
        rows.append({
            "metric": label,
            "mean": float(ld["loocv_ari"].mean()),
            "pca_mean": float(base.mean()),
            "mean_diff": b["mean"],
            "ci_lo": b["ci_lo"],
            "ci_hi": b["ci_hi"],
            "p_boot_le0": b["p_boot_le0"],
            "p_wilcoxon": wilcoxon_greater(diff),
            "wins": int((diff > 0).sum()),
            "n": len(diff),
        })
    return pd.DataFrame(rows)
