# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from topoMSCL.config import FROZEN_DIR
from topoMSCL.protocol import load_frozen_inputs
from topoMSCL.stats import (
    holm_adjust, load_readouts, loocv_summary, paired_bootstrap_ci, run_loocv,
)


def test_holm_adjust_known():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_paired_bootstrap_ci():
    d = np.linspace(0.01, 0.2, 27)
    r1 = paired_bootstrap_ci(d, n_boot=2000, seed=1)
    r2 = paired_bootstrap_ci(d, n_boot=2000, seed=1)
    assert r1 == r2
    assert r1["ci_lo"] < r1["mean"] < r1["ci_hi"]
    assert r1["n"] == 27


def test_loocv_canonical_values():
    features, readout, pca = load_frozen_inputs(FROZEN_DIR)
    ld = run_loocv(features, readout, metric="cons_km_disc", feature="pc2_sil")
    assert len(ld) == 27
    assert round(float(ld["loocv_ari"].mean()), 4) == 0.5150
    ld2 = run_loocv(features, readout, metric="cons_km_spec", feature="pc2_sil")
    assert round(float(ld2["loocv_ari"].mean()), 4) == 0.5182
    # wins vs PCA32
    base = pca.reindex(ld.index)
    assert int((ld["loocv_ari"] > base).sum()) == 23


def test_loocv_summary_bootstrap():
    features, readout, pca = load_frozen_inputs(FROZEN_DIR)
    s = loocv_summary(features, readout, pca)
    row = s.set_index("metric").loc["cons_disc"]
    assert round(row["mean"], 4) == 0.5150
    assert abs(row["ci_lo"] - 0.1146) < 0.01
    assert row["wins"] == 23
