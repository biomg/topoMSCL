# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from topoMSCL.config import FROZEN_DIR
from topoMSCL.protocol import (
    build_main_table, canon_numbers_check, load_frozen_inputs, summary_rows,
)


def _inputs():
    return load_frozen_inputs(FROZEN_DIR)


def test_main_table_byte_identical():
    features, readout, pca = _inputs()
    out = build_main_table(features, readout, pca)
    assert out.to_csv(lineterminator="\n").encode("utf-8") == (FROZEN_DIR / "route_main_table.csv").read_bytes()
    ov = pd.read_csv(FROZEN_DIR / "macrophage_override.csv")
    out_ov = build_main_table(features, readout, pca, small_n_override=ov)
    assert out_ov.to_csv(lineterminator="\n").encode("utf-8") == (
        FROZEN_DIR / "route_main_table_macoverride.csv"
    ).read_bytes()


def test_canonical_numbers_and_counts():
    features, readout, pca = _inputs()
    out = build_main_table(features, readout, pca)
    assert out.index.name == "dataset" and len(out) == 27
    assert round(out["routed_cons_km_disc"].mean(), 4) == 0.5279
    assert round(out["routed_cons_km_spec"].mean(), 4) == 0.5306
    assert round(out["routed_ari_km"].mean(), 4) == 0.4730
    assert round(out["ari_pca"].mean(), 4) == 0.3259
    assert out["cfg"].value_counts().to_dict() == {"pa1e4all": 19, "g27s10": 8}
    ov = pd.read_csv(FROZEN_DIR / "macrophage_override.csv")
    out_ov = build_main_table(features, readout, pca, small_n_override=ov)
    assert out_ov["cfg"].value_counts().to_dict() == {"pa1e4all": 19, "g27s10": 7, "pa4r8s10": 1}
    assert round(out_ov["routed_cons_km_disc"].mean(), 4) == 0.5341
    assert round(out_ov["routed_cons_km_spec"].mean(), 4) == 0.5366
    assert round(out_ov["routed_ari_km"].mean(), 4) == 0.4784
    c = canon_numbers_check(out, out_ov)
    assert round(c["override_disc"], 4) == 0.5341


def test_summary_rows():
    features, readout, pca = _inputs()
    out = build_main_table(features, readout, pca)
    s = summary_rows(out).set_index("policy")
    assert s.loc["routed_cons_km_disc", "wins_pca"] == 25
    assert s.loc["routed_ari_km", "wins_pca"] == 23
    assert round(s.loc["routed_cons_km_disc", "mean"], 4) == 0.5279
