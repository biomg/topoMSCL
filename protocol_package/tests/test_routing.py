# -*- coding: utf-8 -*-
import numpy as np
import pytest

from topomscL.config import CONFIGS, N_LARGE, N_SMALL, SEEDS, TAU
from topomscL.protocol import load_frozen_inputs
from topomscL.routing import (
    route_config, route_dataset, route_frame, train_args_for, train_command,
)


def test_frozen_constants():
    assert TAU == 0.51
    assert N_LARGE == 1500
    assert N_SMALL == 80
    assert SEEDS == tuple(range(10))
    assert set(CONFIGS) == {"g27s10", "nh0all", "pa1e4all", "pa4r8s10"}


def test_boundaries():
    # strict > tau
    assert route_config(0.51, 100) == "pa1e4all"
    assert route_config(0.5100001, 100) == "g27s10"
    # large-N safeguard strict > 1500
    assert route_config(0.40, 1500) == "pa1e4all"
    assert route_config(0.40, 1501) == "nh0all"
    # high side takes precedence over large N
    assert route_config(0.60, 10000) == "g27s10"
    # small-N override takes precedence and can be disabled
    assert route_config(0.40, 79) == "pa4r8s10"
    assert route_config(0.90, 79) == "pa4r8s10"
    assert route_config(0.40, 79, include_small_n=False) == "pa1e4all"
    assert route_config(0.40, 80) == "pa1e4all"
    # custom tau for sensitivity checks
    assert route_config(0.51, 100, tau=0.50) == "g27s10"
    assert route_config(0.51, 100, tau=0.52) == "pa1e4all"


def test_train_args_complete():
    for cfg in CONFIGS:
        args = train_args_for(cfg)
        assert "--arch mlp" in args and "--pca_input 32" in args
        assert "--direction_source dpt" in args and "--direction_key direction" in args
    assert "--lam_nh 5.0" in train_args_for("g27s10")
    assert "--lam_nh 0" in train_args_for("nh0all")
    assert "--n_arms 1" in train_args_for("pa1e4all")
    assert "--pca_adapt 4" in train_args_for("pa4r8s10")
    with pytest.raises(KeyError):
        train_args_for("unknown_cfg")


def test_27gold_config_counts():
    features, _, _ = load_frozen_inputs()
    assert len(features) == 27
    no_small = route_frame(features, include_small_n=False)
    assert no_small["cfg"].value_counts().to_dict() == {"pa1e4all": 19, "g27s10": 8}
    with_small = route_frame(features, include_small_n=True)
    assert with_small["cfg"].value_counts().to_dict() == {
        "pa1e4all": 19, "g27s10": 7, "pa4r8s10": 1,
    }
    assert with_small.loc["macrophage-salmonella_saliba", "cfg"] == "pa4r8s10"
    cfg, args = route_dataset(0.5065, 13410)
    assert cfg == "nh0all" and args == train_args_for("nh0all")


def test_train_command():
    cmd = train_command("g27s10", "/data/x.h5ad", "tag1", python="python", script="run_exp.py")
    assert "--tag tag1" in cmd and "--data_file /data/x.h5ad" in cmd
    assert "--lam_nh 5.0" in cmd and "--n_arms 3" in cmd
