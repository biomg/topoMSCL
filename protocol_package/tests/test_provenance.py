# -*- coding: utf-8 -*-
import pandas as pd

from topomscL.provenance import (
    build_manifest, environment_info, sha256_file, verify_manifest, write_run_record,
)


def test_manifest_roundtrip_and_tamper(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.csv"
    a.write_text("hello", encoding="utf-8")
    b.write_text("x,y\n1,2\n", encoding="utf-8")
    man = build_manifest([a, b], root=tmp_path)
    assert len(man) == 2
    vr = verify_manifest(man, root=tmp_path)
    assert vr["pass"].all()
    b.write_text("tampered", encoding="utf-8")
    vr2 = verify_manifest(man, root=tmp_path)
    assert not vr2["pass"].all()
    assert sha256_file(a) == man.loc[0, "sha256"]


def test_environment_and_run_record(tmp_path):
    info = environment_info()
    assert "config_fingerprint" in info and "protocol" in info
    out = tmp_path / "run.json"
    rec = write_run_record(out, extra={"note": "test"})
    assert out.exists() and rec["protocol"]["tau"] == 0.51
