"""Provenance: deterministic SHA-256 manifests, environment + config metadata."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd

from . import __version__
from .config import protocol_dict, protocol_fingerprint


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def environment_info() -> dict:
    import scipy
    import sklearn

    info = {
        "topoMSCL_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "config_fingerprint": protocol_fingerprint(),
        "protocol": protocol_dict(),
    }
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["git_commit"] = out
    except Exception:
        info["git_commit"] = None
    return info


def build_manifest(
    files: Iterable,
    *,
    root: Optional[Path] = None,
    with_size: bool = True,
) -> pd.DataFrame:
    root = Path(root) if root is not None else Path.cwd()
    rows: List[dict] = []
    for item in files:
        p = Path(item)
        ap = p if p.is_absolute() else root / p
        rel = str(p.relative_to(root)) if p.is_absolute() and root in p.parents else str(p)
        rows.append({
            "file": rel,
            "sha256": sha256_file(ap),
            "bytes": ap.stat().st_size if with_size else None,
        })
    return pd.DataFrame(rows)


def write_manifest_csv(files: Iterable, out_path, *, root: Optional[Path] = None) -> pd.DataFrame:
    df = build_manifest(files, root=root)
    df.to_csv(out_path, index=False, lineterminator="\n")
    return df


def verify_manifest(manifest: pd.DataFrame, *, root: Optional[Path] = None) -> pd.DataFrame:
    root = Path(root) if root is not None else Path.cwd()
    rows = []
    for _, r in manifest.iterrows():
        p = Path(r["file"])
        ap = p if p.is_absolute() else root / p
        exists = ap.exists()
        got = sha256_file(ap) if exists else None
        rows.append({
            "file": r["file"],
            "exists": exists,
            "expected": r["sha256"],
            "got": got,
            "pass": bool(exists and got == r["sha256"]),
        })
    return pd.DataFrame(rows)


def write_run_record(out_path, *, inputs: Mapping[str, str] | None = None, extra: Optional[dict] = None) -> dict:
    rec = environment_info()
    rec["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    if inputs:
        rec["inputs"] = dict(inputs)
    if extra:
        rec.update(extra)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return rec
