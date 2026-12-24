#!/usr/bin/env bash
# Minimal example: protocol self-check + figure regeneration (CPU only).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

echo "[1/2] protocol self-check"
( cd "$ROOT/protocol_package" && python -m topomscL verify && python -m pytest -q )

echo "[2/2] regenerate figures"
( cd "$ROOT" && python make_figures.py )

echo "done"
