#!/usr/bin/env bash
# Full public staging build (no upload). Usage: setsid nohup bash scripts/public_release/run_full.sh [OUT] &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=python
OUT=${1:-${MANYWORLDS_OUTPUT}/public_staging/manyworlds_v1}
S=scripts/public_release/build_public_release.py
export OMP_NUM_THREADS=2
mkdir -p "$OUT/_work"
nice $PY $S index  --out "$OUT" --workers 16
nice $PY $S pack   --out "$OUT" --workers 8
nice $PY $S verify --out "$OUT" --workers 8
$PY $S card --out "$OUT"
echo BUILD_DONE
