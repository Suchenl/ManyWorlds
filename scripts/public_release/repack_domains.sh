#!/usr/bin/env bash
# Re-index, then rebuild only the shards of the given domains (after metadata for them changed), verify, card.
# Usage: setsid nohup bash scripts/public_release/repack_domains.sh OUT DOMAIN... > OUT/_work/repack.log 2>&1 &
# Waits for a running run_full.sh build on OUT to finish first.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=python
OUT=$1; shift
S=scripts/public_release/build_public_release.py
export OMP_NUM_THREADS=2
while pgrep -f "build_public_release.py (index|pack|verify) --out $OUT" > /dev/null; do sleep 60; done
nice $PY $S index --out "$OUT" --workers 16
for d in "$@"; do rm -rf "$OUT/pairs/$d" "$OUT/sources/$d"; done
nice $PY $S pack   --out "$OUT" --workers 8
nice $PY $S verify --out "$OUT" --workers 8
$PY $S card --out "$OUT"
echo REPACK_DONE
