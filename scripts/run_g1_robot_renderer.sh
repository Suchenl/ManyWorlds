#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ROBOTWIN_PY="${ROBOTWIN_PY:-python}"
CANARY_PY="${CANARY_PY:-python}"
OUT="${OUT:-outputs/g1_robot_renderer}"
export PYTHONPATH="${ROOT}/src:${ROOT}/../UniRobo-joint/src${PYTHONPATH:+:${PYTHONPATH}}"
"$ROBOTWIN_PY" "${ROOT}/scripts/g1_dump_robot_assets.py" --out "$OUT"
"$CANARY_PY" "${ROOT}/scripts/g1_robot_renderer_canary.py" --out "$OUT" "$@"
