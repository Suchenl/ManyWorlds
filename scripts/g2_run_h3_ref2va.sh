#!/usr/bin/env bash
# MiniMax-H3 Ref2VA on gpu-cluster Weights stay on GPU (no CPU offload).
# Opt-in host paging only: pass --cpu-offload or H3_CPU_OFFLOAD=1.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
H3PY=python
OUT="$REPO/outputs/g2_zero_train/minimax_h3"
LOG="$REPO/outputs/g2_zero_train/logs"
mkdir -p "$LOG" "$OUT"

export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONPATH="$DSS:$REPO/src:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU="${1:-2}"
if [[ $# -gt 0 ]]; then
  shift
fi
export PYTHONUNBUFFERED=1

if [[ -n "${H3_SERVER_URL:-}" ]]; then
  exec "$H3PY" -u "$REPO/scripts/h3_ref2va_client.py" \
    --server "$H3_SERVER_URL" \
    --robot-rgb-dir "$REPO/outputs/g2_zero_train/proxies/robot_rgb" \
    --out "$OUT/ref2va_tabletop_apple.mp4" \
    "$@"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
exec "$H3PY" -u "$REPO/scripts/g2_h3_ref2va_scene_complete.py" \
  --robot-rgb-dir "$REPO/outputs/g2_zero_train/proxies/robot_rgb" \
  --out "$OUT/ref2va_tabletop_apple.mp4" \
  "$@"
