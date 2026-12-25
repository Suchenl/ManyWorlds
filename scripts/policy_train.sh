#!/usr/bin/env bash
# Train (or --eval_only) one released-recipe robomimic config on a GPU node, detached.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/policy_train.sh <config.json> <gpu> <log> [--eval_only]
set -euo pipefail
CFG="${1:?config}"; GPU="${2:?gpu}"; LOG="${3:?log}"; shift 3
ROBOMIMIC=${MANYWORLDS_THIRD_PARTY}/baselines/anchordream_sim/robomimic
PY=python
export CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH=${MANYWORLDS_HOME}/.cache/osmesa/lib WANDB_MODE=disabled HF_HUB_OFFLINE=1
export ROBOMIMIC_CLIP_MODEL=${MANYWORLDS_MODELS}/openai/clip-vit-large-patch14
mkdir -p "$(dirname "$LOG")"
cd "$ROBOMIMIC"
nohup "$PY" robomimic/scripts/train.py --config "$CFG" "$@" > "$LOG" 2>&1 < /dev/null &
echo "started $(basename "$CFG") gpu=$GPU pid=$!"
