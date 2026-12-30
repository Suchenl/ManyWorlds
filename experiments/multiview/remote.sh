#!/usr/bin/env bash
# Launch one detached H3 worker on a remote GPU. Usage (via tgpu):
#   bash experiments/multiview/remote.sh <gpu> <log_name> <python args...>
set -euo pipefail
REPO=${MANYWORLDS_REPO}
DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
H3PY=python
GPU=$1; LOG=$2; shift 2
cd "$REPO"
mkdir -p outputs/multiview/logs
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONPATH="$DSS:$REPO/src:${PYTHONPATH:-}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
nohup "$H3PY" -u "$@" > "outputs/multiview/logs/$LOG.log" 2>&1 < /dev/null &
echo "$(hostname) gpu=$GPU pid=$! log=$LOG" | tee -a outputs/multiview/logs/pids.txt
