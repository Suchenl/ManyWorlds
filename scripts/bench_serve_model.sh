#!/usr/bin/env bash
# Resident UniRobo-Bench generator backend on a remote GPU. Never start this on the Cursor host.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/bench_serve_model.sh <backend> <gpu> <port> [backend-kwargs-json]
# Backends: wan_vace wan_animate2 qwen_image_edit cosmos_transfer robotransfer anchordream cosmos_predict2_base cosmos_predict25
# MiniMax-H3 keeps its own server: scripts/h3_serve.sh.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
BASE=${MANYWORLDS_THIRD_PARTY}/baselines
DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2

BACKEND="${1:?backend}"
GPU="${2:?gpu index}"
PORT="${3:?port}"
KWARGS="${4:-}"
[[ -n "$KWARGS" ]] || KWARGS='{}'

case "$BACKEND" in
  wan_vace|wan_animate2|qwen_image_edit)
    PY="$ENVS/helios/bin/python"; EXTRA="$DSS" ;;
  cosmos_transfer|cosmos_predict25)
    PY="$ENVS/ubench-cosmos-transfer/bin/python"; EXTRA="$BASE/cosmos-transfer2.5" ;;
  anchordream|cosmos_predict2_base)
    PY="$ENVS/ubench-cosmos-predict2/bin/python"; EXTRA="$BASE/AnchorDream"
    export ANCHORDREAM_DATA_ROOT="$REPO/outputs/bench/servers/_work/anchordream_$(hostname -s)_${GPU}_${PORT}" ;;
  robotransfer)
    PY="$ENVS/ubench-robotransfer/bin/python"; EXTRA="$BASE/RoboTransfer" ;;
  *) echo "unknown backend $BACKEND" >&2; exit 2 ;;
esac
[[ -x "$PY" ]] || { echo "missing env python $PY" >&2; exit 3; }
exec 8>"/tmp/ubench_serve_${BACKEND}_${PORT}.lock"
flock -n 8 || { echo "$BACKEND already serving on port $PORT on this node" >&2; exit 0; }

export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONPATH="$EXTRA:$REPO/src:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$REPO/outputs/bench/servers/logs"
exec "$PY" -u -m manyworlds.bench.models.server --backend "$BACKEND" --port "$PORT" --backend-kwargs "$KWARGS"
