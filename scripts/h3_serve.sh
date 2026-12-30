#!/usr/bin/env bash
# Resident MiniMax-H3 Ref2VA on a B200 GPU. Never start this on the Cursor host.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/h3_serve.sh full|turbo [gpu] [port]
set -euo pipefail
REPO=${MANYWORLDS_REPO}
DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
H3PY=python
END="${H3_ENDPOINT_DIR:-$REPO/outputs/h3_servers}"
mkdir -p "$END"

VARIANT="${1:-full}"
GPU="${2:-}"
PORT="${3:-}"
if [[ "$VARIANT" == "full" ]]; then
  GPU="${GPU:-2}"
  PORT="${PORT:-18080}"
elif [[ "$VARIANT" == "turbo" ]]; then
  GPU="${GPU:-3}"
  PORT="${PORT:-18081}"
else
  echo "usage: $0 full|turbo [gpu] [port]" >&2
  exit 2
fi

export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONPATH="$DSS:$REPO/src:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONUNBUFFERED=1

HOSTIP="$(hostname -I | awk '{print $1}')"
# H3_SERVER_ARGS, e.g. "--cpu-offload" on <120 GB GPUs such as RTX PRO 5000 72GB.
# shellcheck disable=SC2086
exec "$H3PY" -u "$REPO/scripts/h3_ref2va_server.py" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --variant "$VARIANT" \
  --endpoint-file "$END/${VARIANT}_${HOSTIP}_${PORT}.json" \
  ${H3_SERVER_ARGS:-}
