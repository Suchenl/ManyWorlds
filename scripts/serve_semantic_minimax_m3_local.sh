#!/usr/bin/env bash
# ManyWorlds resident semantic VLM.
# Serving recipe intentionally mirrors Suchenl/Open-Robot-Harness
# scripts/serve_minimax_m3_local.sh so both projects use the same tested stack.
set -euo pipefail

MODEL_PATH="${UNIROBO_MINIMAX_MODEL_PATH:-${MANYWORLDS_MODELS}/MiniMax/MiniMax-M3}"
MODEL_NAME="${UNIROBO_SEMANTIC_MODEL_NAME:-unirobo-minimax-m3}"
PORT="${UNIROBO_SEMANTIC_MODEL_PORT:-8001}"
TP="${UNIROBO_MINIMAX_TP:-8}"
MAX_LEN="${UNIROBO_MINIMAX_MAX_MODEL_LEN:-32768}"
VLLM_BIN="${UNIROBO_VLLM_BIN:-${HOME}/venvs/vllm-nightly/bin/vllm}"
if [ ! -x "$VLLM_BIN" ]; then
  VLLM_BIN="vllm"
fi

VENV_ROOT="$(cd "$(dirname "$VLLM_BIN")/.." && pwd)"
NVIDIA_LIBS=""
for _libdir in "$VENV_ROOT"/lib/python*/site-packages/nvidia/*/lib; do
  if [ -d "$_libdir" ]; then
    NVIDIA_LIBS="${NVIDIA_LIBS:+$NVIDIA_LIBS:}$_libdir"
  fi
done
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export PATH="${VENV_ROOT}/bin:/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
ATTN_BACKEND="${UNIROBO_MINIMAX_ATTENTION_BACKEND:-FLASH_ATTN}"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --block-size 128 \
  --attention-backend "$ATTN_BACKEND" \
  --max-model-len "$MAX_LEN" \
  --reasoning-parser minimax_m3 \
  --trust-remote-code
