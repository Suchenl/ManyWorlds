#!/usr/bin/env bash
# Qwen local serving recipe mirrored from Open-Robot-Harness.
set -euo pipefail

BACKEND="${UNIROBO_QWEN_BACKEND:-vllm}"
MODEL_PATH="${UNIROBO_QWEN_MODEL_PATH:?set UNIROBO_QWEN_MODEL_PATH to Qwen3-VL/Qwen3.8 weights}"
MODEL_NAME="${UNIROBO_SEMANTIC_MODEL_NAME:-unirobo-qwen}"
PORT="${UNIROBO_QWEN_PORT:-8000}"
TP="${UNIROBO_QWEN_TP:-1}"
MAX_LEN="${UNIROBO_QWEN_MAX_MODEL_LEN:-262144}"
# Set UNIROBO_QWEN_REASONING_PARSER= (empty) for Instruct models; the qwen3
# parser otherwise moves the whole answer into `reasoning` and nulls `content`.
REASONING_PARSER="${UNIROBO_QWEN_REASONING_PARSER-qwen3}"

if [[ "$BACKEND" == "vllm" ]]; then
  args=(serve "$MODEL_PATH" --served-model-name "$MODEL_NAME" --port "$PORT"
        --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN")
  if [[ -n "$REASONING_PARSER" ]]; then args+=(--reasoning-parser "$REASONING_PARSER"); fi
  exec vllm "${args[@]}"
elif [[ "$BACKEND" == "sglang" ]]; then
  exec python -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --port "$PORT" \
    --tp-size "$TP" \
    --context-length "$MAX_LEN"
else
  echo "Unsupported UNIROBO_QWEN_BACKEND=$BACKEND (use vllm or sglang)" >&2
  exit 2
fi
