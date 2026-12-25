#!/usr/bin/env bash
# PhyJudge-9B (Qwen3.5-9B + LoRA "phyjudge") on vLLM, mirroring PhyGround scripts/serve_judge.sh.
# Remote only: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/bench_realism_phyjudge_serve.sh [gpu] [port]
# Writes outputs/bench/realism_logs/phyjudge_endpoint.json so clients can find it.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
PY=python
GPU="${1:-0}"
PORT="${2:-29673}"
cd "$REPO"
BASE="$($PY -c 'import sys; sys.path.insert(0,"src"); from manyworlds.bench.paths import resolve; print(resolve("metrics","qwen3_5_9b"))')"
LORA="$($PY -c 'import sys; sys.path.insert(0,"src"); from manyworlds.bench.paths import resolve; print(resolve("metrics","phyjudge_9b_lora"))')"
HOSTIP="$(hostname -I | awk '{print $1}')"
mkdir -p outputs/bench/realism_logs
echo "{\"api_base\": \"http://${HOSTIP}:${PORT}/v1\", \"model\": \"phyjudge\", \"gpu\": \"${GPU}\", \"pid\": $$}" \
  > outputs/bench/realism_logs/phyjudge_endpoint.json
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PY" -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 --port "$PORT" \
  --model "$BASE" --served-model-name qwen3_5_9b \
  --enable-lora --lora-modules "phyjudge=${LORA}" --max-lora-rank 32 \
  --enforce-eager --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --limit-mm-per-prompt '{"video": 1}' --reasoning-parser deepseek_r1
