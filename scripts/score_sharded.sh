#!/usr/bin/env bash
# Score a run root with one scorer process per listed GPU on the current node; waits for all.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/score_sharded.sh <run_root> <vlm_url> "0 1 2" [extra args]
# Multi-node: SHARD_OFFSET=<first global shard> TOTAL_SHARDS=<global count>.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
PY=python
ROOT="${1:?run_root}"; VLM="${2:?vlm_url}"; GPUS="${3:?gpu list}"; shift 3
cd "$REPO"
mkdir -p "$ROOT/../score_logs"
n=$(wc -w <<< "$GPUS")
k="${SHARD_OFFSET:-0}"
total="${TOTAL_SHARDS:-$n}"
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES="$g" HF_HUB_OFFLINE=1 PYTHONPATH="$REPO/src:$REPO/scripts" no_proxy='*' \
    "$PY" scripts/score_action_preserving_runs.py --run-root "$ROOT" \
    --acceptance ${ACCEPTANCE:-configs/experiments/acceptance_v3.json} --vlm-url "$VLM" \
    --shard "$k" --num-shards "$total" "$@" > "$ROOT/../score_logs/shard$k.log" 2>&1 &
  k=$((k + 1))
done
wait
echo "scored $ROOT shards ${SHARD_OFFSET:-0}..$((k - 1)) of $total"
