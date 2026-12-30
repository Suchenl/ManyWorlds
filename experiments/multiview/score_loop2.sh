#!/usr/bin/env bash
# Sharded re-scoring loop until outputs/multiview/queue/STOP_SCORE2 exists.
#   CUDA_VISIBLE_DEVICES=<g> bash experiments/multiview/score_loop2.sh <vlm_url> <n_shards>
set -uo pipefail
PY=python
cd ${MANYWORLDS_REPO}
export PYTHONPATH=src:${PYTHONPATH:-} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
N=${2:-4}
while [ ! -e outputs/multiview/queue/STOP_SCORE2 ]; do
  for r in outputs/multiview/runs_turbo outputs/multiview/runs_s40; do
    [ -d "$r" ] || continue
    for k in $(seq 0 $((N - 1))); do
      $PY experiments/multiview/score.py --runs "$r" --vlm-url "$1" --shard "$k/$N" > outputs/multiview/logs/score2_$k.log 2>&1 &
    done
    wait
  done
  $PY experiments/multiview/aggregate.py > outputs/multiview/logs/aggregate.log 2>&1 || true
  sleep 120
done
