#!/usr/bin/env bash
# Re-score new runs every few minutes until outputs/multiview/queue/STOP_SCORE exists.
#   CUDA_VISIBLE_DEVICES=<g> bash experiments/multiview/score_loop.sh <vlm_url>
set -uo pipefail
PY=python
cd ${MANYWORLDS_REPO}
export PYTHONPATH=src:${PYTHONPATH:-} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while [ ! -e outputs/multiview/queue/STOP_SCORE ]; do
  for r in outputs/multiview/runs_turbo outputs/multiview/runs_s40; do
    [ -d "$r" ] && $PY experiments/multiview/score.py --runs "$r" --vlm-url "$1"
  done
  $PY experiments/multiview/aggregate.py || true
  sleep 240
done
