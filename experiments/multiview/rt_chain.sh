#!/usr/bin/env bash
# RoboTransfer multi-view passes on one GPU (claims make concurrent GPUs safe). Usage: rt_chain.sh <gpu> [wait_pid]
set -uo pipefail
REPO=${MANYWORLDS_REPO}
cd "$REPO"
GPU=$1; WAIT=${2:-}
if [ -n "$WAIT" ]; then while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=${MANYWORLDS_THIRD_PARTY}/baselines/RoboTransfer:src
PY=python
for pass in 1 2; do
  for ref in indep warp_fillindep_robotsrc; do
    $PY experiments/multiview/run_robotransfer_mv.py --ref $ref
  done
done
echo CHAIN_DONE
