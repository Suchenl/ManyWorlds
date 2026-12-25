#!/usr/bin/env bash
# One-shot smoke test of the bench v8 worker (run on a node: setsid nohup). Waits until some GPU has used < 2 GB for
# IDLE_MIN consecutive minutes (default 6), takes the node-global test lock (<O>/_test_lock, atomic mkdir; the first
# node wins, the others exit), and runs motion_v8_bench_track.py on <O>/test_jobs.jsonl with claims tag "test".
set -u
R=${MANYWORLDS_REPO}
F=$R/outputs/bench/cache/w1/pilot/full
O=$F/motion_v8
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=python
PP="$R/src:$T/pylib311_timm119:$T/pylib311:$T/cowtracker_src/cowtracker-HEAD"
H=$(hostname -I | awk '{print $1}')
IDLE_MIN=${IDLE_MIN:-6}
cd $R
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True NODE_IP=$H
declare -A n
while [ ! -e $O/STOP ] && [ ! -e $O/_test_lock ]; do
  for g in 0 1 2 3 4 5 6 7; do
    u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || continue
    if [ "$u" -lt 2048 ]; then n[$g]=$(( ${n[$g]:-0} + 1 )); else n[$g]=0; fi
    if [ "${n[$g]}" -ge "$IDLE_MIN" ]; then
      mkdir $O/_test_lock 2>/dev/null || exit 0
      echo "$H gpu$g $(date -Is)" > $O/_test_lock/owner
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP ionice -c3 $PY scripts/bench/motion_v8_bench_track.py --root $F \
        --jobs $O/test_jobs.jsonl --claims-tag test --gpu-label CUDA_GPU=$g
      echo "$H test exit rc=$? $(date -Is)" >> $O/_test_lock/owner
      exit 0
    fi
  done
  sleep 60
done
