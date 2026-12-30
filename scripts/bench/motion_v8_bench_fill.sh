#!/usr/bin/env bash
# Low-priority gate v8 motion tracking for ManyWorlds-Bench on one node (run on the node itself: setsid nohup).
# Every 60 s: if production v8 work (scripts/dataset/prod/motion_v8_fill.sh or after_gen_v8.sh, not stopped for this
# node) or the bench W1 rescore (full/node_loop2.sh with unclaimed jobs) is alive on this node, write
# <O>/_yield_<ip> = "yield" (our workers exit after their current group) and start nothing. Otherwise write "run" and
# start one scripts/bench/motion_v8_bench_track.py worker on each allowed GPU that has used < 2 GB for IDLE_MIN
# consecutive checks (default 7 > node_loop2's 5-min period, so the higher-priority launchers see a freed card first).
#   GPUS      allowed GPUs (default all 8)       IDLE_MIN  consecutive idle checks before taking a card
# Stops on <O>/STOP, STOP_<ip>, STOP_<short hostname>, or once the queue is drained and no worker of ours is left.
set -u
R=${MANYWORLDS_REPO}
F=$R/outputs/bench/cache/w1/pilot/full
O=$F/motion_v8
P=${MANYWORLDS_OUTPUT}/prod/motion_v8
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=python
PP="$R/src:$T/pylib311_timm119:$T/pylib311:$T/cowtracker_src/cowtracker-HEAD"
TAG=${TAG:-a}
IDLE_MIN=${IDLE_MIN:-7}
H=$(hostname -I | awk '{print $1}')
HS=$(hostname -s)
L=$O/logs
mkdir -p $L
exec 9> /tmp/motion_v8_bench_fill.lock
flock -n 9 || { echo "$(date -Is) $H fill already running" >> $L/fill.log; exit 0; }
cd $R
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True NODE_IP=$H
declare -A idle_n
echo "$(date -Is) $H fill start pid $$ GPUS=${GPUS:-all} TAG=$TAG IDLE_MIN=$IDLE_MIN" >> $L/fill.log
prio() {  # prints the reason when higher-priority work wants this node
  if pgrep -f "prod/(motion_v8_fill|after_gen_v8)\.sh" > /dev/null \
     && [ ! -e $P/STOP ] && [ ! -e $P/STOP_$H ] && [ ! -e $P/STOP_$HS ]; then
    echo prod_v8; return
  fi
  if pgrep -f "node_loop2?\.sh" > /dev/null && [ ! -e $F/queue/STOP2 ]; then
    nc=$(ls $F/queue/claims | wc -l)
    nj=$($PY -c "import json;print(len(json.load(open('$F/queue/jobs.json'))))" 2>/dev/null || echo 999999)
    [ "$nc" -lt "$nj" ] && { echo "bench_w1 $nc/$nj"; return; }
  fi
}
last=""
while [ ! -e $O/STOP ] && [ ! -e $O/STOP_$H ] && [ ! -e $O/STOP_$HS ]; do
  re_all="motion_v8_bench_trac[k].py.*--claims-tag $TAG"
  running=$(pgrep -fc "$re_all")
  why=$(prio)
  if [ -n "$why" ]; then
    echo "yield $(date +%s) $why" > $O/_yield_$H
    [ "$last" != "$why" ] && echo "$(date -Is) $H yield ($why), running=$running" >> $L/fill.log
    last=$why
    idle_n=()
    sleep 60
    continue
  fi
  echo "run $(date +%s)" > $O/_yield_$H
  [ -n "$last" ] && echo "$(date -Is) $H no higher-priority work, resume" >> $L/fill.log
  last=""
  jm=$(stat -c %Y $O/jobs.jsonl 2>/dev/null || echo 0)
  if [ "$(cat $O/_drained 2>/dev/null)" = "$jm 99 $TAG" ]; then
    [ "$running" = 0 ] && break
    sleep 60
    continue
  fi
  for g in ${GPUS:-0 1 2 3 4 5 6 7}; do
    re="motion_v8_bench_trac[k].py.*--gpu-label CUDA_GPU=$g( |$)"
    if pgrep -f "$re" > /dev/null; then idle_n[$g]=0; continue; fi
    u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || continue
    if [ "$u" -lt 2048 ]; then idle_n[$g]=$(( ${idle_n[$g]:-0} + 1 )); else idle_n[$g]=0; fi
    [ "${idle_n[$g]}" -ge "$IDLE_MIN" ] || continue
    log=$L/w_${H}_g${g}_$(date +%m%d%H%M%S).log
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup ionice -c3 $PY scripts/bench/motion_v8_bench_track.py \
      --root $F --claims-tag $TAG --gpu-label CUDA_GPU=$g > $log 2>&1 < /dev/null &
    echo "$(date -Is) $H start gpu$g pid $! -> $log" >> $L/fill.log
    idle_n[$g]=0
    sleep 20   # the worker's 2.5 GB placeholder makes the card look busy before the next check
  done
  sleep 60
done
echo "$(date -Is) $H fill exit" >> $L/fill.log
