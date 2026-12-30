#!/usr/bin/env bash
# Stand-in for the after_gen_v8.sh waiter of a lost generation node: runs that node's W1 score shards and v7 tracker
# fallback shards on this node's idle GPUs, then writes the lost node's _score_done / _fb_done markers so NODE 0's
# waiter can continue to the release stats. Logs are named after the lost node with a "proxy" suffix.
# Usage: LOST=127.0.0.1 NODE=1 nohup bash scripts/dataset/prod/after_gen_v8_proxy.sh > <W>/motion_v8/logs/proxy_<lost>.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=python
NNODE=${NNODE:-4}
LOST=${LOST:?lost node ip}
NODE=${NODE:?NODE index of the lost node}
M=h3_sv_turbo
O=$W/motion_v8
L=$O/logs
FB=$O/fallback_v3.units
H=$(hostname -I | awk '{print $1}')
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp
log() { echo "$(date -Is) $H proxy($LOST) $*" | tee -a $L/after_gen.log; }

# idle_gpus: cards with < 2 GB used
idle_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}'; }

# run shards "$@" (one per idle card, two per card), wait for all
run_shards() {
  local kind=$1; shift
  local todo="$*" pids="" g
  while [ -n "$todo" ]; do
    for g in $(idle_gpus) $(idle_gpus); do
      [ -z "$todo" ] && break
      s=${todo%% *}; todo=$(echo $todo | cut -s -d' ' -f2-)
      if [ "$kind" = score ]; then
        extra="--shard $s --nshard $((NNODE * 12))"
      else
        extra="--units-file $FB --overwrite --shard $s --nshard $((NNODE * 8)) --gpu-label CUDA_GPU=$g"
      fi
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup $PY scripts/bench_score_preservation.py --model $M \
        --bench-root $W --skip-vlm --skip-dreamsim --gate-only $([ "$kind" = score ] && echo --skip-tracker) $extra \
        > $L/${kind}_${LOST}_proxy_$s.log 2>&1 < /dev/null &
      pids="$pids $!"
      log "$kind shard $s gpu$g pid $!"
      sleep 20
    done
    [ -n "$todo" ] && sleep 120
  done
  for p in $pids; do while kill -0 $p 2> /dev/null; do sleep 60; done; done
}

log "start NODE=$NODE/$NNODE"
if [ ! -e $O/_score_done/$LOST ]; then
  run_shards score $(seq $((NODE * 12)) $((NODE * 12 + 11)))
  touch $O/_score_done/$LOST
  log "score shards done"
fi
while [ ! -e $FB ]; do sleep 120; done
if [ ! -e $O/_fb_done/$LOST ]; then
  run_shards fallback $(seq $((NODE * 8)) $((NODE * 8 + 7)))
  touch $O/_fb_done/$LOST
  log "fallback shards done"
fi
log "exit"
