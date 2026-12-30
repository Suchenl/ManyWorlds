#!/usr/bin/env bash
# Waiter on one v3 generation node (run on the node, nohup): hands the node from generation to gate v8.
#   1. wait until this node has no dataset_generate_turbo.py worker; start motion_v8_fill.sh on the GPUs score.sh
#      does not use (GPU 6 on NODE 0, GPUs 6-7 elsewhere); rebuild the motion queue with the new v3 units
#   2. wait until every node in GEN_NODES is done; NODE 0 rebuilds the final queue (<W>/motion_v8/_final_jobs)
#   3. v3 gate scoring: score.sh NODE/NNODE with W1_FLAGS="--gate-only --skip-tracker" (no v7 CoWTracker pass; gate v8
#      takes the motion check from motion_v8); 5 min later the filler may take every idle GPU of the node
#   4. once every node has scored and every tier <= 2 motion group is done: NODE 0 caps the trackers at tier 2
#      (MAX_TIER), lists the v3 units that fall back to the v7 pck check (no motion keys / coverage < 0.3), and every
#      node scores its shards of them with the tracker (--units-file --overwrite) on idle GPUs; then tier 3 resumes
#   5. NODE 0: gate v8 picks + release stats (outputs/tmp/kp_redesign/v8_stats.py)
# Usage (on node k of GEN_NODES):  NODE=k nohup bash scripts/dataset/prod/after_gen_v8.sh > <W>/motion_v8/logs/after_gen_<ip>.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=python
GEN_NODES=${GEN_NODES:-"127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1"}
NODE=${NODE:?NODE index in GEN_NODES}
NNODE=$(echo $GEN_NODES | wc -w)
O=$W/motion_v8
L=$O/logs
H=$(hostname -I | awk '{print $1}')
M=h3_sv_turbo
FB=$O/fallback_v3.units
mkdir -p $L $O/_gen_done $O/_score_done $O/_fb_done
cd $R
log() { echo "$(date -Is) $H $*" | tee -a $L/after_gen.log; }
build() { flock $O/.build.lock $PY scripts/dataset/motion_v8_queue.py build --root $W >> $L/build_$H.log 2>&1; }
all_marked() { for ip in $GEN_NODES; do [ -e $1/$ip ] || return 1; done; }
fill_running() { pgrep -f "motion_v8_fil[l].sh" > /dev/null; }
start_fill() { fill_running || { setsid nohup bash scripts/dataset/prod/motion_v8_fill.sh >> $L/fill_$H.out 2>&1 < /dev/null & }; }
[ -e $O/STOP ] && exit 0

log "waiter NODE=$NODE/$NNODE pid $$"
while pgrep -f "dataset_generate_turb[o].py" > /dev/null; do sleep 120; done
log "generation finished on this node"
[ "$NODE" = 0 ] && echo "6" > $O/_gpus_$H || echo "6 7" > $O/_gpus_$H
build
start_fill
touch $O/_gen_done/$H

while ! all_marked $O/_gen_done; do sleep 120; done
if [ "$NODE" = 0 ]; then build && touch $O/_final_jobs; log "final queue built"; fi

log "score.sh NODE=$NODE (skip-tracker)"
M=$M NODE=$NODE NNODE=$NNODE W1_FLAGS="--gate-only --skip-tracker" setsid nohup bash scripts/dataset/prod/score.sh \
  > $L/score_v3_$H.out 2>&1 < /dev/null &
SC=$!
sleep 300
echo "0 1 2 3 4 5 6 7" > $O/_gpus_$H
while kill -0 $SC 2> /dev/null; do sleep 120; done
touch $O/_score_done/$H
log "score.sh done"

# ---- v7 tracker fallback for the v3 units without usable v8 motion keys
while ! all_marked $O/_score_done; do sleep 120; done
if [ "$NODE" = 0 ]; then
  until $PY scripts/dataset/motion_v8_queue.py tierdone --root $W --tier 2 >> $L/tierdone.log 2>&1; do sleep 300; done
  echo 2 > $O/MAX_TIER
  $PY scripts/dataset/motion_v8_queue.py fallback --root $W --run $M --manifest manifest_v3_new.jsonl --out $FB.tmp \
    >> $L/fallback.log 2>&1 && mv $FB.tmp $FB
  log "fallback list $(wc -l < $FB) units"
fi
while [ ! -e $FB ]; do sleep 120; done
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
NSH=$((NNODE * 8))
todo=$(seq $((NODE * 8)) $((NODE * 8 + 7)))
PIDS=""
t0=$(date +%s)
while [ -n "$todo" ]; do
  for g in 0 1 2 3 4 5 6 7; do
    [ -z "$todo" ] && break
    u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    mine=$(pgrep -fc "bench_score_preservatio[n].py.*fallback_v3.units.*CUDA_GPU=$g( |$)")
    # an idle card, or (after 30 min) a card that only holds our own fallback shard
    if [ "$u" -lt 2048 ] || { [ $(( $(date +%s) - t0 )) -gt 1800 ] && [ "$mine" = 1 ]; }; then
      s=${todo%% *}; todo=$(echo $todo | cut -s -d' ' -f2-)
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID \
        PYTHONUNBUFFERED=1 TMPDIR=$W/tmp setsid nohup python \
        scripts/bench_score_preservation.py --model $M --bench-root $W --skip-vlm --skip-dreamsim --gate-only \
        --units-file $FB --overwrite --shard $s --nshard $NSH --gpu-label CUDA_GPU=$g \
        > $L/fallback_${H}_$s.log 2>&1 < /dev/null &
      PIDS="$PIDS $!"
      log "fallback shard $s gpu$g pid $!"
      sleep 30
    fi
  done
  [ -n "$todo" ] && sleep 60
done
for p in $PIDS; do while kill -0 $p 2> /dev/null; do sleep 120; done; done
touch $O/_fb_done/$H
log "fallback shards done"
if [ "$NODE" = 0 ]; then
  while ! all_marked $O/_fb_done; do sleep 120; done
  echo 99 > $O/MAX_TIER
  log "tier 3 resumed; computing gate v8 stats"
  $PY $R/outputs/tmp/kp_redesign/v8_stats.py >> $L/v8_stats.log 2>&1
  log "v8 stats written (rc=$?)"
fi
start_fill
log "waiter exit"
