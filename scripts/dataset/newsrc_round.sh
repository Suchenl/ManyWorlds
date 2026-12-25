#!/usr/bin/env bash
# One blocking v11 scoring round over everything generated so far in workspace $W (newsrc_pipeline.sh stages, but
# waiting for each): score.sh per run -> motion v8 + metrics v9 (GPUs $AUX_GPUS) -> ghost + leak against $JUDGE ->
# gate (first passing attempt over $RUNS) -> retry manifests. Re-runnable; LOOP=1 repeats until $W/STOP exists,
# sleeping $SLEEP s between rounds. NODE/NNODE split the W1 shards with a second node running newsrc_w1_loop.sh.
#   W=<ws> JUDGE=http://127.0.0.1:18861/v1 setsid nohup bash scripts/dataset/newsrc_round.sh > <ws>/logs/round.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
P="bash $R/scripts/dataset/newsrc_pipeline.sh"
export W RUNS=${RUNS:-h3_sv_turbo h3_sv_turbo_s1 h3_sv_turbo_s2}
AUX=${AUX_GPUS:-0 1 2 3 4 5}
while :; do
  # split the W1 shards with the second node only while its heartbeat (newsrc_w1_loop.sh) is fresh
  hb=$W/w1_node1.alive
  if [ -e $hb ] && [ $(( $(date +%s) - $(stat -c %Y $hb) )) -lt 1200 ]; then export NODE=0 NNODE=2; else export NODE=0 NNODE=1; fi
  echo "round start $(date -u +%FT%TZ) NNODE=$NNODE"
  for run in $RUNS; do
    [ -d $W/generations/$run ] && RUN=$run $P score
  done
  tag=r$(date -u +%m%d%H%M)
  echo $tag > $W/motion_tag
  GPUS="$AUX" K=1 MOTION_TAG=$tag $P motion
  GPUS="$AUX" K=2 $P v9
  while pgrep -f "motion_v8_track.py --root $W( |$)" > /dev/null || pgrep -f "metrics_v9_score.py --jobs $W/" > /dev/null; do sleep 30; done
  $P ghost
  $P leak
  $P gate
  [ "${NO_RETRY:-0}" = 1 ] || $P retry
  echo "round done $(date -u +%FT%TZ)"
  [ "${LOOP:-0}" = 1 ] && [ ! -e $W/STOP ] || break
  sleep ${SLEEP:-300}
done
