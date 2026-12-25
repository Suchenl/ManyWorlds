#!/usr/bin/env bash
# Second scoring node for newsrc_round.sh (NODE 0): W1 shards of NODE=$NODE / NNODE=$NNODE for every run, plus
# motion v8 track workers on $MOTION_GPUS (shared claim queue), until $W/STOP exists.
#   W=<ws> NODE=1 NNODE=2 setsid nohup bash scripts/dataset/newsrc_w1_loop.sh > <ws>/logs/w1_loop_<ip>.out 2>&1 &
set -u
T=${MANYWORLDS_HOME}/ubench_thirdparty
R=${MANYWORLDS_REPO}
export W NODE=${NODE:-1} NNODE=${NNODE:-2} RUNS=${RUNS:-h3_sv_turbo h3_sv_turbo_s1 h3_sv_turbo_s2}
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
( while [ ! -e $W/STOP ]; do touch $W/w1_node1.alive; sleep 300; done ) &
while [ ! -e $W/STOP ]; do
  echo "w1 round start $(date -u +%FT%TZ)"
  for run in $RUNS; do
    [ -d $W/generations/$run ] && W=$W M=$run bash $R/scripts/dataset/prod/score.sh
  done
  # join the current NODE-0 round's motion queue (same claims tag), queue build included
  if [ -n "${MOTION_GPUS:-}" ] && [ -s $W/motion_tag ] && ! pgrep -f "motion_v8_track.py --root $W( |$)" > /dev/null; then
    for g in $MOTION_GPUS; do
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP \
        setsid nohup nice -n 10 python $R/scripts/dataset/motion_v8_track.py \
        --root $W --claims-tag $(cat $W/motion_tag) > $W/logs/motion_$(hostname -I | awk '{print $1}')_g$g.out 2>&1 < /dev/null &
    done
  fi
  sleep ${SLEEP:-300}
done
