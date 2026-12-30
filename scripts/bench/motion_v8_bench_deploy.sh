#!/usr/bin/env bash
# Start scripts/bench/motion_v8_bench_fill.sh (bench gate v8 motion tracking, low priority) on each node (dev machine;
# a second launcher on a node exits at once via its flock). Extra env (GPUS, IDLE_MIN, TAG) is passed through.
#   bash scripts/bench/motion_v8_bench_deploy.sh [ip ...]     default: the production v8 / bench W1 nodes
# Stop: touch outputs/bench/cache/w1/pilot/full/motion_v8/STOP (or STOP_<ip>); workers finish their current group.
R=${MANYWORLDS_REPO}
TGPU=${MANYWORLDS_CLUSTER_TOOLS}/tgpu
NODES=${*:-"127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1"}
L=$R/outputs/bench/cache/w1/pilot/full/motion_v8/logs
mkdir -p $L
for ip in $NODES; do
  timeout 60 $TGPU --ip $ip bash -lc "cd $R && GPUS='${GPUS:-}' IDLE_MIN=${IDLE_MIN:-7} TAG=${TAG:-a} \
    setsid nohup bash scripts/bench/motion_v8_bench_fill.sh >> $L/launcher_$ip.out 2>&1 < /dev/null & sleep 2; \
    echo $ip launchers: \$(pgrep -fc motion_v8_bench_fil[l].sh)" &
done
wait
