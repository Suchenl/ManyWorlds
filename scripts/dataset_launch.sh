#!/usr/bin/env bash
# Dataset source pool launcher (run ON a remote node via tgpu; detaches with nohup).
#   export  <num_shards> <tag> <group...>                      CPU, robocasa env (+ software EGL for RoboCasa); EXPORT_ARGS=--retry-errors
#   collect <gpu_list> <workers_per_gpu> <shard_offset> <num_shards> <tag> <group...>   RoboTwin env, GPU
#           (DATASET_CLAIM_DIR=<dir>: workers share one queue via mkdir claims; LIMIT=<n>: first n rows per group)
#   pseudo  <locate|build> <gpu_list> <workers_per_gpu> <shard_offset> <num_shards> <tag>   pseudo-GT on dataset ids
#           (IDS_FILE=<file>: build only ids whose locate.json exists, a missing one is a permanent claim failure;
#            SHARDLESS=1: every worker scans all ids and relies on the claim dir, else a worker exits once its shard is claimed)
# Logs: outputs/dataset/logs/<tag>_<shard>.out; pids appended to outputs/dataset/logs/pids.txt
set -u
R=${MANYWORLDS_REPO}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
T=${MANYWORLDS_HOME}/ubench_thirdparty
DS=${UNIROBO_DATASET_OUT:-$R/outputs/dataset}   # pool root (new collections: <W>/newsrc/dataset)
export UNIROBO_DATASET_OUT=$DS
L=$DS/logs
mkdir -p $L
cd $R
export PYTHONUNBUFFERED=1
cmd=$1; shift
case $cmd in
export)
  N=$1; TAG=$2; shift 2
  MESA=${MANYWORLDS_TOOLS}/osmesa
  export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LD_LIBRARY_PATH=$MESA/lib __EGL_VENDOR_LIBRARY_DIRS=$MESA/share/glvnd/egl_vendor.d \
         EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=2 OMP_NUM_THREADS=2
  unset CUDA_VISIBLE_DEVICES   # robosuite parses it as an int EGL device id
  for ((k = 0; k < N; k++)); do
    nohup $ENVS/robocasa/bin/python scripts/dataset_sources.py export --group "$@" --shard $k --num-shards $N ${EXPORT_ARGS:-} \
      > $L/${TAG}_$k.out 2>&1 < /dev/null &
    echo "$(hostname) $TAG shard=$k pid=$!" >> $L/pids.txt
  done ;;
collect)
  GPUS=$1; K=$2; OFF=$3; N=$4; TAG=$5; shift 5
  source ${MANYWORLDS_HOME}/MODELS/Robotics/env/setup_env.sh
  cd $R
  s=$OFF
  for g in ${GPUS//,/ }; do
    for ((j = 0; j < K; j++)); do
      [ $s -ge $N ] && break
      # the RoboTwin hang watchdog (faulthandler exit) kills the worker: respawn until a clean exit.
      # setsid: the logged pid is the process-group id, stop a worker with `kill -- -<pid>`
      CUDA_VISIBLE_DEVICES=$g setsid nohup bash -c "until $ENVS/robotwin-collection-rt13c3c47/bin/python scripts/dataset_sources.py collect \
        --group $* --shard $s --num-shards $N ${LIMIT:+--limit $LIMIT}; do sleep 5; done" > $L/${TAG}_$s.out 2>&1 < /dev/null &
      echo "$(hostname) $TAG shard=$s gpu=$g pid=$!" >> $L/pids.txt
      s=$((s + 1))
    done
  done ;;
pseudo)
  STAGE=$1; GPUS=$2; K=$3; OFF=$4; N=$5; TAG=$6
  export HF_HUB_OFFLINE=1 PSEUDO_GT_OUT=$DS/pseudo_gt PSEUDO_GT_SOURCES=$DS/sources \
         PSEUDO_GT_PHRASES=$DS/pseudo_gt_phrases.json PSEUDO_GT_CLAIM_DIR=$DS/pseudo_gt/_claims_$STAGE${CLAIM_SUFFIX:-}
  if [ "$STAGE" = locate ]; then
    export PYTHONPATH=$R/src:$T/pylib_la; PY=$ENVS/qwen/bin/python
  else
    export PYTHONPATH=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
    PY=$ENVS/F3GS/bin/python
  fi
  s=$OFF
  for g in ${GPUS//,/ }; do
    for ((j = 0; j < K; j++)); do
      [ $s -ge $N ] && break
      CUDA_VISIBLE_DEVICES=$g nohup $PY scripts/bench_pseudo_gt.py $STAGE --ids-file ${IDS_FILE:-$DS/pseudo_gt_ids.txt} \
        --shard $s --num-shards $N ${SHARDLESS:+--shard 0 --num-shards 1} > $L/${TAG}_$s.out 2>&1 < /dev/null &
      echo "$(hostname) $TAG shard=$s gpu=$g pid=$!" >> $L/pids.txt
      s=$((s + 1))
      sleep 20   # concurrent trust_remote_code loads race on the HF dynamic-module cache
    done
  done ;;
esac
echo "launched $cmd $TAG on $(hostname)"
