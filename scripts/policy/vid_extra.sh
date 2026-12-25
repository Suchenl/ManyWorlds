#!/usr/bin/env bash
# Extra RoboTwin rollout videos (episodes A..B-1 of the paper seed lists) for chosen task/setting pairs, Source and
# Verified, training seed 0. Companion of vid_rollouts.sh (same output tree, same env); used to find more
# Verified-success / Source-fail episodes whose outcome is visible from the head camera.
# Installed copy: ManyWorlds/scripts/policy/vid_extra.sh (GPU cluster).
# ARMS (default "mwv_v11 src"; mwu_e4 = the paper's Unverified arm) picks the data arms.
#   [ARMS=...] nohup setsid bash vid_extra.sh <A:B> <jobs> <gpu> "<task>:<setting> ..." > <log> 2>&1 < /dev/null &
# Stop: pkill -f 'vid_extr[a].sh'; then pkill -f 'eval_dp.sh .*mw[_]vid' and pkill -f 'mw_eval_policy.py.*mw[_]vid'
# (the last two also stop vid_rollouts.sh jobs).
set -u
export P=$(cd "$(dirname "$0")" && pwd)
export RANGE=$1
J=$2
export GPU_X=$3
PAIRS=$4
export W=${MANYWORLDS_OUTPUT}/policy_rt
export MW_FFMPEG=${MANYWORLDS_HOME}/tools/ffmpeg/ffmpeg-7.0.2-amd64-static/ffmpeg MW_DDIM_STEPS=10 MW_POL=$W
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RUN_TAG=_x$(date +%H%M)

one() {
  local t=$1 a=$2 s=$3 k=$4 seeds v
  case $s in
    e5bg) seeds=clean v=background ;; e5light) seeds=clean v=lighting ;; e5app) seeds=clean v=appearance ;;
    *) seeds=$s v=- ;;
  esac
  [ "$k" -lt 8 ] && sleep $((k * 20))
  if [ "$v" = - ]; then unset MW_E5_VARIANT; else export MW_E5_VARIANT=$v; fi
  CHUNK=$RANGE LOG_SUFFIX=$RUN_TAG GPU=$GPU_X MW_SEEDS=$W/eval_seeds/$t/mw_eval_$seeds.json \
    nice -n 10 bash "$P/eval_dp.sh" "$t" "$a" 0 "mw_vid_$s" "${RANGE#*:}"
  echo "$(date +%T) done rc=$? $t $a $s $RANGE gpu=$GPU_X"
}
export -f one

i=0
for p in $PAIRS; do
  for a in ${ARMS:-mwv_v11 src}; do echo "${p%%:*} $a ${p##*:} $i"; i=$((i + 1)); done
done | xargs -P "$J" -L 1 bash -c 'one "$@"' _
echo "$(date +%T) all done"
