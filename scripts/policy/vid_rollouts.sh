#!/usr/bin/env bash
# Rollout videos for the ManyWorlds page: Source (src) vs Verified (mwv_v11), training seed 0, the six paper settings
# (clean, light, randomized from their own seed lists; e5bg / e5light / e5app on the Clean list + MW_E5_VARIANT),
# first N test episodes. Needs RoboTwin task_config/mw_vid_*.yml (copies of mw_eval_* with eval_video_log: true) and
# the video hook in mw_eval_policy.py. Videos land in
#   <W_POL>/eval_result/<task>/mw_dp/mw_vid_<setting>/<arm>-s0/<time>/ep<k>_seed<s>_{success,fail}.mp4
# Installed copy: ManyWorlds/scripts/policy/vid_rollouts.sh (GPU cluster). Re-running skips jobs that already have N videos.
#   nohup setsid bash vid_rollouts.sh [N=4] [jobs per GPU=2] [GPUs="0 1"] > <log> 2>&1 < /dev/null &
# Each eval peaks at ~4.5 GB of GPU memory (policy + cuRobo planner + Vulkan renderer). With ~15 GB free per A800 on
# gpu-cluster (2026-11-16), 6 per GPU failed with CUDA OOM (also surfacing as CuroboPlanner ImportError, TorchScript
# errors, segfaults) and 3 per GPU with "RuntimeError: cannot create buffer" in camera.take_picture().
# Stop: pkill -f 'vid_rollouts[.]sh'; pkill -f 'xarg[s] -P'; pkill -f 'eval_dp.sh .*mw[_]vid'; pkill -f 'mw_eval_policy.py.*mw[_]vid'
set -u
export P=$(cd "$(dirname "$0")" && pwd)
export N=${1:-4}
J=${2:-2} GPUS=${3:-"0 1"}
export W=${MANYWORLDS_OUTPUT}/policy_rt
export MW_FFMPEG=${MANYWORLDS_HOME}/tools/ffmpeg/ffmpeg-7.0.2-amd64-static/ffmpeg MW_DDIM_STEPS=10 MW_POL=$W
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RUN_TAG=_vid$(date +%H%M)

one() {
  local t=$1 a=$2 s=$3 seeds=$4 v=$5 g=$6 k=$7
  local have
  have=$(ls "$W/eval_result/$t/mw_dp/mw_vid_$s/$a-s0/"*/ep*_{success,fail}.mp4 2>/dev/null | sed 's/.*\/ep\([0-9]*\)_.*/\1/' | sort -u | wc -l)
  if [ "$have" -ge "$N" ]; then echo "skip $t $a $s ($have videos)"; return; fi
  [ "$k" -lt 6 ] && sleep $((k * 30))
  if [ "$v" = - ]; then unset MW_E5_VARIANT; else export MW_E5_VARIANT=$v; fi
  CHUNK=0:$N LOG_SUFFIX=$RUN_TAG GPU=$g MW_SEEDS=$seeds nice -n 10 bash "$P/eval_dp.sh" "$t" "$a" 0 "mw_vid_$s" "$N"
  echo "$(date +%T) done rc=$? $t $a $s gpu=$g"
}
export -f one

G=($GPUS); i=0
for t in beat_block_hammer click_bell lift_pot pick_dual_bottles; do
  for a in mwv_v11 src; do
    for s in clean light randomized; do echo "$t $a $s $W/eval_seeds/$t/mw_eval_$s.json -"; done
    for v in background:e5bg lighting:e5light appearance:e5app; do
      echo "$t $a ${v##*:} $W/eval_seeds/$t/mw_eval_clean.json ${v%%:*}"
    done
  done
done | while read -r line; do echo "$line ${G[$((i % ${#G[@]}))]} $i"; i=$((i + 1)); done |
  xargs -P $((J * ${#G[@]})) -L 1 bash -c 'one "$@"' _
echo "ALL_DONE $(date -Is)"
