#!/usr/bin/env bash
# Extra W1 workers for a run already being scored by score.sh: shard k of $NSHARD walked in reverse, one per GPU.
# Usage: M=<run> SHARDS="0 1 2" GPUS="0 1 2" [NSHARD=12] bash w1_helper.sh
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
T=${MANYWORLDS_HOME}/ubench_thirdparty
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
NSHARD=${NSHARD:-12}
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
H=$(hostname -I | awk '{print $1}')
read -ra S <<< "$SHARDS"
read -ra G <<< "$GPUS"
for i in "${!S[@]}"; do
  g=${G[$i]}
  u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -gt "${MAXMEM:-2048}" ] && { echo "$H gpu$g busy (${u} MiB), skip shard ${S[$i]}"; continue; }
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup $ENVS/F3GS/bin/python scripts/bench_score_preservation.py \
    --model $M --bench-root $W --skip-vlm --skip-dreamsim --gate-only --shard ${S[$i]} --nshard $NSHARD --reverse \
    > $W/logs/score_${M}_rev_${H}_${S[$i]}.log 2>&1 < /dev/null &
  echo "$H $M rev shard ${S[$i]} gpu$g pid $!" | tee -a $W/logs/pids.txt
done
