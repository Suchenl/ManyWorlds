#!/usr/bin/env bash
# Re-run the W1 gate scorer (prod score.sh flags: --skip-vlm --skip-dreamsim --gate-only) on the units whose score
# file records a gate-component error (sam3 / sam2 / cowtracker / tapnextpp, e.g. CUDA OOM on a crowded card): the
# gate leaves such units unscored. Without --overwrite the scorer redoes exactly the errored units and merge_score
# keeps the view / p_edit / luma keys. Only idle cards (< 2 GB used) are taken, PER_GPU shards each.
#   tgpu --ip <ip> bash -lc 'UNITS=<file> TAG=<t> setsid nohup bash <repo>/scripts/policy/rescore_w1.sh > /dev/null 2>&1 &'
# UNITS: one <source>__<request> per line; TAG names logs and the done marker <W>/logs/rescore_w1_<TAG>.done.
# The scorer writes cache/w1/coverage/<run>.shard<s>of<N>.json: N = 12 would overwrite score.sh's files, so it is refused.
# PER_GPU=1 on 80 GB cards (cowtracker peaks near 50 GB per process, 140-260 s per unit on an A800). W1_EXTRA=
# --skip-tracker (sam2 only, ~15 s per unit): the tracker feeds only pck_0.05, which gate v8+ replaces by the motion
# check wherever the motion keys apply; units that fall back to pck are then unscored (pending_v7_tracker) and need a
# tracker pass (--overwrite). Helper node: same N with REVERSE=1 walks every shard back to front and meets the forward
# workers midway.
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
T=${MANYWORLDS_HOME}/ubench_thirdparty
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
M=${RUN:-h3_sv_turbo}
UNITS=${UNITS:?units file}
TAG=${TAG:?coverage tag}
PER_GPU=${PER_GPU:-1}
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
H=$(hostname -I | awk '{print $1}')
read -ra G <<< "${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}')}"
[ ${#G[@]} -gt 0 ] || { echo "$H rescore_w1 $TAG: no idle card" >> $W/logs/pids.txt; exit 2; }
N=$((${#G[@]} * PER_GPU)) JOBS=""
[ $N = 12 ] && { echo "$H rescore_w1 $TAG: 12 shards would overwrite score.sh coverage files; change GPUS / PER_GPU" >> $W/logs/pids.txt; exit 2; }
for ((s = 0; s < N; s++)); do
  CUDA_VISIBLE_DEVICES=${G[$((s / PER_GPU))]} PYTHONPATH=$PP nice -n 15 $ENVS/F3GS/bin/python scripts/bench_score_preservation.py \
    --model $M --bench-root $W --skip-vlm --skip-dreamsim --gate-only --units-file $UNITS --shard $s --nshard $N \
    --gpu-label $TAG ${REVERSE:+--reverse} ${W1_EXTRA:-} > $W/logs/rescore_w1_${TAG}_${H}_$s.log 2>&1 &
  JOBS="$JOBS $!"
done
echo "$H rescore_w1 $TAG gpus ${G[*]} x$PER_GPU pids$JOBS $(date -u +%FT%TZ)" >> $W/logs/pids.txt
wait $JOBS
date -Is > $W/logs/rescore_w1_$TAG.done
