#!/usr/bin/env bash
# Production H3-turbo generation: one worker per idle GPU of this node (shared claim queue, exits when empty).
# RUN/SEED/MANIFEST select a retry round (h3_sv_turbo_s1 --seed 43 --manifest retry_s1.jsonl, ...).
# THEN_RUN/THEN_SEED/THEN_MANIFEST: a second queue the same worker drains after the first one is empty.
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
PY=python
RUN=${RUN:-h3_sv_turbo}
MANIFEST=${MANIFEST:-$W/manifest.jsonl}
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
# FlashAttention-4 (Blackwell) overlay for helios py3.11: ~2x end-to-end vs torch SDPA, same samples
FA4=${MANYWORLDS_OUTPUT}/user/envs/fa4_py311
export PYTHONPATH="$DSS:$R/src:$FA4:$FA4/nvidia_cutlass_dsl/dsl_packages" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
[ -n "${NO_FA4:-}" ] && export PYTHONPATH="$DSS:$R/src"   # FA4 kernels are sm100-only
export TMPDIR=$W/tmp
mkdir -p $W/logs $W/tmp
cd $R
H=$(hostname -I | awk '{print $1}')
gen() { echo "$PY scripts/dataset_generate_turbo.py --manifest $1 --run $2 ${3:+--seed $3} --sources-root $R/outputs/dataset/sources --out-root $W/generations"; }
CMD=$(gen "$MANIFEST" "$RUN" "${SEED:-}")
[ -n "${THEN_MANIFEST:-}" ] && CMD="$CMD; $(gen "$THEN_MANIFEST" "$THEN_RUN" "${THEN_SEED:-}")"
for g in ${GPUS:-0 1 2 3 4 5 6 7}; do
  # idle = memory only: placeholder processes keep utilization high on otherwise free cards
  u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -gt 2048 ] && { echo "$H gpu$g busy (${u} MiB), skip"; continue; }
  CUDA_VISIBLE_DEVICES=$g setsid nohup bash -c "$CMD" > $W/logs/gen_${RUN}_${H}_gpu$g.out 2>&1 < /dev/null &
  echo "$H $RUN${THEN_RUN:+ then $THEN_RUN} gen gpu$g pid $!" | tee -a $W/logs/pids.txt
done
