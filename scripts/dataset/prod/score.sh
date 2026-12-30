#!/usr/bin/env bash
# Production gate scoring of run $M on one 8-GPU node: GPU7 Qwen3-VL-32B (edit check, all families, :18751), W1 tracker-only
# (gate keys, plus the source-video pck ceiling) 12 shards on GPU0-5, view check on CPU. Re-runnable: scored units
# are skipped, so it can follow generation in rounds.
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
T=${MANYWORLDS_HOME}/ubench_thirdparty
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
QW=${MANYWORLDS_MODELS}/Qwen
M=${M:-h3_sv_turbo}
L=$W/logs
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
VL=http://127.0.0.1:18751/v1
H=$(hostname -I | awk '{print $1}')
up() { curl -s --noproxy '*' -m 5 $1/models | grep -q ubench-judge; }
# NODE/NNODE split the W1 shards across nodes running this script concurrently; only NODE 0 runs view + object_edit
NODE=${NODE:-0}
# --gate-only skips the report-only SAM 3.1 robot masks: same gate keys, ~1.7x faster (vbench 10-08); W1_FLAGS="" for all keys
W1_FLAGS=${W1_FLAGS---gate-only}
NNODE=${NNODE:-1}
# 6 W1 GPUs (2 shards each) + 1 judge GPU; override when other tenants hold some cards
read -ra W1G <<< "${W1_GPUS:-0 1 2 3 4 5}"
VL_GPU=${VL_GPU:-7}
JOBS=""

if [ "$NODE" = 0 ]; then
CUDA_VISIBLE_DEVICES=$VL_GPU PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup $ENVS/vllm-marlin/bin/vllm serve $QW/Qwen3-VL-32B-Instruct \
  --served-model-name ubench-judge --host 0.0.0.0 --port 18751 --max-model-len 32768 \
  --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 --enforce-eager \
  > $L/score_${M}_vl32_$H.log 2>&1 < /dev/null &
VLPID=$!
echo "$H $M vl32 pid $VLPID" >> $L/pids.txt

PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset_verify.py view --root $W --model $M --workers 16 \
  > $L/score_${M}_view_$H.log 2>&1 &
JOBS="$!"
PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset_verify.py exposure --root $W --model $M --workers 16 \
  > $L/score_${M}_exposure_$H.log 2>&1 &
JOBS="$JOBS $!"
fi
for s in $(seq 0 11); do
  CUDA_VISIBLE_DEVICES=${W1G[$((s / 2))]} PYTHONPATH=$PP $ENVS/F3GS/bin/python scripts/bench_score_preservation.py \
    --model $M --bench-root $W --skip-vlm --skip-dreamsim $W1_FLAGS --shard $((NODE * 12 + s)) --nshard $((NNODE * 12)) \
    > $L/score_${M}_pres_${H}_$s.log 2>&1 &
  JOBS="$JOBS $!"
done
echo "$H $M score pids $JOBS" >> $L/pids.txt

if [ "$NODE" = 0 ]; then
  for i in $(seq 1 120); do up $VL && break; sleep 15; done
  if up $VL; then
    PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset_verify.py object_edit --families all --root $W --model $M \
      --urls ${VL_URLS:-$VL} --workers ${VL_WORKERS:-16} > $L/score_${M}_object_$H.log 2>&1
  else
    echo "$H $M vl32 not ready" >> $L/pids.txt
  fi
fi
wait $JOBS
[ "$NODE" = 0 ] && kill $VLPID
echo "$H $M SCORE_DONE $(date +%F_%T)" >> $L/pids.txt
