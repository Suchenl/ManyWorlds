#!/usr/bin/env bash
# Gate v7 inputs for run $M: exposure (CPU) and the VLM edit check for all families against one Qwen3-VL-32B
# server per GPU in $GPUS (ports 18761+gpu). Scored units are skipped, so it is re-runnable.
# SERVE_ONLY=1 only starts the servers (helper nodes); EXTRA_URLS (comma-separated) adds servers on other nodes
# to the single judge client.
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
QW=${MANYWORLDS_MODELS}/Qwen
M=${M:-h3_sv_turbo}
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
EXTRA_URLS=${EXTRA_URLS:-}
L=$W/logs
H=$(hostname -I | awk '{print $1}')
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$W/tmp no_proxy=127.0.0.1,localhost,127.0.0.1/16 NO_PROXY=127.0.0.1,localhost,127.0.0.1/16
up() { curl -s --noproxy '*' -m 5 $1/models | grep -q ubench-judge; }

PIDS="" URLS=""
for g in $GPUS; do
  p=$((18761 + g))
  CUDA_VISIBLE_DEVICES=$g PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup $ENVS/vllm-marlin/bin/vllm serve \
    $QW/Qwen3-VL-32B-Instruct --served-model-name ubench-judge --host 0.0.0.0 --port $p --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 --enforce-eager \
    > $L/edit_${M}_vl32_${H}_$g.log 2>&1 < /dev/null &
  PIDS="$PIDS $!" URLS="$URLS,http://$H:$p/v1"
done
echo "$H $M edit_check vl32 pids$PIDS" >> $L/pids.txt
[ "${SERVE_ONLY:-0}" = 1 ] && exit 0

PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset_verify.py exposure --root $W --model $M --workers 32 \
  > $L/edit_${M}_exposure_$H.log 2>&1 &
EX=$!
URLS=${URLS#,}${EXTRA_URLS:+,$EXTRA_URLS}
URLS=${URLS#,}
READY=""
for u in ${URLS//,/ }; do
  for i in $(seq 1 80); do up $u && break; sleep 15; done
  up $u && READY="$READY,$u"
done
READY=${READY#,}
echo "$H $M edit_check judge urls $READY" >> $L/pids.txt
PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset_verify.py object_edit --families all --root $W --model $M \
  --urls $READY --workers $((16 * $(echo ${READY//,/ } | wc -w))) > $L/edit_${M}_judge_$H.log 2>&1
wait $EX
[ -n "$PIDS" ] && kill $PIDS
echo "$H $M EDIT_DONE $(date +%F_%T)" >> $L/pids.txt
