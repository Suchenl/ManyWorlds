#!/usr/bin/env bash
# Qwen3.8-27B (vLLM, :${VPORT}) on one GPU + the semantic planner server (:${PPORT}, modes scene_adapt / object_swap)
# on the node CPU. Remote GPU only (gpu-cluster): tgpu --ip <ip> bash scripts/dataset/serve_request_planner.sh
# ONLY=planner restarts just the planner server. PIDs are appended to $LOG/pids.txt; stop them by pid.
set -u
R=${MANYWORLDS_REPO}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
GPU=${GPU:-0}
VPORT=${VPORT:-18731}
PPORT=${PPORT:-18732}
LOG=${LOG:-$R/outputs/dataset/_request_test/logs}
mkdir -p $LOG
cd $R
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
if [ "${ONLY:-}" != "planner" ]; then
  u=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -gt 1024 ] && { echo "GPU$GPU busy ($u MiB), abort" | tee -a $LOG/pids.txt; exit 1; }
  CUDA_VISIBLE_DEVICES=$GPU PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup $ENVS/vllm-marlin/bin/vllm serve \
    ${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B \
    --served-model-name request-planner --host 0.0.0.0 --port $VPORT --max-model-len 16384 \
    --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 4}' \
    > $LOG/vllm.log 2>&1 < /dev/null &
  echo "$(hostname -I | awk '{print $1}') vllm gpu$GPU pid $!" | tee -a $LOG/pids.txt
fi
sed "s#:18731#:$VPORT#" configs/dataset/request_planner_provider.json > $LOG/provider.json
no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost PYTHONPATH=$R/src setsid nohup $ENVS/F3GS/bin/python \
  scripts/vlm_semantic_planner_server.py --host 0.0.0.0 --port $PPORT --provider-config $LOG/provider.json \
  --audit-dir $R/outputs/dataset/cache/request_planner/semantic_planner > $LOG/planner_server.log 2>&1 < /dev/null &
echo "$(hostname -I | awk '{print $1}') planner server pid $!" | tee -a $LOG/pids.txt
