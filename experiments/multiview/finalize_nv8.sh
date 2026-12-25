#!/usr/bin/env bash
# Detached finalizer for the 09-29 follow-up (runs on gpu-cluster node 8, GPUs 0-3 only):
# wait for all queued H3 cases -> STOP serve workers -> vLLM judge (GPU 0,1) + scorers (GPU 2,3) -> aggregate.
set -uo pipefail
cd ${MANYWORLDS_REPO}
MV=outputs/multiview
PY=python
LOG=$MV/logs/finalize_nv8.log
exec >> "$LOG" 2>&1
echo "start $(date) host=$(hostname) pid=$$"

expected() {
  $PY - <<'EOF'
import glob
R = "outputs/multiview/runs_turbo"
need = {"warp_fillindep_robotsrc/[rc][ct]-*seed42": 36, "warp_fillindep_geoma/*seed42": 36,
        "indep/rh-*seed42": 36, "warp_fillindep/rh-*seed42": 36}
for s in (43, 44):
    for m in ("indep", "indep_s0.9", "warp_fillindep", "jointa_baseindep_s0.9_warp1"):
        need[f"{m}/*seed{s}"] = 8
miss = {k: v - len(glob.glob(f"{R}/{k}/done.json")) for k, v in need.items()}
miss = {k: v for k, v in miss.items() if v > 0}
print("missing", miss)
raise SystemExit(0 if not miss else 1)
EOF
}

t0=$(date +%s)
until expected; do
  [ $(( $(date +%s) - t0 )) -gt 18000 ] && { echo "timeout waiting for runs"; break; }
  sleep 120
done
touch $MV/queue/turbo/STOP
echo "STOP written $(date)"
while pgrep -f "run_h3.py --turbo --cpu-offload --serve" > /dev/null; do sleep 30; done
echo "workers gone $(date)"

export PATH=${MANYWORLDS_HOME}/miniconda3/envs/vllm-marlin/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve ${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 18311 --served-model-name ubench-judge --max-model-len 32768 --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":16}' > $MV/logs/vllm_nv8.log 2>&1 < /dev/null &
VPID=$!
echo "vllm pid=$VPID"
for i in $(seq 1 90); do curl -sf -m 5 http://127.0.0.1:18311/v1/models > /dev/null && break; sleep 20; done
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SPIDS=()
for k in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((2 + k % 2)) $PY experiments/multiview/score.py --runs $MV/runs_turbo \
    --vlm-url http://127.0.0.1:18311/v1 --shard $k/6 > $MV/logs/score_nv8_$k.log 2>&1 &
  SPIDS+=($!)
done
echo "scorers ${SPIDS[*]}"
wait "${SPIDS[@]}"
echo "scoring done $(date)"
$PY experiments/multiview/aggregate.py > $MV/logs/aggregate.log 2>&1
kill -TERM $VPID; sleep 30; kill -KILL $VPID 2>/dev/null
echo "finished $(date)"
touch $MV/logs/FINALIZE_DONE
