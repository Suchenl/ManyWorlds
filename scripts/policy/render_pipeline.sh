#!/usr/bin/env bash
# ManyWorlds renders for the policy demos, in a SEPARATE workspace W=<W_POL> laid out like prod
# (sources/ manifest.jsonl generations/ scores/ motion_v8/ logs/), so the production scripts run unchanged with W=$W.
# Run each stage ON a remote node (tgpu --ip <ip> bash -lc 'nice -n 15 bash <repo>/scripts/policy/render_pipeline.sh <stage> ...').
# Only idle cards (< 2 GB used) are taken.
#
#   plan                      build_render_plan.py -> $W/plan_v2.json (CPU, light; can run on the dev host)
#   collect [K]               RoboTwin re-sim + export of the new demos, K workers per idle GPU (robotwin env)
#   requests                  sources_manifest.jsonl + make_requests.py -> $W/manifest.jsonl (6 library requests per
#                             demo over lighting / scene / material / clutter; no request planner needed)
#   gen                       H3-turbo generation, one worker per idle GPU (same command line as prod run_gen.sh)
#   score                     prod score.sh with W=$W (W1 tracker keys, view, exposure, VLM edit check on one 8-GPU node)
#   motion                    gate v8 motion keys: motion_v8_queue.py build + motion_v8_track.py per idle GPU
#   gate                      pick_attempts.py (gate v8) -> $W/gate_v8.jsonl (+ .units)
#   retry                     retry_manifest.py -> $W/retry_s1.jsonl, then `RUN=h3_sv_turbo_s1 SEED=43 MANIFEST=... gen`
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
L=$W/logs
mkdir -p $L
cd $R
H=$(hostname -I | awk '{print $1}')
idle_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}'; }
stage=$1; shift
case $stage in
plan)
  python3 scripts/policy/build_render_plan.py "$@" ;;
collect)
  K=${1:-2}
  source ${MANYWORLDS_HOME}/MODELS/Robotics/env/setup_env.sh
  cd $R
  for g in ${GPUS:-$(idle_gpus)}; do
    for ((j = 0; j < K; j++)); do
      # RoboTwin's hang watchdog exits the worker: respawn until a clean exit (claims make it resumable)
      # $W/pylib_collect: imageio_ffmpeg (copied from F3GS), missing in the collection env (source.mp4 export)
      CUDA_VISIBLE_DEVICES=$g setsid nohup nice -n 15 bash -c "until PYTHONPATH=$R/src:$W/pylib_collect $ENVS/robotwin-collection-rt13c3c47/bin/python \
        scripts/policy/collect_sources.py ${LIMIT:+--limit $LIMIT}; do sleep 5; done" > $L/collect_${H}_g${g}_$j.out 2>&1 < /dev/null &
      echo "$H collect gpu$g worker$j pgid $!" | tee -a $L/pids.txt
    done
  done ;;
requests)
  # 6 library requests per demo: lighting x2, scene x2, material x1, clutter x1 (scripts/policy/make_requests.py)
  [ -e $W/manifest.jsonl ] && { echo "$W/manifest.jsonl exists"; exit 3; }
  python3 scripts/policy/collect_sources.py --manifest
  PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/policy/make_requests.py --sources $W/sources_manifest.jsonl \
    --out $W/manifest.jsonl ;;
gen)
  DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
  FA4=${MANYWORLDS_OUTPUT}/user/envs/fa4_py311
  RUN=${RUN:-h3_sv_turbo}
  export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
  export PYTHONPATH="$DSS:$R/src:$FA4:$FA4/nvidia_cutlass_dsl/dsl_packages" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp
  [ -n "${NO_FA4:-}" ] && export PYTHONPATH="$DSS:$R/src"   # FA4 kernels are sm100-only (B200 / RTX PRO 5000 ok)
  mkdir -p $W/tmp
  for g in ${GPUS:-$(idle_gpus)}; do
    CUDA_VISIBLE_DEVICES=$g setsid nohup nice -n 15 $ENVS/helios/bin/python scripts/dataset_generate_turbo.py \
      --manifest ${MANIFEST:-$W/manifest.jsonl} --run $RUN ${SEED:+--seed $SEED} --sources-root $W/sources \
      --out-root $W/generations > $L/gen_${RUN}_${H}_gpu$g.out 2>&1 < /dev/null &
    echo "$H gen $RUN gpu$g pid $!" | tee -a $L/pids.txt
  done ;;
score)
  W=$W M=${RUN:-h3_sv_turbo} bash scripts/dataset/prod/score.sh ;;
motion)
  PY=$ENVS/F3GS/bin/python
  T=${MANYWORLDS_HOME}/ubench_thirdparty
  PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
  # rebuilt every call: units are added as generation / the retry round proceeds (finished units are skipped)
  PYTHONPATH=$R/src $PY scripts/policy/policy_motion.py queue build --root $W
  for g in ${GPUS:-$(idle_gpus)}; do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup nice -n 15 $PY scripts/dataset/motion_v8_track.py --root $W \
      > $L/motion_${H}_g$g.out 2>&1 < /dev/null &
    echo "$H motion gpu$g pid $!" | tee -a $L/pids.txt
  done ;;
rescue)
  # gate v8 VLM rescue: attempts rejected by the motion check alone get a side-by-side Qwen3.8-27B p_same_motion
  # (prod/motion_vlm.sh logic); one server on card $VLM_GPU (default: first idle), stopped at the end
  PY=$ENVS/F3GS/bin/python
  export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost PYTHONPATH=$R/src
  job() { $PY scripts/policy/policy_motion.py vlm "$@" --root $W; }
  job list
  g=${VLM_GPU:-$(idle_gpus | head -1)}; port=$((18761 + g))
  URL=${VLM_URL:-}
  if [ -z "$URL" ]; then
    CUDA_VISIBLE_DEVICES=$g PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup $ENVS/vllm-marlin/bin/vllm serve \
      ${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B --served-model-name ubench-judge \
      --host 0.0.0.0 --port $port --max-model-len 32768 --gpu-memory-utilization 0.5 \
      --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 > $L/rescue_vllm_${H}_g$g.log 2>&1 < /dev/null &
    VP=$!
    echo "$H rescue vllm gpu$g port $port pgid $VP" | tee -a $L/pids.txt
    URL=http://127.0.0.1:$port/v1
    for i in $(seq 1 80); do curl -s --noproxy '*' -m 5 $URL/models | grep -q ubench-judge && break; sleep 15; done
  fi
  for k in 1 2; do job run --urls $URL --workers ${VLM_WORKERS:-12} && break; done
  job status
  [ -n "${VP:-}" ] && kill -- -$VP ;;
gate)
  OUT=${OUT:-$W/gate_v8.jsonl}
  [ -e $OUT ] && { echo "$OUT exists; set OUT"; exit 3; }
  PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset/pick_attempts.py --root $W --manifest $W/manifest.jsonl \
    --runs ${RUNS:-h3_sv_turbo} --out $OUT ;;
retry)
  PYTHONPATH=$R/src $ENVS/F3GS/bin/python scripts/dataset/retry_manifest.py --gate $W/gate_v8.jsonl \
    --manifest $W/manifest.jsonl --out ${OUT:-$W/retry_s1.jsonl} ;;
*)
  echo "unknown stage $stage"; exit 2 ;;
esac
