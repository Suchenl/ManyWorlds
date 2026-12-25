#!/usr/bin/env bash
# Closed-loop RoboTwin eval of one DP checkpoint in one setting (scripts/policy/mw_eval_policy.py = upstream
# script/eval_policy.py with the expert-checked seed list computed once per task x setting).
#   tgpu --ip <ip> bash -lc 'GPU=<g> nice -n 15 bash <repo>/scripts/policy/eval_dp.sh <task> <arm> <train_seed> <setting> [test_num]'
#   seed list first (once per task x setting; arm / seed ignored):
#   tgpu --ip <ip> bash -lc 'GPU=<g> BUILD_SEEDS=1 nice -n 15 bash <repo>/scripts/policy/eval_dp.sh <task> - 0 <setting> <n>'
# setting: mw_eval_clean | mw_eval_randomized | mw_eval_light | mw_eval_background | mw_eval_clutter
#          (scripts/policy/make_eval_configs.py installs them; demo_clean / demo_randomized also work).
# Every arm / training seed is evaluated on the same expert-solvable env seeds (<W_POL>/eval_seeds/<task>/<setting>.json,
# from 100000 on), so arm differences are paired. Log: <W_POL>/eval_logs/<task>/<arm>-s<seed>/<setting>.log
# (aggregate_results.py parses it); upstream main() also writes RoboTwin/eval_result/<task>/mw_dp/<setting>/<arm>-s<seed>/.
set -eu
TASK=$1 ARM=$2 SEED=$3 SETTING=$4 N=${5:-50}
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
RT=${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin
ENV=${MW_DP_ENV:-${MANYWORLDS_HOME}/miniconda3/envs/mw-robotwin-dp}
export MW_SEEDS=${MW_SEEDS:-$W/eval_seeds/$TASK/$SETTING.json}
[ -f "$RT/task_config/$SETTING.yml" ] || { echo "missing $RT/task_config/$SETTING.yml (make_eval_configs.py)"; exit 2; }
if [ -n "${BUILD_SEEDS:-}" ]; then
  export MW_SEEDS_MODE=build
  mkdir -p "$(dirname "$MW_SEEDS")"
  LOG=$W/eval_seeds/$TASK/$SETTING.build.log
  CKPT=none ARM=seeds
else
  RUN=${RUN_DIR:-$W/dp_runs/$TASK-$ARM-50-seed$SEED}
  # WAIT_INPUTS=1 (queued evals): block until training wrote the final checkpoint and the seed list exists
  if [ -n "${WAIT_INPUTS:-}" ] && [ -z "${CKPT:-}" ]; then
    until [ -f "$MW_SEEDS" ] && [ -f "$RUN/run.json" ] && \
      [ -f "$RUN/checkpoints/$TASK-$ARM-50-$SEED/$("$ENV/bin/python" -c "import json; print(json.load(open('$RUN/run.json'))['epochs'])").ckpt" ]; do
      sleep 120
    done
  fi
  if [ -z "${CKPT:-}" ]; then
    E=$("$ENV/bin/python" -c "import json; print(json.load(open('$RUN/run.json'))['epochs'])")
    CKPT=$RUN/checkpoints/$TASK-$ARM-50-$SEED/$E.ckpt
  fi
  [ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 2; }
  [ -f "$MW_SEEDS" ] || { echo "missing seed list $MW_SEEDS (BUILD_SEEDS=1)"; exit 2; }
  # CHUNK=a:b: only episodes a..b-1 of the seed list, log <setting>.c<a>-<b>.log (aggregate_results.py merges chunks)
  # MW_RETRY=n (prio_worker.sh re-run of a failed job): log suffix _r<n>, merged into the same row by aggregate_results
  LOG_SUFFIX=${LOG_SUFFIX:-}${MW_RETRY:+_r$MW_RETRY}
  if [ -n "${CHUNK:-}" ]; then export MW_EP_RANGE=$CHUNK; LOG_SUFFIX=".c${CHUNK/:/-}${LOG_SUFFIX:-}"; fi
  LOG=$W/eval_logs/$TASK/$ARM-s$SEED/$SETTING${LOG_SUFFIX:-}.log
  [ -e "$LOG" ] && { echo "$LOG exists; set LOG_SUFFIX"; exit 3; }
fi
mkdir -p "$(dirname "$LOG")"
source ${MANYWORLDS_HOME}/MODELS/Robotics/env/setup_env.sh 2>/dev/null || true
cd "$RT"
export PYTHONPATH=$R/scripts/policy/robotwin_policies:$RT/policy/DP PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU
# many evals run per node: without a cap every process starts one BLAS / OpenMP / numba thread per core
T=${EVAL_THREADS:-2}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMBA_NUM_THREADS=$T
echo "# task=$TASK arm=$ARM seed=$SEED setting=$SETTING n=$N ckpt=$CKPT seeds=$MW_SEEDS ddim=${MW_DDIM_STEPS:-0} host=$(hostname -I | awk '{print $1}') gpu=${GPU:-} $(date -Is)" >> "$LOG"
set -o pipefail
# the per-step progress bar ("step: k / 400") is dropped from the log
"$ENV/bin/python" $R/scripts/policy/mw_eval_policy.py --config $R/scripts/policy/robotwin_policies/mw_dp/deploy_policy.yml \
  --overrides --task_name $TASK --task_config $SETTING --ckpt_setting $ARM-s$SEED --expert_data_num 50 \
  --seed ${EVAL_SEED:-0} --test_num $N --ckpt_file $CKPT --policy_name mw_dp 2>&1 | sed -u 's/step: [^ ]* \/ [0-9]*//g' >> "$LOG"
