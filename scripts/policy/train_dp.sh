#!/usr/bin/env bash
# Train RoboTwin Diffusion Policy (robot_dp_14, head camera, from scratch) on one arm zarr. Remote GPU node:
#   tgpu --ip <ip> bash -lc 'GPU=<g> nice -n 15 bash <repo>/scripts/policy/train_dp.sh <task> <arm> <seed>'
# Steps are matched across arms: num_epochs = round(EPOCHS_SRC * frames(src) / frames(arm)), i.e. every arm gets the
# gradient steps of EPOCHS_SRC = 300 epochs on the 50 source demos (batch 128; docs/policy_experiment_plan.md, every
# src / aug / dr run). STEPS_MODE=epochs keeps EPOCHS_SRC epochs for every arm instead (more steps for bigger arms).
# Extra hydra overrides: DP_OVERRIDES="k=v ...".
# Output: <W_POL>/dp_runs/<task>-<arm>-50-seed<seed>/{checkpoints/<task>-<arm>-50-<seed>/<E>.ckpt, logs.json.txt,
# train.log, run.json}. Writes nothing inside the RoboTwin checkout.
set -eu
TASK=$1 ARM=$2 SEED=${3:-0}
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
DP=${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin/policy/DP
ENV=${MW_DP_ENV:-${MANYWORLDS_HOME}/miniconda3/envs/mw-robotwin-dp}
EPOCHS_SRC=${EPOCHS_SRC:-300}
DEVICE=${DEVICE:-cuda:0}
ZARR=${ZARR:-$W/dp_zarr/$TASK-$ARM-50.zarr}
RUN=${RUN_DIR:-$W/dp_runs/$TASK-$ARM-50-seed$SEED}
[ -d "$ZARR" ] || { echo "missing $ZARR (scripts/policy/to_dp_zarr.py)"; exit 2; }
if [ -z "${EPOCHS:-}" ]; then
  if [ "${STEPS_MODE:-matched}" = epochs ]; then EPOCHS=$EPOCHS_SRC; else
    EPOCHS=$("$ENV/bin/python" -c "
import json,sys; f=lambda p: json.load(open(p))['frames']
s=f('$W/dp_zarr/$TASK-src-50.info.json'); a=f('$(dirname $ZARR)/$(basename $ZARR .zarr).info.json')
print(max(1, round($EPOCHS_SRC * s / a)))")
  fi
fi
mkdir -p "$RUN"
# MW_RETRY=<i> (queue_worker.sh MAX_RETRY): a run that died before its final checkpoint starts again in the same dir;
# the failed attempt's run.json is kept as run.attempt<i-1>.json and train.log keeps its output
if [ -e "$RUN/run.json" ]; then
  E0=$("$ENV/bin/python" -c "import json; print(json.load(open('$RUN/run.json'))['epochs'])")
  CK=$RUN/checkpoints/$(basename "$ZARR" .zarr)-$SEED/$E0.ckpt
  if [ -n "${MW_RETRY:-}" ] && [ ! -e "$CK" ] && [ "$E0" = "$EPOCHS" ]; then
    cp -n "$RUN/run.json" "$RUN/run.attempt$((MW_RETRY - 1)).json"
    echo "=== retry $MW_RETRY $(date -Is)" >> "$RUN/train.log"
  else
    echo "$RUN already used (run.json); set RUN_DIR"; exit 3
  fi
fi
cat > "$RUN/run.json" <<EOF
{"task": "$TASK", "arm": "$ARM", "seed": $SEED, "zarr": "$ZARR", "epochs": $EPOCHS, "device": "$DEVICE",
 "host": "$(hostname -I | awk '{print $1}')", "gpu": "${GPU:-}", "amp": "${AMP:-1}", "started": "$(date -Is)", "overrides": "${DP_OVERRIDES:-}",
 "epochs_src": $EPOCHS_SRC, "attempt": ${MW_RETRY:-0}}
EOF
cd "$RUN"
export PYTHONPATH=$DP HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# batch gathering is a numba prange: without a cap every run spawns one thread per core
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8}
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU
SHIM=""
[ "${AMP:-1}" = 1 ] && SHIM=$R/scripts/policy/amp_train_shim.py   # bf16 autocast loss (amp_train_shim.py)
if [ "$DEVICE" = cpu ]; then   # smoke tests without a GPU: hide every card
  SHIM=$R/scripts/policy/cpu_train_shim.py
  export CUDA_VISIBLE_DEVICES=""
fi
set -o pipefail
"$ENV/bin/python" $SHIM $DP/train.py --config-name=robot_dp_14.yaml \
  task.name=$TASK task.dataset.zarr_path=$ZARR training.debug=False training.seed=$SEED training.device=$DEVICE \
  exp_name=$TASK-$ARM-dp logging.mode=disabled setting=$ARM expert_data_num=50 head_camera_type=D435 \
  training.num_epochs=$EPOCHS training.checkpoint_every=${CKPT_EVERY:-$EPOCHS} \
  hydra.run.dir=$RUN/hydra ${DP_OVERRIDES:-} 2>&1 | tee -a "$RUN/train.log"
