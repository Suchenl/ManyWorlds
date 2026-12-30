#!/usr/bin/env bash
# End-to-end smoke test on ONE task with tiny arms (remote node; never the dev host):
#   1. assemble all 5 arms (4 source demos + <= 2 extra episodes; mwv / mwu from existing production renders)
#   2. DP zarr per arm
#   3. tiny DP training (src and mwv): EPOCHS x STEPS steps, batch 16; on GPU $GPU if given (idle card only), else CPU
#   4. checkpoint reload + one predict_action on a real observation (CPU)
#   5. if GPU is set: 2 closed-loop eval episodes in mw_eval_clean (RoboTwin eval_policy.py)
#   tgpu --ip <ip> bash -lc '[GPU=<g>] nice -n 15 bash <repo>/scripts/policy/smoke_test.sh [task] [render_tag]'
set -eu
TASK=${1:-beat_block_hammer} TAG=${2:-v7smoke2}
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
ENV=${MW_DP_ENV:-python
S=$W/smoke/$(date +%Y%m%d-%H%M%S)
EPOCHS=${EPOCHS:-2} STEPS=${STEPS:-150}
mkdir -p $S
cd $R
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} PYTHONUNBUFFERED=1
echo "== smoke $TASK tag=$TAG -> $S (host $(hostname -I | awk '{print $1}') gpu=${GPU:-cpu})"
for arm in src mwv mwu aug dr; do
  PYTHONPATH=$R/src $PY scripts/policy/assemble_arm.py --task $TASK --arm $arm --tag $TAG --limit-src 4 --limit-extra 2 \
    --out $S/arms/$TASK/$arm
  $PY scripts/policy/to_dp_zarr.py --task $TASK --arm $arm --arm-dir $S/arms/$TASK/$arm --out $S/dp_zarr/$TASK-$arm-50.zarr
done
DEV=cpu; [ -n "${GPU:-}" ] && DEV=cuda:0
for arm in src mwv; do
  t0=$(date +%s)
  MW_POL=$W ZARR=$S/dp_zarr/$TASK-$arm-50.zarr RUN_DIR=$S/dp_runs/$TASK-$arm-50-seed0 EPOCHS=$EPOCHS DEVICE=$DEV \
    DP_OVERRIDES="training.max_train_steps=$STEPS training.max_val_steps=2 dataloader.batch_size=16 val_dataloader.batch_size=16 training.lr_warmup_steps=10" \
    bash scripts/policy/train_dp.sh $TASK $arm 0 > $S/train_$arm.log 2>&1
  echo "train $arm ok in $(( $(date +%s) - t0 )) s: $(ls $S/dp_runs/$TASK-$arm-50-seed0/checkpoints/*/)"
  grep -o '"train_loss": [0-9.e-]*' $S/dp_runs/$TASK-$arm-50-seed0/logs.json.txt | sed -n '1p;$p' | tr '\n' ' '; echo
done
CK=$S/dp_runs/$TASK-mwv-50-seed0/checkpoints/$TASK-mwv-50-0/$EPOCHS.ckpt
PYTHONPATH=${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin/policy/DP CUDA_VISIBLE_DEVICES="" $PY - <<EOF
import dill, hydra, torch, numpy as np, zarr
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
payload = torch.load(open("$CK", "rb"), pickle_module=dill, map_location="cpu")
cfg = payload["cfg"]
ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=None)
ws.load_payload(payload, exclude_keys=None, include_keys=None)
pol = ws.ema_model if cfg.training.use_ema else ws.model
pol.eval(); pol.num_inference_steps = 10
z = zarr.open("$S/dp_zarr/$TASK-mwv-50.zarr", "r")
n = cfg.n_obs_steps
img = torch.from_numpy(z["data/head_camera"][:n][None].astype(np.float32) / 255)
pos = torch.from_numpy(z["data/state"][:n][None])
with torch.no_grad():
    a = pol.predict_action({"head_cam": img, "agent_pos": pos})["action"]
gt = z["data/action"][n - 1:n - 1 + a.shape[1]]
print("RELOAD_OK action", tuple(a.shape), "L1 vs recorded (10 DDIM-free steps, tiny training):", float(np.abs(a[0].numpy() - gt).mean()))
EOF
if [ -n "${GPU:-}" ]; then
  MW_POL=$S RUN_DIR=$S/dp_runs/$TASK-mwv-50-seed0 CKPT=$CK bash scripts/policy/eval_dp.sh $TASK mwv 0 mw_eval_clean 2 \
    > $S/eval_mwv.log 2>&1 && grep -a "Success rate" $S/eval_mwv.log | tail -1
fi
echo "SMOKE_DONE $S"
