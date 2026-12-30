#!/usr/bin/env bash
# 2D Aug+ arm (augp_v11): the exact aug_v11 variants plus rule-based illumination (RGB gain + smooth shadow,
# InternW0-Delta image_domain_jitter), same K and matched optimizer steps. Run detached ON A GPU NODE:
#   'setsid nohup bash <repo>/scripts/policy/augp_chain.sh > <Q>/chain.out 2>&1 < /dev/null &'
set -u
R=${MANYWORLDS_REPO}
W=${MANYWORLDS_OUTPUT}/policy_rt
Q=${MANYWORLDS_OUTPUT}/augp_q
ENV=${MANYWORLDS_HOME}/miniconda3/envs/mw-robotwin-dp-b200
P=$R/scripts/policy
TASKS="click_bell beat_block_hammer lift_pot pick_dual_bottles"
ARM=augp_v11
mkdir -p $Q/jobs $Q/logs
log() { echo "$(date -u +%FT%TZ) $*"; }

if [ ! -e $Q/data_done ]; then
  for t in $TASKS; do
    $ENV/bin/python $P/assemble_arm.py --task $t --arm augp --out $W/arms/$t/$ARM > $Q/logs/data_$t.log 2>&1 &
  done
  wait
  for t in $TASKS; do
    $ENV/bin/python $P/to_dp_zarr.py --task $t --arm $ARM --arm-dir $W/arms/$t/$ARM >> $Q/logs/data_$t.log 2>&1 &
  done
  wait
  for t in $TASKS; do
    [ -e $W/dp_zarr/$t-$ARM-50.zarr ] || { log "BLOCKED data $t ($Q/logs/data_$t.log)"; exit 1; }
  done
  date -Is > $Q/data_done
  log "data done"
fi

if [ ! -e $Q/jobs/train.txt ]; then
  E5="background:e5bg lighting:e5light appearance:e5app"
  for t in $TASKS; do for s in 0 1 2; do
    echo "EPOCHS_SRC=300 MW_POL=$W MW_DP_ENV=$ENV bash $P/train_dp.sh $t $ARM $s" >> $Q/jobs/train.tmp
    for c in 0:25 25:50; do
      for st in clean light randomized; do
        echo "CHUNK=$c WAIT_INPUTS=1 LOG_SUFFIX=_ddim10 MW_DDIM_STEPS=10 MW_POL=$W bash $P/eval_dp.sh $t $ARM $s mw_eval_$st 50" >> $Q/jobs/eval_drmw.tmp
      done
      for v in $E5; do
        for a in $ARM; do
          f=eval_drmw
          echo "CHUNK=$c WAIT_INPUTS=1 LOG_SUFFIX=_ddim10 MW_DDIM_STEPS=10 MW_POL=$W MW_SEEDS=$W/eval_seeds/$t/mw_eval_clean.json MW_E5_VARIANT=${v%%:*} bash $P/eval_dp.sh $t $a $s mw_eval_${v##*:} 50" >> $Q/jobs/$f.tmp
        done
      done
    done
  done; done
  for f in train eval_drmw; do mv $Q/jobs/$f.tmp $Q/jobs/$f.txt; done
  log "jobs: $(wc -l < $Q/jobs/train.txt) train, $(wc -l < $Q/jobs/eval_drmw.txt) drmw evals"
fi

for g in $(seq 0 7); do
  GPU=$g EVAL_THREADS=2 MW_POL=$Q MW_DP_ENV=$ENV setsid nohup nice -n 15 bash $P/prio_worker.sh \
    $Q/jobs/train.txt $Q/jobs/eval_drmw.txt >> $Q/w_$(hostname)_$g.log 2>&1 < /dev/null &
done
log "workers launched on $(hostname -I | awk '{print $1}')"
