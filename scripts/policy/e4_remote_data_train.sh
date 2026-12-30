#!/usr/bin/env bash
# E4 matched-pool arm: data assembly + 12 matched-steps trainings on ONE non-eval-fleet node
# (docs/e4_preregistration.md). Run detached ON THE TRAINING NODE:
#   tgpu --ip <ip> bash -lc 'setsid nohup nice -n 15 bash <repo>/scripts/policy/e4_remote_data_train.sh > <W>/logs/e4_remote.out 2>&1 &'
# Steps (markers under <W>/e4_chain/): data -> train (per-GPU sequential shells, <=3 runs/card) -> wait ckpts ->
# touch train_done. Eval queueing is done by scripts/policy/e4_eval_queue.sh on the dev machine.
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
DPENV=${MW_DP_ENV:-python
P=$R/scripts/policy
TASKS="click_bell beat_block_hammer lift_pot pick_dual_bottles"
GPUS=${E4_GPUS:-"0 2 4 6 7"}          # node default: 1/3/5 carry another tenant's jobs
M=$W/e4_chain
mkdir -p $M $W/logs
cd $R
export MW_POL=$W MW_POL_LOGS=$W/logs PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=8
log() { echo "$(date -u +%FT%TZ) $*"; }

if [ ! -e $M/data ]; then
  log "e4 data assembly start"
  for t in $TASKS; do
    ( $PY $P/assemble_arm.py --task $t --arm mwu --tag e4 --out $W/arms/$t/mwu_e4 \
        && $PY $P/to_dp_zarr.py --task $t --arm mwu_e4 --arm-dir $W/arms/$t/mwu_e4 ) \
      > $W/logs/e4_data_$t.log 2>&1 &
  done
  wait
  ok=1
  for t in $TASKS; do
    [ -e $W/dp_zarr/$t-mwu_e4-50.zarr ] || { log "BLOCKED data $t (see $W/logs/e4_data_$t.log)"; ok=0; }
  done
  [ $ok = 1 ] || exit 1
  date -Is > $M/data
  log "e4 data done"
fi

if [ ! -e $M/train_launched ]; then
  : > $W/logs/e4_train_status.txt
  i=0; np=$(echo $GPUS | wc -w)
  declare -A RUNS
  for t in $TASKS; do for s in 0 1 2; do
    g=$(echo $GPUS | awk -v i=$i -v n=$np '{print $(i % n + 1)}')
    RUNS[$g]="${RUNS[$g]:-} $t $s"
    i=$((i + 1))
  done; done
  for g in $GPUS; do
    [ -n "${RUNS[$g]:-}" ] || continue
    setsid nohup bash -c '
      g="$1"; shift
      while [ $# -ge 2 ]; do
        t="$1"; s="$2"; shift 2
        echo "$(date -u +%FT%TZ) start $t $s gpu$g" >> "$MW_POL_LOGS/e4_train_status.txt"
        GPU=$g EPOCHS_SRC=300 MW_POL=$MW_POL MW_DP_ENV='"$DPENV"' nice -n 15 \
          bash '"$P"'/train_dp.sh "$t" mwu_e4 "$s" > "$MW_POL_LOGS/e4_train_${t}_s${s}.log" 2>&1
        rc=$?
        echo "$(date -u +%FT%TZ) rc=$rc $t $s gpu$g" >> "$MW_POL_LOGS/e4_train_status.txt"
      done' _ "$g" ${RUNS[$g]} > $W/logs/e4_gpu$g.out 2>&1 &
  done
  date -Is > $M/train_launched
  log "e4 trainings launched: 12 runs on GPUs '$GPUS' (per-GPU shells $W/logs/e4_gpu*.out, status $W/logs/e4_train_status.txt)"
fi

# wait for every run to resolve: final checkpoint exists (done) or a status line records a failure
WAIT_H=${WAIT_H:-20}; t0=$(date +%s)
while true; do
  pending=0
  for t in $TASKS; do for s in 0 1 2; do
    run=$W/dp_runs/$t-mwu_e4-50-seed$s
    e=""
    [ -e $run/run.json ] && e=$($PY -c "import json;print(json.load(open('$run/run.json'))['epochs'])" 2>/dev/null)
    if [ -n "$e" ] && [ -e $run/checkpoints/$t-mwu_e4-50-$s/$e.ckpt ]; then continue; fi
    grep -q " rc=[1-9] $t $s " $W/logs/e4_train_status.txt 2>/dev/null && continue
    pending=$((pending + 1))
  done; done
  [ $pending = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt $(( WAIT_H * 3600 )) ] && { log "BLOCKED train wait timeout: $pending runs unresolved"; exit 2; }
  sleep 600
done
if grep -q " rc=[1-9] " $W/logs/e4_train_status.txt; then
  log "e4 trainings finished WITH failures (see $W/logs/e4_train_status.txt)"
else
  log "e4 trainings all done"
fi
date -Is > $M/train_done
log "e4 remote chain done"