#!/usr/bin/env bash
# K-matched baselines for chain_v11.sh: aug / dr rebuilt at each task's gate v11 K (select_summary.v11.json, the K of
# mwv / mwu; plan: a task that releases fewer than 200 renders gets aug / dr retrained at the released K) as
# aug_v11 / dr_v11, appended to the chain's train list (its train nodes place them like any other run). Evals: aug_v11
# is queued by chain_v11 (clean + background); dr_v11 here, clean only (dr trains on randomized scenes, so the single
# factors are not held out; same as the K = 200 dr runs). Log <W>/logs/chain_v11.log.
#   tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/policy/kmatch_v11.sh > /dev/null 2>&1 &'
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
E=${MANYWORLDS_HOME}/miniconda3/envs
DPY=$E/mw-robotwin-dp/bin/python
P=$R/scripts/policy
M=$W/chain_v11
TJ=$W/jobs/train_v11.txt
TASKS=${TASKS:-"click_bell beat_block_hammer lift_pot pick_dual_bottles"}
H=$(hostname -I | awk '{print $1}')
cd $R
export PYTHONDONTWRITEBYTECODE=1
log() { echo "$(date -Is) $H kmatch: $*" >> $W/logs/chain_v11.log; }
blocked() { log "BLOCKED $*"; exit 1; }
[ -e $M/data ] || blocked "chain_v11 data step not done"
K() { python3 -c "import json; print(json.load(open('$W/arms/select_summary.v11.json'))['$1']['K'])"; }

DJ=$W/jobs/data_v11k.txt
if [ ! -e $M/kmatch_data ]; then
  : > $DJ.tmp
  for t in $TASKS; do for a in aug dr; do
    echo "cd $R && PYTHONPATH=$R/src $DPY $P/assemble_arm.py --task $t --arm $a --extra $(K $t) --out $W/arms/$t/${a}_v11 && $DPY $P/to_dp_zarr.py --task $t --arm ${a}_v11 --arm-dir $W/arms/$t/${a}_v11" >> $DJ.tmp
  done; done
  mv $DJ.tmp $DJ
  log "building aug_v11 / dr_v11 at K = $(for t in $TASKS; do printf '%s:%s ' $t $(K $t); done)"
  CPU=8 bash $P/queue_worker.sh $DJ > $W/logs/kmatch_v11_data.out 2>&1
  miss=""
  for t in $TASKS; do for a in aug dr; do
    n=$(python3 -c "import json; print(json.load(open('$W/dp_zarr/$t-${a}_v11-50.info.json'))['episodes'] - 50)" 2>/dev/null)
    [ "$n" = "$(K $t)" ] || miss="$miss $t/$a($n)"
  done; done
  [ -z "$miss" ] || blocked "aug_v11 / dr_v11 zarr missing or K mismatch:$miss (logs/queue_data_v11k)"
  touch $M/kmatch_data
fi

for t in $TASKS; do for a in aug_v11 dr_v11; do for s in 0 1 2; do
  line="EPOCHS_SRC=300 bash $P/train_dp.sh $t $a $s"
  grep -qxF "$line" $TJ || echo "$line" >> $TJ
  [ $a = dr_v11 ] && touch $M/ev.$t.$a.$s   # chain_v11 would queue clean + background; dr gets clean only (below)
done; done; done
log "train list: aug_v11 / dr_v11 appended ($(grep -c . $TJ) runs)"

ckpt_done() {
  local run=$W/dp_runs/$1-$2-50-seed$3 ep
  [ -f $run/run.json ] || return 1
  ep=$($DPY -c "import json; print(json.load(open('$run/run.json'))['epochs'])" 2>/dev/null) || return 1
  [ -f $run/checkpoints/$1-$2-50-$3/$ep.ckpt ]
}
left=1
while [ $left -gt 0 ]; do
  left=0
  for t in $TASKS; do for s in 0 1 2; do
    [ -e $M/evk.$t.dr_v11.$s ] && continue
    c=$W/_claims/train_v11/$(printf '%s' "EPOCHS_SRC=300 bash $P/train_dp.sh $t dr_v11 $s" | md5sum | cut -c1-16)
    if ckpt_done $t dr_v11 $s; then
      for ch in 0 10 20 30 40; do
        echo "WAIT_INPUTS=1 CHUNK=$ch:$((ch + 10)) LOG_SUFFIX=_ddpm bash $P/eval_dp.sh $t dr_v11 $s mw_eval_clean 50" >> $W/jobs/eval_mw_ddpm.txt
      done
      touch $M/evk.$t.dr_v11.$s; log "eval queued $t dr_v11 s$s (clean)"
    elif [ -e $c/failed ]; then
      touch $M/evk.$t.dr_v11.$s; log "BLOCKED train failed after retries: $t dr_v11 s$s ($c/fail_log)"
    else left=$((left + 1)); fi
  done; done
  [ $left -gt 0 ] && sleep 600
done
log "dr_v11 evals queued"
