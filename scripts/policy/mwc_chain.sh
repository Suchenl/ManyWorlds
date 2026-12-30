#!/usr/bin/env bash
# Compositional arm mwc (docs/policy_experiment_plan.md), run detached on a remote CPU-capable node:
#   tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/policy/mwc_chain.sh > <W_COMBO>/logs/mwc_chain.out 2>&1 &'
#   1 gate     wait until <W_COMBO>/gate_v11.jsonl (newsrc_round.sh over W_COMBO) is final: every unit accepted or
#              rejected at its last attempt, up to MAX_PENDING pending units; at most WAIT_H hours
#   2 select   select_combo.py --tag v11 (K = the task's mwv K)
#   3 data     assemble_arm.py / to_dp_zarr.py -> arms/<task>/mwc_v11, dp_zarr/<task>-mwc_v11-50.zarr
#   4 queue    DDPM training lines in <WP> (3 seeds per task, placement-gated) appended to <F>/jobs/p1_train_main.txt;
#              DDIM-10 eval chunks appended to <F>/jobs/p4_eval_main_lc.txt: mwc on the five settings, then the main
#              arms on mw_eval_randomized (the prio_worker.sh workers of <F> rescan their lists, WAIT_INPUTS=1 waits
#              for the checkpoints)
# Markers <W_COMBO>/mwc_chain/<step>.
set -u
R=${MANYWORLDS_REPO}
E=${MANYWORLDS_HOME}/miniconda3/envs
PY=$E/F3GS/bin/python
DPY=$E/mw-robotwin-dp/bin/python
P=$R/scripts/policy
WP=${MANYWORLDS_OUTPUT}/policy_rt
WC=${MW_COMBO:-${MANYWORLDS_OUTPUT}/policy_rt_combo}
F=${MANYWORLDS_OUTPUT}/policy_rt_fm
TASKS="click_bell beat_block_hammer lift_pot pick_dual_bottles"
MAIN_ARMS="src mwv_v11 mwu_v11 aug_v11 dr_v11"
SETTINGS="mw_eval_clean mw_eval_background mw_eval_light mw_eval_clutter mw_eval_randomized"
M=$WC/mwc_chain
mkdir -p $M
cd $R
export PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 MW_POL=$WP MW_COMBO=$WC OMP_NUM_THREADS=4
log() { echo "$(date -u +%FT%TZ) $*"; }

if [ ! -e $M/gate ]; then
  t0=$(date +%s)
  until $PY - "$WC" "${MAX_PENDING:-11}" <<'EOF'
import json, sys
from pathlib import Path
wc, mx = Path(sys.argv[1]), int(sys.argv[2])
g = wc / "gate_v11.jsonl"
man = [json.loads(l) for l in open(wc / "manifest.jsonl") if l.strip() and not json.loads(l).get("skip")]
rows = {r["unit"]: r for r in (json.loads(l) for l in open(g))} if g.exists() else {}
pend = sum(1 for r in man if (x := rows.get(f"{r['source_id']}__{r['request_id']}")) is None
           or x["status"] not in ("accepted", "rejected") or (x["status"] == "rejected" and x.get("attempt", 0) < 2))
print(f"pending {pend}/{len(man)}", flush=True)
sys.exit(0 if pend <= mx else 1)
EOF
  do
    [ $(( $(date +%s) - t0 )) -gt $(( ${WAIT_H:-30} * 3600 )) ] && { log "gate wait timed out, using the current gate"; break; }
    sleep 1800
  done
  date -Is > $M/gate
fi

if [ ! -e $M/select ]; then
  $PY $P/select_combo.py --tag v11 || { log "BLOCKED select"; exit 1; }
  date -Is > $M/select
fi

if [ ! -e $M/data ]; then
  for t in $TASKS; do
    ( PYTHONPATH=$R/src $DPY $P/assemble_arm.py --task $t --arm mwc --tag v11 --out $WP/arms/$t/mwc_v11 \
        && $DPY $P/to_dp_zarr.py --task $t --arm mwc_v11 --arm-dir $WP/arms/$t/mwc_v11 ) > $WC/logs/mwc_data_$t.log 2>&1 &
  done
  wait
  for t in $TASKS; do
    [ -e $WP/dp_zarr/$t-mwc_v11-50.zarr ] || { log "BLOCKED data $t (see $WC/logs/mwc_data_$t.log)"; exit 1; }
  done
  date -Is > $M/data
fi

if [ ! -e $M/queue ]; then
  gate='while f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU); [ ${f:-0} -lt 26000 ]; do sleep 120; done; '
  ev="WAIT_INPUTS=1 LOG_SUFFIX=_ddim10 MW_DDIM_STEPS=10 MW_POL=$WP bash $P/eval_dp.sh"
  for t in $TASKS; do for s in 0 1 2; do
    echo "${gate}EPOCHS_SRC=300 MW_POL=$WP bash $P/train_dp.sh $t mwc_v11 $s" >> $F/jobs/p1_train_main.txt
  done; done
  for st in $SETTINGS; do for t in $TASKS; do for s in 0 1 2; do for c in 0 10 20 30 40; do
    echo "CHUNK=$c:$((c + 10)) $ev $t mwc_v11 $s $st 50" >> $F/jobs/p4_eval_main_lc.txt
  done; done; done; done
  for a in $MAIN_ARMS; do for t in $TASKS; do for s in 0 1 2; do for c in 0 10 20 30 40; do
    echo "CHUNK=$c:$((c + 10)) $ev $t $a $s mw_eval_randomized 50" >> $F/jobs/p4_eval_main_lc.txt
  done; done; done; done
  date -Is > $M/queue
  log "queued: 12 trainings, $((5 * 4 * 3 * 5)) mwc eval chunks, $((5 * 4 * 3 * 5)) randomized chunks of the main arms"
fi
log "mwc chain done"
