#!/usr/bin/env bash
# DR + ManyWorlds arm (drmw_v11): the dr_v11 episodes (50 sources + count-matched simulator-DR demos) plus the
# ManyWorlds-selected renders of mwv_v11, i.e. both kinds of extra data on top of the same 50 sources. Matched
# optimizer steps (train_dp.sh). Also queues the missing E5 evals of dr_v11 so DR and DR+MW share every condition.
# Run detached ON A GPU NODE (data assembly is CPU work there, not on the dev machine):
#   ssh ... 'setsid nohup bash <repo>/scripts/policy/drmw_chain.sh > <Q>/chain.out 2>&1 < /dev/null &'
# Second node: GPU=<g> MW_POL=<Q> bash prio_worker.sh <Q>/jobs/eval_dr_e5.txt <Q>/jobs/train.txt <Q>/jobs/eval_drmw.txt
set -u
R=${MANYWORLDS_REPO}
W=${MANYWORLDS_OUTPUT}/policy_rt
Q=${MANYWORLDS_OUTPUT}/drmw_q
ENV=${MANYWORLDS_HOME}/miniconda3/envs/mw-robotwin-dp-b200
P=$R/scripts/policy
TASKS="click_bell beat_block_hammer lift_pot pick_dual_bottles"
ARM=drmw_v11
mkdir -p $Q/jobs $Q/logs
log() { echo "$(date -u +%FT%TZ) $*"; }

if [ ! -e $Q/data_done ]; then
  for t in $TASKS; do
    $ENV/bin/python - "$W" "$t" "$ARM" <<'EOF' > $Q/logs/data_$t.log 2>&1 &
import json, os, sys
from pathlib import Path
W, t, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
dr, mw, out = W / "arms" / t / "dr_v11", W / "arms" / t / "mwv_v11", W / "arms" / t / arm
if (out / "episodes.jsonl").exists():
    raise SystemExit(f"{out} already assembled")
(out / "data").mkdir(parents=True), (out / "instructions").mkdir(parents=True)
def link(src_dir, i, j):
    os.symlink(os.path.realpath(src_dir / "data" / f"episode{i}.hdf5"), out / "data" / f"episode{j}.hdf5")
    ins = src_dir / "instructions" / f"episode{i}.json"
    if ins.exists():
        os.symlink(os.path.realpath(ins), out / "instructions" / f"episode{j}.json")
rows = []
for r in map(json.loads, open(dr / "episodes.jsonl")):
    link(dr, r["episode"], len(rows)); rows.append({**r, "episode": len(rows), "from": "dr_v11"})
n_dr = len(rows)
for r in map(json.loads, open(mw / "episodes.jsonl")):
    if r["kind"] != "render":
        continue
    link(mw, r["episode"], len(rows)); rows.append({**r, "episode": len(rows), "from": "mwv_v11"})
with open(out / "episodes.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
print(f"{t}/{arm}: {len(rows)} episodes ({n_dr} from dr_v11, {len(rows) - n_dr} ManyWorlds renders)")
EOF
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
        for a in $ARM dr_v11; do
          f=$([ $a = $ARM ] && echo eval_drmw || echo eval_dr_e5)
          echo "CHUNK=$c WAIT_INPUTS=1 LOG_SUFFIX=_ddim10 MW_DDIM_STEPS=10 MW_POL=$W MW_SEEDS=$W/eval_seeds/$t/mw_eval_clean.json MW_E5_VARIANT=${v%%:*} bash $P/eval_dp.sh $t $a $s mw_eval_${v##*:} 50" >> $Q/jobs/$f.tmp
        done
      done
    done
  done; done
  for f in train eval_drmw eval_dr_e5; do mv $Q/jobs/$f.tmp $Q/jobs/$f.txt; done
  log "jobs: $(wc -l < $Q/jobs/train.txt) train, $(wc -l < $Q/jobs/eval_drmw.txt) drmw evals, $(wc -l < $Q/jobs/eval_dr_e5.txt) dr E5 evals"
fi

for g in $(seq 0 7); do
  GPU=$g EVAL_THREADS=2 MW_POL=$Q MW_DP_ENV=$ENV setsid nohup nice -n 15 bash $P/prio_worker.sh \
    $Q/jobs/train.txt $Q/jobs/eval_drmw.txt $Q/jobs/eval_dr_e5.txt >> $Q/w_$(hostname)_$g.log 2>&1 < /dev/null &
done
log "workers launched on $(hostname -I | awk '{print $1}')"
