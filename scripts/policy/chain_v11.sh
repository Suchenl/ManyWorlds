#!/usr/bin/env bash
# ManyWorlds-arm chain with the paper's release rule (gate v11 = v10 + start-state leak check, outputs/tmp/v11), for
# every policy task at once; replaces chain_v10.sh (which gated OOM-unscored renders and trained at EPOCHS_SRC=600).
#   main   (one node, the first training node):
#     tgpu --ip <ip> bash -lc 'LEAK_URL=http://<h>:<p>/v1 setsid nohup bash <repo>/scripts/policy/chain_v11.sh > <W>/logs/chain_v11.out 2>&1 &'
#   train-node (any further node; same claims, so nodes share the train list):
#     tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/policy/chain_v11.sh train-node > /dev/null 2>&1 &'
# Steps, each checked (a failed check logs "BLOCKED ..." in <W>/logs/chain_v11.log and stops the chain):
#   1 inputs   motion v8 + metrics_v9 cover every unit; no score file carries a W1 gate-component error (else
#              rescore_w1.sh on this node's idle cards, up to 3 rounds); p_leak for every attempt (policy_leak.py)
#   2 gate     merge_v10_scores.py -> pick_attempts.py --rule v11 -> <W>/gate_v11.jsonl; unscored <= MAX_UNSCORED
#   3 select   select_renders.py --tag v11 (K = min(200, #released)); K >= K_MIN for every task
#   4 data     assemble_arm.py / to_dp_zarr.py -> arms/<task>/<arm>_v11, dp_zarr/<task>-<arm>_v11-50.zarr;
#              src100m = the src100 zarr (symlink) trained at the matched steps
#   5 train    train_v11.txt, EPOCHS_SRC=300 (matched steps, as src / aug / dr): queue_worker.sh on idle cards only
#              (< 2 GB at launch, no eval workers), TRAIN_PER_GPU per card, MIN_FREE_MB placement wait, MAX_RETRY=2
#   6 eval     DDPM-100 clean + background 10-episode chunks appended to jobs/eval_mw_ddpm.txt (main arms) or
#              eval_scale_ddpm.txt (mwk*, src100m) as each final checkpoint lands; a run failed after its retries is
#              logged BLOCKED. A training node whose queue is empty starts EVAL_PER_GPU prio workers per card.
# Markers <W>/chain_v11/<step>; log <W>/logs/chain_v11.log.
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
E=${MANYWORLDS_HOME}/miniconda3/envs
PY=$E/F3GS/bin/python
DPY=$E/mw-robotwin-dp/bin/python
P=$R/scripts/policy
M=$W/chain_v11
TASKS=${TASKS:-"click_bell beat_block_hammer lift_pot pick_dual_bottles"}
SCALE_TASKS="click_bell beat_block_hammer"
K_MIN=${K_MIN:-100}
MAX_UNSCORED=${MAX_UNSCORED:-0.01}
TRAIN_PER_GPU=${TRAIN_PER_GPU:-2}
MIN_FREE_MB=${MIN_FREE_MB:-30000}
EVAL_PER_GPU=${EVAL_PER_GPU:-6}
TJ=$W/jobs/train_v11.txt
mkdir -p $M
H=$(hostname -I | awk '{print $1}')
cd $R
export PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
log() { echo "$(date -Is) $H $*" >> $W/logs/chain_v11.log; }
blocked() { log "BLOCKED $*"; exit 1; }
idle_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}' | tr '\n' ' '; }

inputs() {   # -> "units N motion a v9 b w1err c" over TASKS; writes <W>/tmp/w1_errors.txt
  $PY - $W $TASKS <<'EOF'
import json, sys
from pathlib import Path
W, tasks = Path(sys.argv[1]), sys.argv[2:]
G = ("sam3", "sam2", "cowtracker", "tapnextpp")
us = [f"{r['source_id']}__{r['request_id']}" for r in map(json.loads, open(W / "manifest.jsonl"))
      if not r.get("skip") and any(f"-{t}-" in r["source_id"] for t in tasks)]
mo = sum((W / f"motion_v8/h3_sv_turbo/{u}.json").exists() for u in us)
v9 = sum((W / f"metrics_v9/rt/h3_sv_turbo/{u}/gen.json").exists() for u in us)
err = []
for u in us:
    p = W / f"scores/h3_sv_turbo/{u}.json"
    e = ((json.loads(p.read_text()).get("extra") or {}).get("w1") or {}).get("timings", {}).get("errors") or {} if p.exists() else {"missing": 1}
    if any(k in G or k == "missing" for k in e):
        err.append(u)
(W / "tmp/w1_errors.txt").write_text("".join(u + "\n" for u in err))
print(f"units {len(us)} motion {mo} v9 {v9} w1err {len(err)}")
EOF
}

step_inputs() {
  [ -e $M/inputs ] && return
  local s n mo v9 er last="" still=0 round=0
  while :; do
    s=$(inputs) || blocked "input census failed: $s"
    read -r _ n _ mo _ v9 _ er <<< "$s"
    if [ "$mo" = "$n" ] && [ "$v9" = "$n" ] && [ "$er" = 0 ]; then log "inputs complete: $s"; break; fi
    [ "$s" = "$last" ] && still=$((still + 1)) || still=0
    last=$s
    # W1 errors with no progress for 30 min (no rescore running elsewhere): rescore them here
    if [ "$er" != 0 ] && [ $still -ge 3 ]; then
      [ $round -ge 3 ] && blocked "W1 gate-component errors left after 3 rescore rounds: $s (<W>/tmp/w1_errors.txt)"
      round=$((round + 1)); cp $W/tmp/w1_errors.txt $W/tmp/w1_errors.round$round.txt
      log "rescore round $round here: $s"
      UNITS=$W/tmp/w1_errors.round$round.txt TAG=chain11_$round PER_GPU=2 W1_EXTRA=--skip-tracker bash $P/rescore_w1.sh ||
        blocked "rescore_w1 failed (no idle card?)"
      still=0; continue
    fi
    [ $still -ge 18 ] && blocked "no input progress for 3 h: $s"
    sleep 600
  done
  [ -n "${LEAK_URL:-}" ] || blocked "LEAK_URL unset (gate v11 needs p_leak)"
  local k
  for k in 1 2 3; do
    nice -n 10 $PY $P/policy_leak.py --urls $LEAK_URL >> $W/logs/chain_v11.log 2>&1 && { touch $M/inputs; return; }
    log "policy_leak attempt $k left items unscored"; sleep 300
  done
  blocked "p_leak missing after 3 attempts (judge $LEAK_URL)"
}

step_gate() {
  [ -e $M/gate ] && return
  nice -n 15 $PY $P/merge_v10_scores.py --workers 8 >> $W/logs/chain_v11.log 2>&1 || blocked "merge_v10_scores failed"
  # gate_v11.jsonl = round 0 (select_renders.py --gate0); gate_v11_s1.jsonl = round 0 + the retry run, only once the
  # retry run is fully scored (marker <M>/retry_scored, set by hand after its score / motion / v9 / ghost / leak pass)
  local out runs u pass i
  # a retry round in flight (retry_s1.jsonl, score_retry.sh): select from round 0 + retry, not round 0 alone
  if [ -e $W/retry_s1.jsonl ] && [ -z "${NO_RETRY:-}" ]; then
    i=0
    while [ ! -e $M/retry_scored ]; do
      [ $i -ge 48 ] && blocked "retry round not scored after 8 h (logs/score_retry.log); NO_RETRY=1 gates round 0 only"
      [ $i = 0 ] && log "waiting for the retry round (score_retry.sh -> $M/retry_scored)"
      i=$((i + 1)); sleep 600
    done
  fi
  for out in gate_v11 gate_v11_s1; do
    runs="h3_sv_turbo"
    if [ $out = gate_v11_s1 ]; then [ -e $M/retry_scored ] || continue; runs="h3_sv_turbo h3_sv_turbo_s1"; fi
    for pass in 0 1; do
      nice -n 15 $PY scripts/dataset/pick_attempts.py --root $W --manifest $W/manifest.jsonl --runs $runs --rule v11 \
        --leak-dir $W/leak --extra-score-dir $W/scores_v10 --out $W/$out.jsonl >> $W/logs/chain_v11.log 2>&1 ||
        blocked "pick_attempts --rule v11 ($runs) failed"
      # units scored --skip-tracker whose motion check falls back to pck: one tracker pass (--overwrite), then re-gate
      [ $out = gate_v11 ] && [ $pass = 0 ] || break
      $PY -c "
import json
for r in map(json.loads, open('$W/$out.jsonl')):
    if 'pending_v7_tracker' in (r.get('pending') or []): print(r['unit'])" > $W/tmp/w1_tracker_units.txt
      [ -s $W/tmp/w1_tracker_units.txt ] || break
      log "tracker pass for $(wc -l < $W/tmp/w1_tracker_units.txt) pck-fallback units"
      UNITS=$W/tmp/w1_tracker_units.txt TAG=chain11_trk PER_GPU=1 W1_EXTRA=--overwrite bash $P/rescore_w1.sh ||
        blocked "tracker rescore failed (no idle card?)"
    done
    u=$($PY -c "
import json; R=[json.loads(l) for l in open('$W/$out.jsonl')]
print(sum(r['status']=='unscored' for r in R)/max(1,len(R)))")
    $PY -c "import sys; sys.exit(0 if $u <= $MAX_UNSCORED else 1)" || blocked "$out: unscored fraction $u > $MAX_UNSCORED"
    log "$out done (runs $runs, unscored fraction $u)"
  done
  touch $M/gate
}

step_select() {
  [ -e $M/select ] && return
  nice -n 15 $PY $P/select_renders.py --tasks $TASKS --tag v11 --gate0 $W/gate_v11.jsonl \
    --gate1 $W/gate_v11_s1.jsonl >> $W/logs/chain_v11.log 2>&1 || blocked "select_renders --tag v11 failed"
  local bad
  bad=$($PY -c "
import json; s=json.load(open('$W/arms/select_summary.v11.json'))
print(' '.join(f'{t}:K={v[\"K\"]}' for t, v in s.items() if v['K'] < $K_MIN))")
  [ -z "$bad" ] || blocked "K below K_MIN=$K_MIN: $bad"
  touch $M/select; log "selected (gate v11): $(cat $W/arms/select_summary.v11.json | $PY -c "
import json,sys; s=json.load(sys.stdin); print('; '.join(f'{t} K={v[\"K\"]} K_r={v[\"K_r\"]}' for t,v in s.items()))")"
}

arm_list() {   # task -> render arms with a selection file, main arms first
  local t=$1 a out="mwv mwu mwr"
  for a in mwvr mwur; do [ -f $W/arms/$t/renders_$a.v11.json ] && out="$out $a"; done
  case " $SCALE_TASKS " in *" $t "*) out="$out mwk1 mwk3 mwk6" ;; esac
  echo $out
}

step_data() {
  [ -e $M/data ] && return
  local DJ=$W/jobs/data_v11.txt t a s
  : > $DJ.tmp; : > $TJ.tmp
  for t in $TASKS; do for a in $(arm_list $t); do
    echo "cd $R && PYTHONPATH=$R/src $DPY $P/assemble_arm.py --task $t --arm $a --tag v11 --out $W/arms/$t/${a}_v11 && $DPY $P/to_dp_zarr.py --task $t --arm ${a}_v11 --arm-dir $W/arms/$t/${a}_v11" >> $DJ.tmp
  done; done
  # train order: main arms of every task, then mwvr / mwur, then the scaling arms and src100m
  for a in mwv mwu mwr mwvr mwur mwk1 mwk3 mwk6; do for t in $TASKS; do
    case " $(arm_list $t) " in *" $a "*) for s in 0 1 2; do echo "EPOCHS_SRC=300 bash $P/train_dp.sh $t ${a}_v11 $s" >> $TJ.tmp; done ;; esac
  done; done
  for t in $SCALE_TASKS; do
    [ -e $W/dp_zarr/$t-src100m-50.zarr ] || ln -s $W/dp_zarr/$t-src100-50.zarr $W/dp_zarr/$t-src100m-50.zarr
    [ -e $W/dp_zarr/$t-src100m-50.info.json ] || cp $W/dp_zarr/$t-src100-50.info.json $W/dp_zarr/$t-src100m-50.info.json
    for s in 0 1 2; do echo "EPOCHS_SRC=300 bash $P/train_dp.sh $t src100m $s" >> $TJ.tmp; done
  done
  mv $DJ.tmp $DJ
  CPU=6 bash $P/queue_worker.sh $DJ > $W/logs/chain_v11_data.out 2>&1
  local miss=""
  for t in $TASKS; do for a in $(arm_list $t); do
    [ -d $W/dp_zarr/$t-${a}_v11-50.zarr ] || miss="$miss $t/$a"
  done; done
  [ -z "$miss" ] || blocked "data: zarr missing for$miss (logs/queue_data_v11)"
  mv $TJ.tmp $TJ
  touch $M/data; log "data done; $(grep -c . $TJ) training runs in $TJ"
}

unclaimed() {   # train lines without a claim dir
  local line n=0
  while IFS= read -r line; do
    [ -n "$line" ] && [ ! -d $W/_claims/train_v11/$(printf '%s' "$line" | md5sum | cut -c1-16) ] && n=$((n + 1))
  done < $TJ
  echo $n
}
train_cards() {   # $1 = cards: the training queue on them, then eval workers on the same cards
  local G=$1 g j
  log "train-node: training on cards $G x$TRAIN_PER_GPU (MIN_FREE_MB=$MIN_FREE_MB, MAX_RETRY=2)"
  GPUS="$G" MIN_FREE_MB=$MIN_FREE_MB MAX_RETRY=2 bash $P/queue_worker.sh $TJ $TRAIN_PER_GPU \
    > $W/logs/chain_v11_train_${H}_${G// /}.out 2>&1
  log "train-node: queue empty on $G"
  [ "${EVAL_AFTER_TRAIN:-1}" = 1 ] || return 0
  for g in $G; do for ((j = 0; j < EVAL_PER_GPU; j++)); do
    GPU=$g EVAL_THREADS=2 setsid bash $W/patch/prio_worker.sh $W/jobs/eval_mw_ddpm.txt $W/jobs/eval_main_ddpm.txt \
      $W/jobs/eval_scale_ddpm.txt $W/jobs/eval_base_v3.txt < /dev/null > /dev/null 2>&1 &
    echo "$H prio2_worker gpu$g pid $! (chain_v11 after training) $(date -u +%FT%TZ)" >> $W/logs/pids.txt
  done; done
  log "train-node: started $EVAL_PER_GPU eval workers per card on $G"
}
train_here() {   # while train lines are unclaimed: every 10 min, cards that became idle (< 2 GB) join the queue
  local G mine=" " g new
  while [ "$(unclaimed)" -gt 0 ]; do
    G=${TRAIN_GPUS:-$(idle_gpus)}; new=""
    for g in $G; do case "$mine" in *" $g "*) ;; *) new="$new $g"; mine="$mine$g " ;; esac; done
    [ -n "$new" ] && { train_cards "${new# }" & }
    [ -n "${TRAIN_GPUS:-}" ] && break
    sleep 600
  done
  wait
}

eval_lines() {   # task arm seed
  for st in mw_eval_clean mw_eval_background; do
    for c in 0 10 20 30 40; do
      echo "WAIT_INPUTS=1 CHUNK=$c:$((c + 10)) LOG_SUFFIX=_ddpm bash $P/eval_dp.sh $1 $2 $3 $st 50"
    done
  done
}

ckpt_done() {   # task arm seed
  local run=$W/dp_runs/$1-$2-50-seed$3 ep
  [ -f $run/run.json ] || return 1
  ep=$($DPY -c "import json; print(json.load(open('$run/run.json'))['epochs'])" 2>/dev/null) || return 1
  [ -f $run/checkpoints/$1-$2-50-$3/$ep.ckpt ]
}

queue_evals() {
  local left=1 nfail ev t a s c
  while [ $left -gt 0 ]; do
    left=0; nfail=0
    while read -r _ _ _ t a s; do
      [ -e $M/ev.$t.$a.$s ] && continue
      c=$W/_claims/train_v11/$(printf '%s' "EPOCHS_SRC=300 bash $P/train_dp.sh $t $a $s" | md5sum | cut -c1-16)
      if ckpt_done $t $a $s; then
        case $a in mwk*|src100m) ev=$W/jobs/eval_scale_ddpm.txt ;; *) ev=$W/jobs/eval_mw_ddpm.txt ;; esac
        eval_lines $t $a $s >> $ev; touch $M/ev.$t.$a.$s; log "eval queued $t $a s$s"
      elif [ -e $c/failed ]; then
        log "BLOCKED train failed after retries: $t $a s$s ($c/fail_log)"; touch $M/ev.$t.$a.$s; nfail=$((nfail + 1))
      else left=$((left + 1)); fi
    done < $TJ
    [ $left -gt 0 ] && sleep 600
  done
  log "all training finished; evals queued (failed runs: $(ls $W/_claims/train_v11/*/failed 2>/dev/null | wc -l))"
}

if [ "${1:-}" = train-node ]; then
  until [ -e $M/data ]; do sleep 300; done   # not the list itself: it may hold early src100m lines before step_data
  train_here
  exit
fi
log "chain_v11 start pid $$ tasks: $TASKS"
step_inputs
step_gate
step_select
step_data
train_here &
queue_evals
wait
log "chain_v11 done"
