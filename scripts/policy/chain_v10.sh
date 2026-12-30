#!/usr/bin/env bash
# Detached ManyWorlds-arm chain on one GPU node, per task group (G1 = click_bell beat_block_hammer, G2 = lift_pot
# pick_dual_bottles): wait until motion v8 + metrics_v9 cover the group's renders (or stall 60 min) ->
# merge_v10_scores.py -> pick_attempts.py --rule v10 (gate_v10_<g>.jsonl) -> select_renders.py --tag v10 ->
# assemble_arm + to_dp_zarr (CPU queue) -> train queue (TRAIN_GPUS, K per card) -> eval lines (DDPM-100, clean +
# background, 10-episode chunks) appended to jobs/eval_mw_ddpm.txt / eval_scale_ddpm.txt as each checkpoint lands
# (prio_worker.sh slots pick them up first). G1 also gets the scaling arms (mwk1/3/6) and src100.
#   tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/policy/chain_v10.sh > <W>/logs/chain_v10.out 2>&1 &'
# Log <W>/logs/chain_v10.log; markers <W>/chain_v10/<g>.<step>.
set -u
R=${MANYWORLDS_REPO}
W=${MANYWORLDS_OUTPUT}/policy_rt
E=${MANYWORLDS_HOME}/miniconda3/envs
PY=$E/F3GS/bin/python
DPY=$E/mw-robotwin-dp/bin/python
P=$R/scripts/policy
M=$W/chain_v10
mkdir -p $M
H=$(hostname -I | awk '{print $1}')
cd $R
export PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
log() { echo "$(date -Is) $*" >> $W/logs/chain_v10.log; }

coverage() {   # tasks... -> "motion a/n v9 b/n"
  $PY - "$@" <<'EOF'
import json, sys
W = "${MANYWORLDS_OUTPUT}/policy_rt"
from pathlib import Path
us = [f"{r['source_id']}__{r['request_id']}" for r in map(json.loads, open(W + "/manifest.jsonl"))
      if any(f"-{t}-" in r["source_id"] for t in sys.argv[1:])]
mo = sum(Path(f"{W}/motion_v8/h3_sv_turbo/{u}.json").exists() for u in us)
v9 = sum(Path(f"{W}/metrics_v9/rt/h3_sv_turbo/{u}/gen.json").exists() for u in us)
print(f"motion {mo}/{len(us)} v9 {v9}/{len(us)}")
EOF
}

wait_ready() {   # tasks...
  local last="" still=0 s
  while :; do
    s=$(coverage "$@")
    case "$s" in "motion "*) ;; *) log "coverage error: $s"; sleep 600; continue ;; esac
    read -r _ mo _ v9 <<< "$s"
    [ "${mo%/*}" = "${mo#*/}" ] && [ "${v9%/*}" = "${v9#*/}" ] && { log "ready $*: $s"; return; }
    # the stall timer only runs once motion workers are gone or coverage >= 97% (a group whose motion is queued
    # behind the other group must not fall back to the v7 pck check)
    if [ "$s" = "$last" ] && { ! pgrep -f "[m]otion_v8_track.py" > /dev/null || [ $((100 * ${mo%/*})) -ge $((97 * ${mo#*/})) ]; }; then
      still=$((still + 1)); else still=0; fi
    last=$s
    [ $still -ge 6 ] && { log "no coverage progress for 60 min ($s); continuing with $*"; return; }
    sleep 600
  done
}

eval_lines() {   # task arm seed -> DDPM-100 clean + background chunk lines
  for st in mw_eval_clean mw_eval_background; do
    for c in 0 10 20 30 40; do
      echo "WAIT_INPUTS=1 CHUNK=$c:$((c + 10)) LOG_SUFFIX=_ddpm bash $P/eval_dp.sh $1 $2 $3 $st 50"
    done
  done
}

ckpt_done() {   # task arm seed
  local run=$W/dp_runs/$1-$2-50-seed$3
  [ -f $run/run.json ] || return 1
  local ep; ep=$($DPY -c "import json; print(json.load(open('$run/run.json'))['epochs'])" 2>/dev/null) || return 1
  [ -f $run/checkpoints/$1-$2-50-$3/$ep.ckpt ]
}

group() {   # g tasks...
  local g=$1; shift
  local tasks="$*"
  [ -e $M/$g.select ] || {
    wait_ready $tasks
    nice -n 15 $PY $P/merge_v10_scores.py --workers 8 >> $W/logs/chain_v10.log 2>&1
    nice -n 15 $PY scripts/dataset/pick_attempts.py --root $W --manifest $W/manifest.jsonl --runs h3_sv_turbo \
      --rule v10 --extra-score-dir $W/scores_v10 --out $W/gate_v10_$g.jsonl >> $W/logs/chain_v10.log 2>&1 || {
      log "$g gate failed"; return 1; }
    nice -n 15 $PY $P/select_renders.py --tasks $tasks --tag v10 --gate0 $W/gate_v10_$g.jsonl \
      --gate1 $W/gate_v10_s1.jsonl >> $W/logs/chain_v10.log 2>&1 || { log "$g select failed"; return 1; }
    touch $M/$g.select; log "$g selected (gate v10)"
  }
  local arms="mwv mwu mwr" scale="" t a s
  for t in $tasks; do for a in mwvr mwur; do [ -f $W/arms/$t/renders_$a.v10.json ] && arms="$arms $a"; done; done
  arms=$(echo $arms | tr ' ' '\n' | awk '!x[$0]++' | tr '\n' ' ')
  [ "$g" = g1 ] && scale="mwk1 mwk3 mwk6"
  local DJ=$W/jobs/data_v10_$g.txt TJ=$W/jobs/train_v10_$g.txt
  [ -e $M/$g.jobs ] || {
    : > $DJ.tmp; : > $TJ.tmp
    for a in $arms $scale; do for t in $tasks; do
      [ -f $W/arms/$t/renders_$a.v10.json ] || continue
      echo "cd $R && PYTHONPATH=$R/src $DPY $P/assemble_arm.py --task $t --arm $a --tag v10 && $DPY $P/to_dp_zarr.py --task $t --arm $a" >> $DJ.tmp
      for s in 0 1 2; do echo "bash $P/train_dp.sh $t $a $s" >> $TJ.tmp; done
    done; done
    mv $DJ.tmp $DJ; mv $TJ.tmp $TJ; touch $M/$g.jobs
  }
  data_train $g $DJ $TJ "${TRAIN_GPUS:-0:3 1:3 2:1 3:1 4:1 5:1 6:1 7:1}"
  queue_evals $TJ train_v10_$g "$scale"
  log "$g all evals queued"
}

data_train() {   # name data_list train_list "gpu:k ..."
  [ -e $M/$1.data ] || { CPU=4 bash $P/queue_worker.sh $2 > $W/logs/chain_v10_data_$1.out 2>&1; touch $M/$1.data
                         log "$1 data done: $(ls $W/_claims/$(basename $2 .txt)/*/done 2>/dev/null | wc -l)/$(grep -c . $2)"; }
  [ -e $M/$1.train ] || {
    for spec in $4; do
      GPUS=${spec%:*} setsid nohup bash $P/queue_worker.sh $3 ${spec#*:} > /dev/null 2>&1 < /dev/null &
      echo "$H chain_v10 train $1 gpu${spec%:*} x${spec#*:} pgid $! $(date -u +%FT%TZ)" >> $W/logs/pids.txt
    done
    touch $M/$1.train; log "$1 training launched ($(grep -c . $3) runs)"
  }
}

queue_evals() {   # train_list list_name "scale arms": eval lines as checkpoints land (main arms -> eval_mw_ddpm,
  local left=1 ev t a s                   # scaling / src100 -> eval_scale_ddpm)
  while [ $left -gt 0 ]; do
    left=0
    while read -r _ _ t a s; do
      [ -e $M/ev.$t.$a.$s ] && continue
      if ckpt_done $t $a $s; then
        case " $3 " in *" $a "*) ev=$W/jobs/eval_scale_ddpm.txt ;; *) ev=$W/jobs/eval_mw_ddpm.txt ;; esac
        eval_lines $t $a $s >> $ev; touch $M/ev.$t.$a.$s; log "eval queued $t $a s$s"
      elif [ -e $W/_claims/$2/$(printf '%s' "bash $P/train_dp.sh $t $a $s" | md5sum | cut -c1-16)/failed ]; then
        log "train failed $t $a s$s"; touch $M/ev.$t.$a.$s
      else left=$((left + 1)); fi
    done < $1
    [ $left -gt 0 ] && sleep 600
  done
}

src100() {   # 100 clean demos (collect_src100.sh) on the scaling tasks -> data, train (cards 0/1), DDPM evals
  local t DJ=$W/jobs/data_src100.txt TJ=$W/jobs/train_src100.txt
  for t in click_bell beat_block_hammer; do
    until [ "$(ls $W/src100_collect/$t/mw_src100_clean/data 2>/dev/null | wc -l)" -ge 100 ]; do sleep 900; done
  done
  log "src100 collected"
  [ -e $M/src100.jobs ] || {
    : > $DJ.tmp; : > $TJ.tmp
    for t in click_bell beat_block_hammer; do
      echo "cd $R && PYTHONPATH=$R/src $DPY $P/assemble_arm.py --task $t --arm src100 && $DPY $P/to_dp_zarr.py --task $t --arm src100" >> $DJ.tmp
      for s in 0 1 2; do echo "bash $P/train_dp.sh $t src100 $s" >> $TJ.tmp; done
    done
    mv $DJ.tmp $DJ; mv $TJ.tmp $TJ; touch $M/src100.jobs
  }
  data_train src100 $DJ $TJ "0:1 1:1"
  queue_evals $TJ train_src100 "src100"
  log "src100 all evals queued"
}

log "chain start pid $$"
group g1 click_bell beat_block_hammer &
src100 &
group g2 lift_pot pick_dual_bottles &
wait
log "chain done"
