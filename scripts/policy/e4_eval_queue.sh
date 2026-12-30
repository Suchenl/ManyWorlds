#!/usr/bin/env bash
# E4 eval queueing (dev machine, detached): wait for the training chain's train_done marker, then append
# DDIM-10 eval rows for the finished mwu_e4 runs to the frontier pool. Pool write protocol (exclusive):
# pkill frontier_manager -> append -> restart manager. Run:
#   setsid nohup bash <repo>/scripts/policy/e4_eval_queue.sh > <repo>/ddim10_eval_monitor/e4_eval_queue.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
W=${MANYWORLDS_OUTPUT}/policy_rt
FM=${MANYWORLDS_OUTPUT}/policy_rt_fm
P=$R/scripts/policy
MON=$R/ddim10_eval_monitor
POOL=$FM/jobs/frontier_eval.txt
PROG=$MON/e4_progress.log
TASKS="click_bell beat_block_hammer lift_pot pick_dual_bottles"
SETTINGS="mw_eval_clean mw_eval_light mw_eval_randomized"
log() { echo "$(date -u +%FT%TZ) $*"; }
prog() { echo "$(date -u +%FT%TZ) e4: $*" >> $PROG; }

# wait for the remote training chain to finish (background job; max 24h)
t0=$(date +%s)
while [ ! -e $W/e4_chain/train_done ]; do
  [ $(( $(date +%s) - t0 )) -gt $(( 24 * 3600 )) ] && { prog "BLOCKED eval queue: train_done missing after 24h"; exit 2; }
  sleep 900
done

# resolve which runs finished (rc=0) and which failed
done_runs=""; failed_runs=""
for t in $TASKS; do for s in 0 1 2; do
  run=$W/dp_runs/$t-mwu_e4-50-seed$s
  e=""
  [ -e $run/run.json ] && e=$(python3 -c "import json;print(json.load(open('$run/run.json'))['epochs'])" 2>/dev/null)
  if [ -n "$e" ] && [ -e $run/checkpoints/$t-mwu_e4-50-$s/$e.ckpt ]; then
    done_runs="$done_runs $t:$s"
  else
    failed_runs="$failed_runs $t:$s"
  fi
done; done
prog "训练结束: done=$(echo $done_runs | wc -w)/12 failed:${failed_runs:- none} — 开始排队评测"

[ -n "$failed_runs" ] && prog "PARTIAL: 失败 run 需人工/后续重训并补排队: $failed_runs"

# exclusive pool write: stop manager, append rows, restart manager
pkill -f frontier_manager.py; sleep 3
pgrep -f frontier_manager.py >/dev/null && { prog "BLOCKED: frontier_manager 未能停止，不写池"; exit 3; }
n=0
for dt in $done_runs; do
  t=${dt%%:*}; s=${dt##*:}
  for st in $SETTINGS; do for c in 0 10 20 30 40; do
    echo "CHUNK=$c:$((c + 10)) WAIT_INPUTS=1 LOG_SUFFIX=_ddim10 MW_DDIM_STEPS=10 MW_POL=$W bash $P/eval_dp.sh $t mwu_e4 $s $st 50" >> $POOL
    n=$((n + 1))
  done; done
done
( cd $MON && setsid nohup python3 frontier_manager.py >> frontier_manager.log 2>&1 & )
sleep 2
pgrep -f frontier_manager.py >/dev/null && prog "评测已排队: $n 行写入 frontier 池, manager 已重启" \
  || prog "BLOCKED: manager 重启失败（$n 行已在池中，需手动重启 frontier_manager.py）"
log "e4 eval queueing done ($n rows)"