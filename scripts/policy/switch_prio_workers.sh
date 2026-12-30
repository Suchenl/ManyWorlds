#!/usr/bin/env bash
# Replace this node's W/patch/prio_worker.sh eval workers (the 2026-10-12 quota copy) by the repo prio_worker.sh at
# chunk boundaries: touch <W>/_claims/PRIO2_STOP (each patch worker exits after its current job), start a repo worker
# with the same GPU / EVAL_THREADS / job lists as each one exits, and once all have exited rename the stop file to
# PRIO2_STOP.drained-<time> so patch workers started later (chain_v11.sh after training) run again.
#   tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/policy/switch_prio_workers.sh > /dev/null 2>&1 &'
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
H=$(hostname -I | awk '{print $1}')
L=$W/logs/switch_prio_$H.log
log() { echo "$(date -Is) $*" >> $L; }
declare -A GPU THR ARGS
for p in $(pgrep -f 'patch/[p]rio_worker.sh'); do
  env=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null) || continue
  GPU[$p]=$(sed -n 's/^GPU=//p' <<< "$env")
  THR[$p]=$(sed -n 's/^EVAL_THREADS=//p' <<< "$env")
  ARGS[$p]=$(tr '\0' ' ' < /proc/$p/cmdline | sed 's|^bash [^ ]*prio_worker.sh ||')
done
[ ${#GPU[@]} -gt 0 ] || { log "no patch workers"; exit 0; }
log "switching ${#GPU[@]} patch workers: $(for p in "${!GPU[@]}"; do printf 'gpu%s ' "${GPU[$p]}"; done)"
touch $W/_claims/PRIO2_STOP
while [ ${#GPU[@]} -gt 0 ]; do
  for p in "${!GPU[@]}"; do
    kill -0 $p 2>/dev/null && continue
    GPU=${GPU[$p]} EVAL_THREADS=${THR[$p]:-2} setsid bash $R/scripts/policy/prio_worker.sh ${ARGS[$p]} \
      < /dev/null > /dev/null 2>&1 &
    echo "$H prio3_worker gpu${GPU[$p]} pid $! (replaces patch worker $p) $(date -u +%FT%TZ)" >> $W/logs/pids.txt
    log "patch worker $p (gpu${GPU[$p]}) exited -> repo worker $!"
    unset "GPU[$p]" "THR[$p]" "ARGS[$p]"
  done
  sleep 30
done
mv -n $W/_claims/PRIO2_STOP $W/_claims/PRIO2_STOP.drained-$(date -u +%Y%m%dT%H%M%S)
log "all patch workers replaced; PRIO2_STOP renamed"
