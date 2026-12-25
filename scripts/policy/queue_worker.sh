#!/usr/bin/env bash
# Shared job queue over a job list (scripts/policy/make_jobs.py): one worker per idle GPU (< 2 GB used) of this node,
# atomic mkdir claims in <W_POL>/_claims/<list>/<line md5>/ (done / failed markers inside), nothing is removed.
#   tgpu --ip <ip> bash -lc 'bash <repo>/scripts/policy/queue_worker.sh <W_POL>/jobs/train.txt [workers_per_gpu]'
# CPU lists: CPU=<n> runs n workers without a GPU. Stop: touch <W_POL>/_claims/<list>/STOP (workers finish their job).
# Failed jobs (non-zero exit) stay claimed with a "failed" marker; RETRY_FAILED=1 re-runs them.
# Placement / retry (GPU lists; used for training so that a crowded card cannot kill a run silently):
#   MIN_FREE_MB=<m>  before every attempt wait until the card has >= m MB free (logged in <claim>/placement)
#   MAX_RETRY=<n>    re-run a failed job up to n times on the same worker (MW_RETRY=<i> in its environment, logs
#                    <key>.r<i>.log, one line per failure in <claim>/fail_log); "failed" only after the last attempt
set -u
JOBS=$1 K=${2:-1}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
NAME=$(basename "$JOBS" .txt)
CL=$W/_claims/$NAME
L=$W/logs/queue_$NAME
mkdir -p "$CL" "$L"
H=$(hostname -I | awk '{print $1}')
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
place() {   # $1 = gpu, $2 = claim dir: block until MIN_FREE_MB is free on the card
  [ -z "${MIN_FREE_MB:-}" ] && return 0
  local f
  while f=$(free_mb "$1"); [ "${f:-0}" -lt "$MIN_FREE_MB" ]; do
    echo "$(date -Is) gpu$1 free ${f}MB < ${MIN_FREE_MB}MB, waiting" >> "$2/placement"; sleep 120
  done
  echo "$(date -Is) gpu$1 free ${f}MB >= ${MIN_FREE_MB}MB, start" >> "$2/placement"
}
worker() {   # $1 = gpu id or "cpu"
  local g=$1 line key d i rc
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    [ -e "$CL/STOP" ] && break
    key=$(printf '%s' "$line" | md5sum | cut -c1-16)
    d=$CL/$key
    if ! mkdir "$d" 2>/dev/null; then
      [ -n "${RETRY_FAILED:-}" ] && [ -e "$d/failed" ] && [ ! -e "$d/done" ] && mkdir "$d/retry_${H}_$$_$g" 2>/dev/null || continue
    fi
    echo "$H gpu=$g pid=$$ $(date -Is)" > "$d/owner_$(date +%s)"
    printf '%s\n' "$line" > "$d/cmd"
    for ((i = 0; i <= ${MAX_RETRY:-0}; i++)); do
      lg=$L/$key.log; [ $i -gt 0 ] && lg=$L/$key.r$i.log
      if [ "$g" = cpu ]; then
        nice -n 15 bash -c "$line" > "$lg" 2>&1
      else
        place "$g" "$d"
        if [ $i -gt 0 ]; then
          GPU=$g CUDA_VISIBLE_DEVICES=$g MW_RETRY=$i nice -n 15 bash -c "$line" > "$lg" 2>&1
        else
          GPU=$g CUDA_VISIBLE_DEVICES=$g nice -n 15 bash -c "$line" > "$lg" 2>&1
        fi
      fi
      rc=$?
      [ $rc = 0 ] && break
      echo "$(date -Is) $H gpu=$g rc=$rc attempt=$i log=$lg" >> "$d/fail_log"
      [ $i -lt ${MAX_RETRY:-0} ] && sleep 120
    done
    if [ $rc = 0 ]; then date -Is > "$d/done"; else date -Is > "$d/failed"; fi
  done < "$JOBS"
}
if [ -n "${CPU:-}" ]; then
  for ((j = 0; j < CPU; j++)); do worker cpu & echo "$H queue $NAME cpu worker $j pid $!" | tee -a $W/logs/pids.txt; done
else
  for g in ${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}')}; do
    for ((j = 0; j < K; j++)); do worker $g & echo "$H queue $NAME gpu$g worker $j pid $!" | tee -a $W/logs/pids.txt; done
  done
fi
wait
