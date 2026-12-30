#!/usr/bin/env bash
# One GPU worker over several job lists in priority order (same claims as queue_worker.sh: <W_POL>/_claims/<list>/
# <line md5>/ with done / failed markers). After every job it rescans from the first list, so lines appended to a
# higher-priority list run next. A failed job is re-run up to MAX_RETRY times with MW_RETRY=<n> (eval_dp.sh logs
# *_r<n>.log); one that failed because its log exists is not retried. Idle: rescan every 5 min. Stop: touch
# <W_POL>/_claims/PRIO3_STOP (after the job; PRIO_STOP / PRIO2_STOP: older copies); skip one list:
# touch <W_POL>/_claims/<list>/PSTOP.
#   GPU=<g> bash prio_worker.sh <W_POL>/jobs/a.txt <W_POL>/jobs/b.txt ...
set -u
export PYTHONDONTWRITEBYTECODE=1
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
H=$(hostname -I | awk '{print $1}')
g=$GPU
nfail() { local d=$1 n=0; [ -e "$d/failed" ] && n=1; [ -e "$d/fail_log" ] && n=$(wc -l < "$d/fail_log"); echo $n; }
claim() {   # $1 = list name, $2 = line; prints the retry number ("0" = first run) when claimed
  local CL=$W/_claims/$1 key d n
  key=$(printf '%s' "$2" | md5sum | cut -c1-16); d=$CL/$key
  if mkdir "$d" 2>/dev/null; then echo "0 $d"; return 0; fi
  [ -e "$d/done" ] || [ ! -e "$d/failed" ] && return 1
  grep -qs "exists; set LOG_SUFFIX" "$W/logs/queue_$1/$key.log" "$W/logs/queue_$1/$key.r"*.log && return 1
  n=$(nfail "$d")
  [ "$n" -le "${MAX_RETRY:-2}" ] && mkdir "$d/retry_$n" 2>/dev/null && { echo "$n $d"; return 0; }
  return 1
}
while [ ! -e "$W/_claims/PRIO3_STOP" ]; do
  ran=0
  for J in "$@"; do
    [ -f "$J" ] || continue
    N=$(basename "$J" .txt); mkdir -p "$W/_claims/$N" "$W/logs/queue_$N"
    [ -e "$W/_claims/$N/PSTOP" ] && continue   # (queue_worker's STOP file does not stop this worker)
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      c=$(claim "$N" "$line") || continue
      n=${c%% *}; d=${c#* }; key=$(basename "$d")
      echo "$H gpu=$g pid=$$ retry=$n $(date -Is)" > "$d/owner_$(date +%s)"
      printf '%s\n' "$line" > "$d/cmd"
      lg=$W/logs/queue_$N/$key.log; [ "$n" -gt 0 ] && lg=$W/logs/queue_$N/$key.r$n.log
      if [ "$n" -gt 0 ]; then
        GPU=$g CUDA_VISIBLE_DEVICES=$g MW_RETRY=$n nice -n 15 bash -c "$line" > "$lg" 2>&1
      else
        GPU=$g CUDA_VISIBLE_DEVICES=$g nice -n 15 bash -c "$line" > "$lg" 2>&1
      fi
      rc=$?
      if [ $rc = 0 ]; then date -Is > "$d/done"; else date -Is > "$d/failed"; echo "$(date -Is) rc=$rc retry=$n" >> "$d/fail_log"; fi
      ran=1; break
    done < "$J"
    [ $ran = 1 ] && break
  done
  [ $ran = 0 ] && sleep 300
done
