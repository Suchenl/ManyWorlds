#!/usr/bin/env bash
# Watchdog v4 for mw_eval_policy.py evals.
# Root cause (confirmed 2026-10-16): SAPIEN take_picture -> svulkan2 RT render hits
# Vulkan ErrorDeviceLost on specific seed-determined scene configs (driver 570.124.06,
# A800). OIDN denoiser masks it as an infinite OIDN CUDA wait -> log stops growing.
# Wedges are deterministic per seed, so retrying the same chunk never succeeds;
# mw_split_wedged.py re-queues sub-chunks instead. v4 = fast detection only:
#   kill when etime > 480s AND log stale > 1800s (raised 2026-10-19 evening: GPU
#   contention makes steps stream at ~1/600s; 360s caused kill->retry churn and
#   false EXCLUDEs. True wedges (no progress ever) still caught in <=30min).
while true; do
  for p in $(timeout 20 pgrep -f mw_eval_policy.py); do
    et=$(timeout 10 ps -o etimes= -p "$p" 2>/dev/null) || continue
    [ -n "$et" ] && [ "$et" -gt 480 ] || continue
    E="/proc/$p/environ"; [ -r "$E" ] || continue
    W=$(timeout 5 tr '\0' '\n' <"$E" | sed -n 's/^MW_POL=//p' | head -1)
    S=$(timeout 5 tr '\0' '\n' <"$E" | sed -n 's/^LOG_SUFFIX=//p' | head -1)
    A=$(timeout 5 tr '\0' ' ' <"/proc/$p/cmdline")
    T=$(echo "$A" | sed -n 's/.*--task_name \([^ ]*\).*/\1/p')
    CF=$(echo "$A" | sed -n 's/.*--task_config \([^ ]*\).*/\1/p')
    CK=$(echo "$A" | sed -n 's/.*--ckpt_setting \([^ ]*\).*/\1/p')
    [ -n "$W" ] && [ -n "$S" ] && [ -n "$T" ] && [ -n "$CF" ] && [ -n "$CK" ] || continue
    # env LOG_SUFFIX already carries the .c<a>-<b> prefix and _r<n> retry suffix
    # (eval_dp.sh reassigns the exported variable before exec'ing python)
    LOG="$W/eval_logs/$T/$CK/$CF$S.log"
    mt=$(timeout 15 stat -c %Y "$LOG" 2>/dev/null) || continue
    now=$(date +%s); age=$((now - mt))
    if [ "$age" -gt 1800 ]; then
      echo "$(date -Is) kill pid=$p etime=${et}s log_stale=${age}s $LOG" >> /tmp/mw_eval_watchdog.log
      kill -9 "$p"
    fi
  done
  sleep 120
done