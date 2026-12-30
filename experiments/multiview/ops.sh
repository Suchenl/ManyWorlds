#!/usr/bin/env bash
# Ad-hoc remote ops executed once (per content hash) by an H3 serve worker; see run_ops() in run_h3.py.
# 09-29 b: diagnose + (re)launch the node-8 finalizer (the dev shell tool is down).
echo "host $(hostname) $(date)"
which setsid nohup
pgrep -af finalize_nv8 || echo "no finalizer running"
bash -n experiments/multiview/finalize_nv8.sh && echo "syntax ok"
if ! pgrep -f "bash experiments/multiview/finalize_nv8.sh" > /dev/null; then
  nohup setsid bash experiments/multiview/finalize_nv8.sh > outputs/multiview/logs/finalize_nv8.boot.log 2>&1 < /dev/null &
  sleep 5
  pgrep -af finalize_nv8
fi
exit 0
