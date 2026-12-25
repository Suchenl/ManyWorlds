#!/usr/bin/env bash
# Keep the long-running Tier-A jobs alive across agent/session restarts.
# Every job is idempotent (--resume / step markers), so restarting only continues work.
# Run inside tmux:  tmux new -d -s unirobo 'bash scripts/supervise_tierA.sh'
set -uo pipefail
REPO=${MANYWORLDS_REPO}
cd "$REPO"
PY=python
export PYTHONPATH=src
P=_validation_exps/20260924-policy-usefulness
E=_validation_exps/20260924-core-intrinsic
MV=_validation_exps/20260925-camera-multiview-canary
HR=_validation_exps/20260925-hires-input-ablation
LOGS=outputs/supervisor
mkdir -p "$LOGS"
KLING_CASES=$($PY -c "
import json
m=json.load(open('$E/input_manifest.json'))
keep={'scene_lab','light_golden','mat_marble','clutter_kitchenware','robot_red'}
print(' '.join('--case '+c['case_id'] for c in m['cases'] if c['target_id'] in keep))")

count() { ls $1 2>/dev/null | wc -l; }
running() { pgrep -f -- "$1" >/dev/null; }
start() { # name, command...
  local name=$1; shift
  echo "[$(date -u +%FT%TZ)] start $name" >> "$LOGS/supervisor.log"
  setsid nohup "$@" >> "$LOGS/$name.log" 2>&1 < /dev/null &
}

while true; do
  if [ "$(count "$P/generation_runs_480/h3/*/direct/seed_000007/generated.json")" -lt 300 ]; then
    running "generation_manifest_480.json --out-dir $P/generation_runs_480 --backbone h3 --route direct --endpoint-pool outputs/h3_servers --resume$" || \
      start policy_forward $PY -u scripts/run_action_preserving_experiment.py --manifest $P/generation_manifest_480.json \
        --out-dir $P/generation_runs_480 --backbone h3 --route direct --endpoint-pool outputs/h3_servers --resume
    running "pool_new.txt --resume --reverse" || \
      start policy_reverse $PY -u scripts/run_action_preserving_experiment.py --manifest $P/generation_manifest_480.json \
        --out-dir $P/generation_runs_480 --backbone h3 --route direct --endpoint-pool outputs/h3_servers/pool_new.txt --resume --reverse
  fi
  if [ "$(count "$MV/runs/h3/*/*/*/generated.json")" -lt 36 ]; then
    running "run_multiview_canary.py" || \
      start multiview $PY -u scripts/run_multiview_canary.py --spec $MV/spec.json --out-dir $MV --endpoints outputs/h3_servers
  fi
  if [ "$(count "$HR/runs/h3/*/*/*/generated.json")" -lt 120 ]; then
    running "hires-input-ablation/input_manifest.json" || \
      start hires $PY -u scripts/run_action_preserving_experiment.py --manifest $HR/input_manifest.json --out-dir $HR/runs \
        --backbone h3 --endpoint-pool outputs/h3_servers --resume
  fi
  if [ "$(count "$E/runs/kling/*/*/seed_000042/generated.mp4.json")" -lt 60 ]; then
    # shellcheck disable=SC2086
    running "backbone kling --seed 42" || \
      start kling42 $PY -u scripts/run_action_preserving_experiment.py --manifest $E/input_manifest.json --out-dir $E/runs \
        --backbone kling --seed 42 $KLING_CASES --command-workers 3 --resume
  fi
  if [ ! -f "$P/stage2_markers/collected" ]; then
    running "scripts/policy_pipeline_stage2.sh" || start stage2 bash scripts/policy_pipeline_stage2.sh
  fi
  sleep 300
done
