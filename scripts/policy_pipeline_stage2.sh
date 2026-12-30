#!/usr/bin/env bash
# Todo-07 stage 2 (idempotent; safe to re-run after an interruption):
# wait for generation -> score -> matched mapping -> HDF5 injection -> train synthetic
# conditions -> evaluate -> collect. Each finished step leaves a marker in $P/stage2_markers.
# Scoring, training and rollouts run on gpu-cluster so the B200 H3 servers keep serving.
set -uo pipefail
REPO=${MANYWORLDS_REPO}
cd "$REPO"
PY=python
P=$REPO/_validation_exps/20260924-policy-usefulness
RUNS=$P/generation_runs_480
VLM=http://127.0.0.1:8000/v1
TG=${MANYWORLDS_CLUSTER_TOOLS}/tgpu
# tgpu takes --ip only; the k-th gpu-cluster node currently listed in nodes.tsv (1-based)
nvip() { awk -F '\t' '$1 == "gpu-cluster" {print $2}' ${MANYWORLDS_CLUSTER_TOOLS}/nodes.tsv | sed -n "${1}p"; }
M=$P/stage2_markers
mkdir -p "$M" "$P/training_logs" "$P/eval_logs"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
done_() { [ -f "$M/$1" ]; }
mark() { touch "$M/$1"; }

ngen() { ls "$RUNS"/h3/*/direct/seed_000007/generated.json 2>/dev/null | wc -l; }
nscored() { ls "$RUNS"/h3/*/*/*/scores.json 2>/dev/null | wc -l; }

# Proceed at 300, or at >=294 once nothing new has finished for 3 h (persistently failing tail).
log "waiting for generation (300 runs)"
last=$(ngen); since=$(date +%s)
while :; do
  n=$(ngen)
  [ "$n" -ge 300 ] && break
  if [ "$n" -gt "$last" ]; then last=$n; since=$(date +%s); fi
  if [ "$n" -ge 294 ] && [ $(( $(date +%s) - since )) -ge 10800 ]; then log "proceeding with $n/300 generated"; break; fi
  sleep 120
done

if ! done_ scored; then
  # Detached on the nodes (nohup) so an SSH drop cannot kill the scorers; progress is polled here.
  log "scoring on nv5000pro nodes 2+3"
  timeout 120 $TG --ip "$(nvip 2)" bash -lc "cd $REPO && SHARD_OFFSET=0 TOTAL_SHARDS=16 setsid nohup bash scripts/score_sharded.sh $RUNS $VLM '0 1 2 3 4 5 6 7' --max-frames 124 > $P/stage2_markers/score_n2.log 2>&1 < /dev/null & disown"
  timeout 120 $TG --ip "$(nvip 3)" bash -lc "cd $REPO && SHARD_OFFSET=8 TOTAL_SHARDS=16 setsid nohup bash scripts/score_sharded.sh $RUNS $VLM '0 1 2 3 4 5 6 7' --max-frames 124 > $P/stage2_markers/score_n3.log 2>&1 < /dev/null & disown"
  target=$(ngen)
  until [ "$(nscored)" -ge "$target" ] || { grep -q "^scored" "$P/stage2_markers/score_n2.log" 2>/dev/null && grep -q "^scored" "$P/stage2_markers/score_n3.log" 2>/dev/null; }; do sleep 120; done
  log "scored $(nscored)/$target runs"
  mark scored
fi

if ! done_ mapped; then
  $PY scripts/build_policy_mapping.py --run-root "$RUNS" --sources "$P/ledgers/mg_sources_first100.jsonl" \
    --first-per-task 100 --out-dir "$P/dataset" && mark mapped || exit 1
  cat "$P/dataset/mapping_summary.json"
fi

for task in PnPCounterToSink PnPCounterToCab OpenSingleDoor; do
  done_ "injected_$task" && continue
  log "injecting $task"
  $PY scripts/inject_singleview_generated_hdf5.py --mapping-jsonl "$P/dataset/mapping/$task.jsonl" \
    --out-dir "$REPO/outputs/policy_injected/$task" --camera robot0_agentview_left_image \
    --suffix _generated_action_preserving --filter-key matched_100 > "$P/dataset/injection_$task.log" 2>&1 \
    && { cp "$REPO/outputs/policy_injected/$task/injection_audit.json" "$P/dataset/injection_audit_$task.json"; mark "injected_$task"; } \
    || { log "injection failed for $task (see $P/dataset/injection_$task.log)"; exit 1; }
done

L=$P/training_logs
g=0
for c in ours anchordream mimicgen_oracle; do for s in 123 456; do
  name=${c}_seed$s
  if ! done_ "train_started_$name"; then
    log "training $name on nv5000pro node 4 gpu $g"
    timeout 300 $TG --ip "$(nvip 4)" bash -lc "cd $REPO && bash scripts/policy_train.sh $P/train_configs/$name.json $g $L/$name.log" \
      && mark "train_started_$name"
  fi
  g=$((g + 1))
done; done

log "waiting for checkpoints"
for c in ours anchordream mimicgen_oracle; do for s in 123 456; do
  until ls "$REPO"/outputs/policy_train_pilot/${c}_seed$s/*/*/models/model_epoch_48.pth >/dev/null 2>&1; do sleep 300; done
done; done

$PY scripts/policy_pilot.py eval-configs --train-configs "$P/train_configs" --train-root "$REPO/outputs/policy_train_pilot" \
  --eval-root "$REPO/outputs/policy_eval_pilot" --out-dir "$P/eval_configs" --epoch 48 --episodes 50
i=0
for c in "$P"/eval_configs/{ours,anchordream,mimicgen_oracle}_seed*.json; do
  name=$(basename "$c" .json)
  node=$((5 + i % 2))
  if ! done_ "eval_started_$name"; then
    timeout 300 $TG --ip "$(nvip $node)" bash -lc "cd $REPO && bash scripts/policy_train.sh $c $((i % 8)) $P/eval_logs/$name.log --eval_only" \
      && mark "eval_started_$name"
  fi
  i=$((i + 1))
done

log "waiting for all evaluations"
until [ "$(grep -l '"Success_Rate"' "$REPO"/outputs/policy_eval_pilot/*/*/*/logs/log.txt 2>/dev/null | wc -l)" -ge 24 ]; do sleep 600; done
$PY scripts/policy_pilot.py collect --eval-root "$REPO/outputs/policy_eval_pilot" --out-dir "$P" && mark collected
log "stage 2 complete"
