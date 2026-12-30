#!/usr/bin/env bash
# Gate v11 inputs for the retry run ($RUN = h3_sv_turbo_s1, units of <W>/retry_s1.jsonl) on one 8-card node, the same
# stack as round 0; then the marker <W>/chain_v11/retry_scored lets chain_v11.sh gate round 0 + retry together.
#   tgpu --ip <ip> bash -lc 'JUDGE=http://<host>:18861/v1 setsid nohup bash <repo>/scripts/policy/score_retry.sh > /dev/null 2>&1 &'
# JUDGE: Qwen3.8-27B (ubench-judge) for the ghost p_arm and the start-state p_leak. Cards: GPUS (default: idle ones).
#   1. wait until every retry unit is generated (render_pipeline.sh gen, any node)
#   2. prod score.sh (view, exposure, Qwen3-VL-32B edit check on the last card, W1 sam2-only = --skip-tracker on the rest:
#      two tracker shards per 80 GB card OOM)
#   3. motion v8 keys (motion_v8_track.py, one worker per card; extra nodes may join the same queue with
#      render_pipeline.sh motion) + metrics_v9 temporal keys (2 workers on the first card), ghost p_arm, p_leak
#   4. merge_v10_scores.py --run $RUN; W1 tracker pass for the units whose motion check falls back to pck
# Log <W>/logs/score_retry.log.
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
E=${MANYWORLDS_HOME}/miniconda3/envs
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=$E/F3GS/bin/python
P=$R/scripts/policy
RUN=${RUN:-h3_sv_turbo_s1}
MAN=${MAN:-$W/retry_s1.jsonl}
JUDGE=${JUDGE:?Qwen3.8-27B judge URL}
H=$(hostname -I | awk '{print $1}')
cd $R
export PYTHONDONTWRITEBYTECODE=1 no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
log() { echo "$(date -Is) $H $*" >> $W/logs/score_retry.log; }
blocked() { log "BLOCKED $*"; exit 1; }
idle_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}' | tr '\n' ' '; }
read -ra G <<< "${GPUS:-$(idle_gpus)}"
[ ${#G[@]} -ge 2 ] || blocked "need >= 2 idle cards, have '${G[*]}'"
units() { $PY -c "
import json
for r in map(json.loads, open('$MAN')): print(f\"{r['source_id']}__{r['request_id']}\")"; }
count() { local d=$1 f=$2 n=0 u; for u in $(units); do [ -e $W/$d/$u$f ] && n=$((n + 1)); done; echo $n; }
N=$(units | wc -l)
log "start: $N units of $RUN, cards ${G[*]}, judge $JUDGE"

last=-1; still=0
while g=$(count generations/$RUN /canonical.json); [ "$g" -lt "$N" ]; do
  [ "$g" = "$last" ] && still=$((still + 1)) || still=0; last=$g
  [ $still -ge 18 ] && blocked "generation stalled at $g/$N for 3 h"
  sleep 600
done
log "generated $N/$N"

VLG=${G[-1]}; W1G=("${G[@]:0:${#G[@]}-1}")
while [ ${#W1G[@]} -lt 6 ]; do W1G+=("${W1G[@]}"); done
W=$W M=$RUN W1_FLAGS="--gate-only --skip-tracker" W1_GPUS="${W1G[*]:0:6}" VL_GPU=$VLG bash scripts/dataset/prod/score.sh \
  >> $W/logs/score_retry.log 2>&1
log "score.sh done: score files $(count scores/$RUN .json)/$N"

PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
$PY - $W $RUN $MAN <<'EOF'
import json, sys, collections
W, run, man = sys.argv[1:]
by = collections.OrderedDict()
for r in map(json.loads, open(man)):
    by.setdefault(r["source_id"], []).append(f"{r['source_id']}__{r['request_id']}")
open(f"{W}/metrics_v9/v9_jobs_{run}.jsonl", "w").write("".join(json.dumps(
    {"gid": f"rt_{run}_{s}", "root": W, "units": [{"set": "rt", "model": run, "unit": u, "variants": ["gen"]} for u in us]})
    + "\n" for s, us in by.items()))
EOF
for k in a b; do
  CUDA_VISIBLE_DEVICES=${G[0]} TORCH_HOME=$W/../metrics_v9/torch_home PYTHONPATH=src:$W/../metrics_v9/pylib OMP_NUM_THREADS=2 \
    nice -n 15 $PY scripts/metrics_v9_score.py --jobs $W/metrics_v9/v9_jobs_$RUN.jsonl --out $W/metrics_v9 --backend torch \
    --claims-tag $RUN --gpu-label mv9$RUN$k > $W/logs/score_retry_v9_${H}_$k.log 2>&1 &
done
# newsrc_ghost.py rebuilds ghost_vlm_rt.jsonl from the per-run ghost_vlm_h3_*.jsonl files; round 0 lives only in
# ghost_vlm_rt.jsonl (jobs/ghost_rt.py), so it gets its per-run file first
[ -e $W/ghost/ghost_vlm_h3_sv_turbo.jsonl ] || cp $W/ghost/ghost_vlm_rt.jsonl $W/ghost/ghost_vlm_h3_sv_turbo.jsonl
cp -n $W/ghost/ghost_vlm_rt.jsonl $W/ghost/ghost_vlm_rt.r0.jsonl
( MW_POL=$W $PY scripts/dataset/newsrc_ghost.py --urls $JUDGE --runs $RUN > $W/logs/score_retry_ghost.log 2>&1
  $PY $P/policy_leak.py --urls $JUDGE --runs $RUN > $W/logs/score_retry_leak.log 2>&1 ) &
GL=$!
for round in 1 2 3; do
  PYTHONPATH=$R/src $PY $P/policy_motion.py queue build --root $W >> $W/logs/score_retry.log 2>&1
  for g in "${G[@]}"; do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP nice -n 15 $PY scripts/dataset/motion_v8_track.py --root $W \
      --claims-tag ${RUN}_$round > $W/logs/score_retry_motion_${H}_g${g}_$round.out 2>&1 &
  done
  wait $(jobs -p | grep -v "^$GL$") 2>/dev/null
  m=$(count motion_v8/$RUN .json)
  log "motion round $round: $m/$N"
  [ "$m" = "$N" ] && break
done
wait
v9=$(count metrics_v9/rt/$RUN /gen.json); m=$(count motion_v8/$RUN .json)
gh=$(grep -c "\"run\": \"$RUN\"" $W/ghost/ghost_vlm_rt.jsonl); lk=$(cat $W/leak/leak_$RUN.s*.jsonl 2>/dev/null | wc -l)
log "inputs: motion $m v9 $v9 ghost $gh leak $lk (of $N)"
[ "$m" = "$N" ] && [ "$v9" = "$N" ] && [ "$gh" -ge "$N" ] && [ "$lk" -ge "$N" ] || blocked "retry inputs incomplete"

$PY $P/merge_v10_scores.py --run $RUN --workers 8 >> $W/logs/score_retry.log 2>&1 || blocked "merge_v10_scores --run $RUN"
PYTHONPATH=$R/src $PY scripts/dataset/pick_attempts.py --root $W --manifest $MAN --runs $RUN --rule v11 --leak-dir $W/leak \
  --extra-score-dir $W/scores_v10 --out $W/tmp/gate_$RUN.jsonl >> $W/logs/score_retry.log 2>&1 || blocked "pick_attempts $RUN"
$PY -c "
import json
for r in map(json.loads, open('$W/tmp/gate_$RUN.jsonl')):
    if 'pending_v7_tracker' in (r.get('pending') or []): print(r['unit'])" > $W/tmp/w1_tracker_units_$RUN.txt
if [ -s $W/tmp/w1_tracker_units_$RUN.txt ]; then
  log "tracker pass for $(wc -l < $W/tmp/w1_tracker_units_$RUN.txt) pck-fallback units"
  RUN=$RUN UNITS=$W/tmp/w1_tracker_units_$RUN.txt TAG=retry_trk GPUS="${G[*]}" PER_GPU=1 W1_EXTRA=--overwrite \
    bash $P/rescore_w1.sh >> $W/logs/score_retry.log 2>&1 || blocked "tracker pass"
fi
log "retry gate alone (before the tracker pass): $(grep 'accepted;' $W/logs/score_retry.log | tail -1)"
mkdir -p $W/chain_v11 && touch $W/chain_v11/retry_scored
log "done: $W/chain_v11/retry_scored"
