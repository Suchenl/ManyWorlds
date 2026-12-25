#!/usr/bin/env bash
# New-collection production (docs/new_sources_plan.md) in a separate workspace W laid out like prod
# (sources -> dataset/sources, manifest.jsonl, generations/, scores/, motion_v8/, ghost/, metrics_v9/, leak/), so the
# production scripts run unchanged with W=$W. Run each stage ON a remote node:
#   tgpu --ip <ip> bash -lc 'setsid nohup bash <repo>/scripts/dataset/newsrc_pipeline.sh <stage> > <W>/logs/<stage>_<ip>.out 2>&1 &'
# Only idle cards (< 2 GB used) are taken unless GPUS is set.
#
#   apply                     bench_pseudo_gt.py apply + dataset_sources.py report (production flag per source)
#   requests [ids_file]       assign_requests.py --per-source 18 --profile gen_v2 (planner $PLANNER) over production
#                             sources (or the ids in ids_file) -> $OUT (default $W/manifest.jsonl)
#   gen                       H3-turbo, one worker per idle GPU (RUN / SEED / MANIFEST as prod run_gen.sh)
#   score                     prod score.sh with W=$W on one whole 8-GPU node (W1 keys, view, VL32 edit check)
#   motion                    gate v8 motion keys (motion_v8_queue build + motion_v8_track per idle GPU)
#   v9                        metrics_v9_score.py temporal / structure keys, K workers per idle GPU
#   judge                     Qwen3.8-27B ubench-judge on $JUDGE_GPU (port 18861) for ghost + leak
#   ghost / leak              p_arm (newsrc_ghost.py) / p_leak (policy_leak.py) against $JUDGE
#   release                   newsrc_release.py rolling release manifest (LOOP=1: every SLEEP s)
#   gate                      merge_v10_scores.py + pick_attempts.py --rule v11 -> $W/gate_v11[_<tag>].jsonl
#   retry                     gate rejects at attempt k -> $W/retry_s<k+1>.jsonl, append-only (gen RUN=h3_sv_turbo_s<k> SEED=42+k)
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/newsrc}
DS=$W/dataset
E=${MANYWORLDS_HOME}/miniconda3/envs
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=$E/F3GS/bin/python
L=$W/logs
RUNS=${RUNS:-h3_sv_turbo}
mkdir -p $L $W/tmp
[ -e $W/sources ] || ln -s $DS/sources $W/sources
cd $R
export UNIROBO_DATASET_OUT=$DS UNIROBO_POOL_TAG=dataset_v2 MW_POL=$W PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=$W/tmp
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
H=$(hostname -I | awk '{print $1}')
PP=$R/src:$T/pylib311_timm119:$T/pylib311:$T/sam3-main:$T/cowtracker_src/cowtracker-HEAD:$T/tapnet_src/tapnet-HEAD:$T/pylib_sam2
idle_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}'; }
stage=$1; shift
case $stage in
apply)
  PSEUDO_GT_OUT=$DS/pseudo_gt PSEUDO_GT_SOURCES=$DS/sources PYTHONPATH=$PP $PY scripts/bench_pseudo_gt.py apply \
    --ids-file ${IDS_FILE:-$DS/pseudo_gt_ids.txt}
  PYTHONPATH=$R/src $PY scripts/dataset_sources.py report ;;
requests)
  IDS=${1:-}
  OUT=${OUT:-$W/manifest.jsonl}
  $PY - "$DS" "$IDS" "$W/tmp/req_sources.jsonl" <<'EOF'
import json, sys
ds, ids, out = sys.argv[1:4]
want = set(open(ids).read().split()) if ids else None
skip = {}
try:
    skip = {k: v["skip"] for k, v in json.load(open(ds + "/source_predictor.json"))["sources"].items()}
except FileNotFoundError:
    pass
rows = [json.loads(l) for l in open(ds + "/sources_manifest.jsonl") if l.strip()]
keep = [{"source_id": r["source_id"], "source_json": f"{ds}/sources/{r['source_id']}/source.json"} for r in rows
        if r.get("production") and (want is None or r["source_id"] in want) and not skip.get(r["source_id"])]
open(out, "w").write("".join(json.dumps(k) + "\n" for k in keep))
print(len(keep), "sources")
EOF
  PYTHONPATH=$R/src $PY scripts/dataset/assign_requests.py --sources $W/tmp/req_sources.jsonl --out $OUT \
    --per-source 18 --vlm-ratio 0.3 --profile gen_v2 --planner ${PLANNER:?planner URL} --workers ${WORKERS:-24} ;;
gen)
  DSS=${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2
  FA4=${MANYWORLDS_OUTPUT}/user/envs/fa4_py311
  RUN=${RUN:-h3_sv_turbo}
  export DIFFSYNTH_SKIP_DOWNLOAD=True MODELSCOPE_OFFLINE=1
  export PYTHONPATH="$DSS:$R/src:$FA4:$FA4/nvidia_cutlass_dsl/dsl_packages"
  [ -n "${NO_FA4:-}" ] && export PYTHONPATH="$DSS:$R/src"
  for g in ${GPUS:-$(idle_gpus)}; do
    CUDA_VISIBLE_DEVICES=$g setsid nohup nice -n 10 $E/helios/bin/python scripts/dataset_generate_turbo.py \
      --manifest ${MANIFEST:-$W/manifest.jsonl} --run $RUN ${SEED:+--seed $SEED} ${FOLLOW:+--follow $FOLLOW} --sources-root $W/sources \
      --out-root $W/generations >> $L/gen_${RUN}_${H}_gpu$g.out 2>&1 < /dev/null &
    echo "$H gen $RUN gpu$g pid $! $(date -u +%FT%TZ)" | tee -a $L/pids.txt
    [ -n "${FG:-}" ] && wait $!   # FG=1: block until this (single-GPU) worker exits
  done ;;
score)
  W=$W M=${RUN:-h3_sv_turbo} bash scripts/dataset/prod/score.sh ;;
motion)
  PYTHONPATH=$R/src $PY scripts/policy/policy_motion.py queue build --root $W
  for g in ${GPUS:-$(idle_gpus)}; do
    for ((j = 0; j < ${K:-1}; j++)); do
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup nice -n 10 $PY scripts/dataset/motion_v8_track.py --root $W \
        --claims-tag ${MOTION_TAG:-a} > $L/motion_${H}_g${g}_$j.out 2>&1 < /dev/null &
      echo "$H motion gpu$g pid $! $(date -u +%FT%TZ)" | tee -a $L/pids.txt
    done
  done ;;
v9)
  MV=${MANYWORLDS_OUTPUT}/metrics_v9
  mkdir -p $W/metrics_v9/logs
  $PY - "$W" "$RUNS" <<'EOF'
import json, sys, collections
from pathlib import Path
W, runs = Path(sys.argv[1]), sys.argv[2].split()
by = collections.OrderedDict()
for r in (json.loads(l) for l in open(W / "manifest.jsonl") if l.strip()):
    for run in runs:
        u = f"{r['source_id']}__{r['request_id']}"
        if (W / "generations" / run / u / "canonical.json").exists() and not (W / "metrics_v9/rt" / run / u / "gen.json").exists():
            by.setdefault(r["source_id"] + ":" + run, []).append({"set": "rt", "model": run, "unit": u, "variants": ["gen"]})
(W / "metrics_v9/v9_jobs.jsonl").write_text("".join(json.dumps({"gid": "rt_" + k.replace(":", "_"), "root": str(W), "units": us}) + "\n" for k, us in by.items()))
print(len(by), "v9 job groups")
EOF
  for g in ${GPUS:-$(idle_gpus)}; do
    for ((j = 0; j < ${K:-2}; j++)); do
      CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$MV/torch_home PYTHONPATH=$R/src:$MV/pylib OMP_NUM_THREADS=2 \
        setsid nohup nice -n 10 $PY scripts/metrics_v9_score.py --jobs $W/metrics_v9/v9_jobs.jsonl --out $W/metrics_v9 \
        --backend torch --gpu-label nv9_${H}_g${g}_$j > $L/v9_${H}_g${g}_$j.log 2>&1 < /dev/null &
      echo "$H v9 gpu$g pid $! $(date -u +%FT%TZ)" | tee -a $L/pids.txt
      sleep 5
    done
  done ;;
judge)
  g=${JUDGE_GPU:?}
  CUDA_VISIBLE_DEVICES=$g PATH=$E/vllm-marlin/bin:$PATH setsid nohup $E/vllm-marlin/bin/vllm serve \
    ${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B --served-model-name ubench-judge \
    --host 0.0.0.0 --port ${JUDGE_PORT:-18861} --max-model-len 32768 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 > $L/judge_${H}_g$g.log 2>&1 < /dev/null &
  echo "$H judge gpu$g port ${JUDGE_PORT:-18861} pid $! $(date -u +%FT%TZ)" | tee -a $L/pids.txt ;;
ghost)
  PYTHONPATH=$R/src $PY scripts/dataset/newsrc_ghost.py --urls ${JUDGE:?} --runs $RUNS ;;
leak)
  PYTHONPATH=$R/src $PY scripts/policy/policy_leak.py --urls ${JUDGE:?} --runs $RUNS --nsh ${NSH:-4} ;;
gate)
  for run in $RUNS; do PYTHONPATH=$R/src $PY scripts/policy/merge_v10_scores.py --run $run --workers 8; done
  OUT=${OUT:-$W/gate_v11${TAG:+_$TAG}.jsonl}
  PYTHONPATH=$R/src $PY scripts/dataset/pick_attempts.py --root $W --manifest ${MANIFEST:-$W/manifest.jsonl} \
    --runs $RUNS --rule v11 --extra-score-dir $W/scores_v10 --leak-dir $W/leak --out $OUT ;;
retry)
  # gate rows rejected at attempt k (run k of $RUNS) -> $W/retry_s<k+1>.jsonl, grown append-only across rounds
  $PY - "$W" "${GATE:-$W/gate_v11.jsonl}" "${MANIFEST:-$W/manifest.jsonl}" "${MAX_RETRY:-2}" <<'EOF'
import json, sys
from pathlib import Path
W, gate, man, mx = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = {r["unit_id"]: r for r in (json.loads(l) for l in open(man) if l.strip())}
rej = {}
for g in (json.loads(l) for l in open(gate) if l.strip()):
    if g["status"] == "rejected" and g["attempt"] < mx:
        rej.setdefault(g["attempt"] + 1, []).append(g["unit"])
for k in range(1, mx + 1):
    p = W / f"retry_s{k}.jsonl"
    have = [json.loads(l) for l in open(p)] if p.exists() else []
    seen = {r["unit_id"] for r in have}
    new = [rows[u] for u in rej.get(k, []) if u in rows and u not in seen]
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have + new))
    tmp.replace(p)
    print(f"retry_s{k}: {len(have)} + {len(new)} units")
EOF
  ;;
release)
  # rolling release manifest (release/newsrc_v11, v11 manifest_incl_v3 schema); LOOP=1 every $SLEEP s until $W/STOP
  while :; do
    PYTHONPATH=$R/src nice -n 10 $E/RoboDojo/bin/python scripts/dataset/newsrc_release.py --workers 16
    [ "${LOOP:-0}" = 1 ] && [ ! -e $W/STOP ] || break
    sleep ${SLEEP:-1800}
  done ;;
*)
  echo "unknown stage $stage"; exit 2 ;;
esac
