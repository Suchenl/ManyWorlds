#!/usr/bin/env bash
# One-screen status of the policy experiment (light: file counts + tails only; safe on the dev host).
#   bash scripts/policy/status.sh [--gpus]   (--gpus also queries the nodes through tgpu)
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
echo "== sources: $(ls $W/sources 2>/dev/null | wc -l) / 200   per task: $(ls $W/sources | sed 's/rt-aloha-\(.*\)-clean.*/\1/' | sort | uniq -c | tr '\n' ' ')"
echo "   collect failures: $(cat $W/logs/collect_*.jsonl 2>/dev/null | grep -c '"ok": false')"
for run in h3_sv_turbo h3_sv_turbo_s1; do
  [ -d $W/generations/$run ] && echo "== gen $run: $(ls $W/generations/$run | wc -l) dirs, $(ls $W/generations/$run/*/canonical.json 2>/dev/null | wc -l) done"
done
for f in $W/manifest*.jsonl $W/retry_s1.jsonl; do [ -e $f ] && echo "   $(basename $f): $(wc -l < $f) units"; done
for f in $W/gate_v8.jsonl $W/gate_v8_s1.jsonl; do [ -e $f ] && echo "== $(basename $f): $(grep -c '"accepted"' $f) accepted / $(wc -l < $f)"; done
echo "== seed lists: $(ls $W/eval_seeds/*/*.json 2>/dev/null | wc -l) / 20"
echo "== training (last tqdm line per run):"
for d in $W/dp_runs/*/; do
  [ -e $d/run.json ] || continue
  e=$(python3 -c "import json;print(json.load(open('$d/run.json'))['epochs'])")
  ck=$(ls $d/checkpoints/*/ 2>/dev/null | tr '\n' ' ')
  echo "   $(basename $d) E=$e ${ck:+ckpt=$ck} $(tail -c 300 $d/train.log | tr '\r' '\n' | grep -a 'Training epoch' | tail -1 | sed 's/|[^|]*|/ /' | cut -c1-70)"
done
echo "== eval logs finished: $(grep -l 'Success rate: [0-9]*/50' $W/eval_logs/*/*/*.log 2>/dev/null | wc -l)  (any: $(ls $W/eval_logs/*/*/*.log 2>/dev/null | wc -l))"
for q in $W/_claims/*/; do
  n=$(basename $q); tot=$(wc -l < $W/jobs/$n.txt 2>/dev/null)
  case $n in eval_base|eval_base_v2|train_base_v2) tag=" (aborted list)" ;; eval_base_v3) tag=" (DDIM-10, supplementary)" ;;
    *) tag="" ;; esac
  [ -e $q/STOP ] && tag="$tag [queue_worker STOP]"
  fl=0; for d in $q/*/; do [ -e $d/failed ] && [ ! -e $d/done ] && fl=$((fl + 1)); done
  echo "   queue $n$tag: $(ls $q | grep -vcE 'STOP|PSTOP') claimed, $(ls $q/*/done 2>/dev/null | wc -l) done, $fl failed / ${tot:-?}"
done
echo "== ManyWorlds data (gate v10): motion $(ls $W/motion_v8/h3_sv_turbo 2>/dev/null | wc -l)/1104" \
  "ghost $(wc -l < $W/ghost/ghost_vlm_rt.jsonl 2>/dev/null)/1104 metrics_v9 $(ls $W/metrics_v9/rt/h3_sv_turbo 2>/dev/null | wc -l)/1104"
for f in $W/gate_v10_g1.jsonl $W/gate_v10_g2.jsonl; do [ -e $f ] && echo "   $(basename $f): $(grep -c '"accepted"' $f) accepted / $(wc -l < $f)"; done
[ -e $W/logs/chain_v10.log ] && echo "   chain_v10: $(tail -n 2 $W/logs/chain_v10.log | tr '\n' ' ' | cut -c1-200)"
echo "   src100 collected: $(for t in click_bell beat_block_hammer; do echo -n "$t $(ls $W/src100_collect/$t/mw_src100_clean/data 2>/dev/null | wc -l)/100 "; done)"
if [ "${1:-}" = --gpus ]; then
  for ip in 127.0.0.1; do
    echo "== $ip $(timeout 30 ${MANYWORLDS_CLUSTER_TOOLS}/tgpu --ip $ip bash -lc "uptime | sed 's/.*load/load/'; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '" 2>&1 | tr '\n' ' ')"
  done
fi
