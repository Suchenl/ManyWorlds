#!/usr/bin/env bash
# Generation workers for the whole newsrc production, one chain per GPU: first pass (manifest.jsonl, seed 42), then
# the retry runs h3_sv_turbo_s1 / _s2 (retry_s1/2.jsonl from newsrc_pipeline.sh retry, seeds 43 / 44). Each stage
# follows its growing manifest (dataset_generate_turbo.py --follow) and hands over after $FOLLOW_<k> idle minutes.
# GPUs: $GPUS, else the idle cards (< 2 GB) of this node. $W/generations/_claims/STOP_<run> ends a stage early.
#   W=<ws> setsid nohup bash scripts/dataset/newsrc_gen_chain.sh > <ws>/logs/gen_chain_<ip>.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/newsrc}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2048 {print $1}')}
STAGES=${STAGES:-"h3_sv_turbo:manifest.jsonl:42:${FOLLOW_0:-30} h3_sv_turbo_s1:retry_s1.jsonl:43:${FOLLOW_1:-90} h3_sv_turbo_s2:retry_s2.jsonl:44:${FOLLOW_2:-120}"}
H=$(hostname -I | awk '{print $1}')
echo "gen chain on $H gpus: $GPUS"
mkdir -p $W/tmp/chain_locks
for g in $GPUS; do
  echo $$ > $W/tmp/chain_locks/${H}_g$g   # newsrc_grab_gpus.sh: this GPU is taken while pid $$ lives
  (
    for st in $STAGES; do
      IFS=: read -r run man seed follow <<< "$st"
      while [ ! -s $W/$man ] && [ ! -e $W/generations/_claims/STOP_$run ]; do sleep 120; done
      [ -e $W/generations/_claims/STOP_$run ] && continue
      FG=1 GPUS=$g RUN=$run SEED=$seed FOLLOW=$follow MANIFEST=$W/$man W=$W bash $R/scripts/dataset/newsrc_pipeline.sh gen
    done
  ) &
  sleep 5
done
wait
