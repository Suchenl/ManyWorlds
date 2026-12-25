#!/usr/bin/env bash
# Feed the full newsrc production while pseudo-GT build is still running: every few minutes take the newly built
# sources (pseudo_gt.json present, not yet fed, not in $W/smoke_ids.txt), apply + report them, assign gen_v2
# requests (newsrc_pipeline.sh requests) and append the rows to $W/manifest.jsonl (atomic rename), which
# `dataset_generate_turbo.py --follow` workers re-read. Ends once no new source was built for $IDLE_MIN minutes.
#   W=<ws> PLANNER=<url> setsid nohup bash scripts/dataset/newsrc_feed.sh > <ws>/logs/feed.out 2>&1 &
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/newsrc}
DS=$W/dataset
P="bash $R/scripts/dataset/newsrc_pipeline.sh"
export W PLANNER
CHUNK=${CHUNK:-120}
touch $W/fed_ids.txt
last_new=$(date +%s)
while :; do
  ls $DS/pseudo_gt/*/pseudo_gt.json 2>/dev/null | awk -F/ '{print $(NF-1)}' | sort > $W/tmp/built.txt
  sort -u $W/fed_ids.txt $W/smoke_ids.txt | comm -23 $W/tmp/built.txt - > $W/tmp/new.txt
  n=$(wc -l < $W/tmp/new.txt)
  nb=$(wc -l < $W/tmp/built.txt)
  [ "$nb" -gt "${prev_nb:-0}" ] && last_new=$(date +%s)
  prev_nb=$nb
  idle=$(( ($(date +%s) - last_new) / 60 ))
  if [ "$n" -ge "$CHUNK" ] || { [ "$n" -gt 0 ] && [ "$idle" -ge 5 ]; } || { [ "$n" -gt 0 ] && [ "$nb" -ge 1490 ]; }; then
    c=$(date -u +%m%d%H%M%S)
    cp $W/tmp/new.txt $W/tmp/chunk_$c.txt
    IDS_FILE=$W/tmp/chunk_$c.txt $P apply > $W/logs/feed_apply_$c.log 2>&1
    OUT=$W/tmp/manifest_chunk_$c.jsonl WORKERS=${WORKERS:-48} $P requests $W/tmp/chunk_$c.txt > $W/logs/feed_req_$c.log 2>&1
    if [ -s $W/tmp/manifest_chunk_$c.jsonl ]; then
      cat $W/manifest.jsonl $W/tmp/manifest_chunk_$c.jsonl > $W/tmp/manifest.next && mv $W/tmp/manifest.next $W/manifest.jsonl
    fi
    cat $W/tmp/chunk_$c.txt >> $W/fed_ids.txt
    echo "$(date -u +%FT%TZ) fed $n sources, $(wc -l < $W/tmp/manifest_chunk_$c.jsonl 2>/dev/null) rows, manifest $(wc -l < $W/manifest.jsonl)"
    continue
  fi
  [ "$idle" -ge "${IDLE_MIN:-30}" ] && { echo "$(date -u +%FT%TZ) no new builds for $idle min, done"; break; }
  sleep 120
done
