#!/usr/bin/env bash
# Production progress (run on a GPU node: the dev machine's ceph client caches directory listings for minutes).
W=${W:-${MANYWORLDS_OUTPUT}/prod}
for run in h3_sv_turbo h3_sv_turbo_s1 h3_sv_turbo_s2; do
  [ -d $W/generations/$run ] || continue
  g=$(find -L $W/generations/$run -mindepth 2 -maxdepth 2 -name canonical.json 2>/dev/null | wc -l)
  c=$(find $W/generations/_claims/$run -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)
  s=$(find -L $W/scores/$run -mindepth 1 -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)
  echo "$run generated=$g claimed=$c scored=$s"
done
echo "manifest=$(grep -vc '"skip": true' $W/manifest.jsonl)"
grep -h "FAILED" $W/logs/gen_*.out 2>/dev/null | wc -l | sed 's/^/gen failures: /'
tail -n 3 $W/logs/pids.txt
