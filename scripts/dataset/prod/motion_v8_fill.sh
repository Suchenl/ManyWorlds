#!/usr/bin/env bash
# Gate v8 motion tracking on one node: every 60 s start a scripts/dataset/motion_v8_track.py worker on each allowed GPU
# that is idle (< 2 GB used; utilization is ignored), and up to WPG (default 2; ~1.5-2x throughput on B200) workers on
# a card that holds nothing but our workers. Run on the node itself (nohup).
#   GPUS        allowed GPUs (default all 8); <W>/motion_v8/_gpus_<ip> overrides it while present (waiter hand-over)
#   MAX_TIER    workers only claim groups up to this tier; <W>/motion_v8/MAX_TIER overrides it (fallback hand-over)
# Stops when <W>/motion_v8/STOP or STOP_<ip> / STOP_<short hostname> (this node only) exists, or when <W>/motion_v8/_final_jobs exists and a worker found nothing to claim
# in the current jobs.jsonl (<W>/motion_v8/_drained). Running workers finish their current group and exit on STOP.
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
T=${MANYWORLDS_HOME}/ubench_thirdparty
PY=python
PP="$R/src:$T/pylib311_timm119:$T/pylib311:$T/cowtracker_src/cowtracker-HEAD"
O=$W/motion_v8
TAG=${TAG:-a}
H=$(hostname -I | awk '{print $1}')
HS=$(hostname -s)
L=$O/logs
mkdir -p $L
cd $R
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TMPDIR=$W/tmp NODE_IP=$H
echo "$(date -Is) $H fill start pid $$ GPUS=${GPUS:-all} TAG=$TAG" >> $L/fill.log
while [ ! -e $O/STOP ] && [ ! -e $O/STOP_$H ] && [ ! -e $O/STOP_$HS ]; do
  jm=$(stat -c %Y $O/jobs.jsonl 2>/dev/null || echo 0)
  mt=$(cat $O/MAX_TIER 2>/dev/null || echo ${MAX_TIER:-99})
  running=$(pgrep -fc "motion_v8_trac[k].py.*--claims-tag $TAG")
  if [ -e $O/_final_jobs ] && [ "$(cat $O/_drained 2>/dev/null)" = "$jm $mt $TAG" ] && [ "$mt" -ge 3 ] && [ "$running" = 0 ]; then
    break
  fi
  if [ "$(cat $O/_drained 2>/dev/null)" != "$jm $mt $TAG" ]; then
    allowed=$(cat $O/_gpus_$H 2>/dev/null || echo ${GPUS:-0 1 2 3 4 5 6 7})
    for g in $allowed; do
      re="motion_v8_trac[k].py.*--gpu-label CUDA_GPU=$g( |$)"
      n=$(pgrep -fc "$re")
      [ "$n" -ge "${WPG:-2}" ] && continue
      if [ "$n" = 0 ]; then
        u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || continue
        [ "$u" -lt 2048 ] || continue
      else
        apps=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -n | xargs)
        [ "$apps" = "$(pgrep -f "$re" | sort -n | xargs)" ] || continue
      fi
      log=$L/w_${H}_g${g}_$(date +%m%d%H%M%S).log
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PP setsid nohup $PY scripts/dataset/motion_v8_track.py --root $W \
        --claims-tag $TAG --max-tier $mt --gpu-label CUDA_GPU=$g > $log 2>&1 < /dev/null &
      echo "$(date -Is) $H start gpu$g pid $! max_tier $mt -> $log" >> $L/fill.log
      sleep 20   # the worker's 2.5 GB placeholder makes the card look busy before the next check
    done
  fi
  sleep 60
done
echo "$(date -Is) $H fill exit" >> $L/fill.log
