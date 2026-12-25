#!/usr/bin/env bash
# Gate v8 rescue VLM step on one GPU node (outputs/tmp/kp_redesign/v8_stats.py runs it on NODE 0 after the v7 tracker
# fallback, before the release picks; re-runnable). Lists the attempts the gate leaves pending_motion_vlm, starts
# Qwen3.8-27B (the model the rescue threshold was frozen on) on up to VLM_NGPU idle (< 2 GB) cards of this node, judges
# them with scripts/dataset/motion_vlm_rescue.py and stops only its own servers.
#   VLM_URLS     use these servers instead of starting any (e.g. the shared http://127.0.0.1:18311/v1)
#   VLM_NGPU     cards to take (default 2); VLM_WAIT_S how long to wait for an idle card (default 1800)
#   VLM_WORKERS  client threads (default 8 per own server, 4 on the shared judge)
#   VLM_SHARED   used when no card became idle (default the shared 18311 judge; it also serves bench scoring, so
#                fewer client threads)
# While serving, the chosen cards are left out of <W>/motion_v8/_gpus_<ip> (when the waiter wrote one) so
# motion_v8_fill.sh does not start trackers on them; the file is restored on exit.
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/prod}
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
QW=${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B
PY=$ENVS/F3GS/bin/python
O=$W/motion_vlm
L=$W/motion_v8/logs
H=$(hostname -I | awk '{print $1}')
GF=$W/motion_v8/_gpus_$H
NGPU=${VLM_NGPU:-2}
SHARED=${VLM_SHARED:-http://127.0.0.1:18311/v1}
mkdir -p $O $L
cd $R
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost PYTHONUNBUFFERED=1 PYTHONPATH=$R/src
log() { echo "$(date -Is) $H $*" | tee -a $L/motion_vlm.log; }
up() { curl -s --noproxy '*' -m 5 $1/models | grep -q ubench-judge; }
job() { $PY scripts/dataset/motion_vlm_rescue.py "$@" --root $W; }

job list >> $L/motion_vlm.log 2>&1 || { log "list failed"; exit 1; }
left=$(job status | sed -n 's/.* left \([0-9]*\).*/\1/p')
log "pending units without a VLM score: ${left:-?}"
[ "${left:-1}" = 0 ] && exit 0

PIDS="" PORTS="" GPUS="" ORIG=""
[ -e $GF ] && ORIG=$(cat $GF)
cleanup() {
  for p in $PIDS; do kill -- -$p 2> /dev/null; done
  sleep 20
  for port in $PORTS; do
    for p in $(pgrep -f "vllm serv[e] .*--port $port( |$)"); do
      ps -o args= -p $p | grep -q -- "--port $port" && kill $p && log "killed leftover vllm pid $p (port $port)"
    done
  done
  if [ -n "$GPUS" ] && [ -n "$ORIG" ]; then
    echo "$ORIG" > $GF
    log "restored $GF: $(cat $GF)"
  fi
}
trap cleanup EXIT

URLS=${VLM_URLS:-}
WPS=8
if [ -z "$URLS" ]; then
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt ${VLM_WAIT_S:-1800} ]; do
    GPUS=""
    for g in 0 1 2 3 4 5 6 7; do
      u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
      [ "$u" -lt 2048 ] && GPUS="$GPUS $g"
    done
    GPUS=$(echo $GPUS | cut -d' ' -f1-$NGPU)
    [ -n "$GPUS" ] && break
    sleep 60
  done
  if [ -n "$GPUS" ]; then
    if [ -n "$ORIG" ]; then   # no file: no waiter hand-over on this node, nothing to reserve against
      keep=""
      for g in $ORIG; do echo " $GPUS " | grep -q " $g " || keep="$keep $g"; done
      echo $keep > $GF
    fi
    log "chose gpus $GPUS (fill gpus: $(cat $GF 2> /dev/null || echo unchanged)); waiting 90 s"
    sleep 90
    ok=""
    for g in $GPUS; do
      u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
      [ "$u" -lt 2048 ] && ok="$ok $g" || log "gpu$g got busy (${u} MiB), skipped"
    done
    for g in $ok; do
      port=$((18761 + g))
      CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup \
        $ENVS/vllm-marlin/bin/vllm serve $QW --served-model-name ubench-judge --host 0.0.0.0 --port $port \
        --max-model-len 32768 --gpu-memory-utilization 0.5 --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 \
        > $L/motion_vlm_server_${H}_g$g.log 2>&1 < /dev/null &
      PIDS="$PIDS $!" PORTS="$PORTS $port"
      log "vllm gpu$g port $port pid $!"
    done
    for i in $(seq 1 80); do
      n=0
      for port in $PORTS; do up http://127.0.0.1:$port/v1 && n=$((n + 1)); done
      [ "$n" = $(echo $PORTS | wc -w) ] && break
      sleep 15
    done
    for port in $PORTS; do up http://127.0.0.1:$port/v1 && URLS="$URLS http://127.0.0.1:$port/v1"; done
  fi
  if [ -z "$URLS" ] && up $SHARED; then
    URLS=$SHARED WPS=4
    log "no own server; using the shared judge $SHARED"
  fi
fi
[ -z "$URLS" ] && { log "no VLM server; pending units stay unscored"; exit 2; }
NW=${VLM_WORKERS:-$(( $(echo $URLS | wc -w) * WPS ))}
log "judging on $URLS ($NW threads)"
for k in 1 2; do   # a second pass retries failed requests
  job run --urls $URLS --workers $NW >> $L/motion_vlm.log 2>&1 && break
done
log "$(job status)"
