#!/usr/bin/env bash
# Qwen3.8-27B judge (ubench-judge, same model / flags as scripts/dataset/prod/motion_vlm.sh) on idle cards of THIS node,
# for scripts/audit/leak_vlm.py. Only cards with < 2 GB used are taken; servers are recorded in $D/servers_<ip>.txt
# and only those are stopped.
#   bash serve_leak_judge.sh start [NGPU=4]    -> prints the URLs once all are up
#   bash serve_leak_judge.sh stop
set -u
ENVS=${MANYWORLDS_HOME}/miniconda3/envs
QW=${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B
D=${D:-${MANYWORLDS_REPO}/outputs/tmp/v11/serve}
H=$(hostname -I | awk '{print $1}')
F=$D/servers_$H.txt
mkdir -p $D
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
up() { curl -s --noproxy '*' -m 5 http://127.0.0.1:$1/v1/models | grep -q ubench-judge; }

if [ "${1:-}" = stop ]; then
  [ -e $F ] || { echo "no $F"; exit 0; }
  while read -r g port pid; do
    kill -- -$pid 2> /dev/null && echo "stopped gpu$g port $port pgid $pid"
  done < $F
  sleep 15
  while read -r g port pid; do
    for p in $(pgrep -f "vllm serv[e] .*--port $port( |$)"); do kill $p && echo "killed leftover $p (port $port)"; done
  done < $F
  mv $F $F.stopped
  exit 0
fi

NGPU=${2:-4}
GPUS=""
for g in 0 1 2 3 4 5 6 7; do
  u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -lt 2048 ] && GPUS="$GPUS $g"
done
GPUS=$(echo $GPUS | cut -d' ' -f1-$NGPU)
[ -z "$GPUS" ] && { echo "no idle card on $H"; exit 2; }
: > $F
for g in $GPUS; do
  port=$((18861 + g))
  CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$ENVS/vllm-marlin/bin:$PATH setsid nohup \
    $ENVS/vllm-marlin/bin/vllm serve $QW --served-model-name ubench-judge --host 0.0.0.0 --port $port \
    --max-model-len 32768 --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 16}' --max-logprobs 20 \
    > $D/server_${H}_g$g.log 2>&1 < /dev/null &
  echo "$g $port $!" >> $F
done
cat $F
for i in $(seq 1 80); do
  n=0
  while read -r g port pid; do up $port && n=$((n + 1)); done < $F
  [ "$n" = "$(wc -l < $F)" ] && break
  sleep 15
done
URLS=""
while read -r g port pid; do up $port && URLS="$URLS,http://$H:$port/v1"; done < $F
echo "URLS=${URLS#,}"
