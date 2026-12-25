#!/usr/bin/env bash
# Grab idle B200 / B300 / H800 cards for the newsrc production as they free up: every $PERIOD s, on every such node
# of the tgpu registry (minus $AVOID), cards with < 2 GB used that run none of our generation workers get a
# newsrc_gen_chain.sh (first pass, then retries). Light (one ssh per node per period); runs on the dev machine,
# detached, until $W/STOP exists. Log: $W/logs/grab.out.
#   setsid nohup bash scripts/dataset/newsrc_grab_gpus.sh > <ws>/logs/grab.out 2>&1 < /dev/null &
set -u
R=${MANYWORLDS_REPO}
W=${W:-${MANYWORLDS_OUTPUT}/newsrc}
TGPU=${MANYWORLDS_CLUSTER_TOOLS}/tgpu
NODES=${MANYWORLDS_CLUSTER_TOOLS}/nodes.tsv
# other projects' / dead nodes, the policy agent's A800s (A800 is not grabbed anyway), our scoring node
AVOID=${AVOID:-"127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1"}
while [ ! -e $W/STOP ]; do
  for ip in $(awk -F'\t' '$1 ~ /^gpu-(b200|b300|h800)/ {print $2}' $NODES); do
    case " $AVOID " in *" $ip "*) continue ;; esac
    nofa=""; grep -qP "^gpu-cluster\t$ip\t" $NODES && nofa=1
    timeout 60 $TGPU --ip $ip bash -lc "
      free=''
      for g in \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '\$2 < 2048 {print \$1}'); do
        mine=0
        lk=$W/tmp/chain_locks/${ip}_g\$g
        [ -s \$lk ] && kill -0 \$(cat \$lk) 2>/dev/null && mine=1
        for p in \$(pgrep -f '[d]ataset_generate_turbo.py --manifest $W/'); do
          tr '\0' '\n' < /proc/\$p/environ 2>/dev/null | grep -qx \"CUDA_VISIBLE_DEVICES=\$g\" && mine=1
        done
        [ \$mine = 0 ] && free=\"\$free \$g\"
      done
      if [ -n \"\$free\" ]; then
        GPUS=\"\$free\" NO_FA4=$nofa W=$W setsid nohup bash $R/scripts/dataset/newsrc_gen_chain.sh >> $W/logs/gen_chain_$ip.out 2>&1 < /dev/null &
        echo \"\$(date -u +%FT%TZ) $ip grabbed:\$free\"
      fi" 2>/dev/null | grep grabbed
  done
  sleep ${PERIOD:-600}
done
