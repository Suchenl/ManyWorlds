#!/usr/bin/env bash
# Start one resident H3 server per listed GPU on the current (remote) node.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/h3_fleet_up.sh full "0 1 2 3 4 5 6 7" [base_port]
# Port = base_port + gpu. Endpoint JSONs land in outputs/h3_servers/.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
VARIANT="${1:?full|turbo}"
GPUS="${2:?gpu list}"
BASE="${3:-18100}"
LOG="$REPO/outputs/h3_servers/logs"
mkdir -p "$LOG"
HOSTIP="$(hostname -I | awk '{print $1}')"
for g in $GPUS; do
  port=$((BASE + g))
  nohup bash "$REPO/scripts/h3_serve.sh" "$VARIANT" "$g" "$port" \
    > "$LOG/${VARIANT}_${HOSTIP}_${port}.log" 2>&1 < /dev/null &
  echo "started $VARIANT gpu=$g port=$port pid=$! host=$HOSTIP"
done
