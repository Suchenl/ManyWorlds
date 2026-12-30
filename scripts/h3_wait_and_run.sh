#!/usr/bin/env bash
# Wait until a resident H3 server answers /health, then exec the remaining args.
# Runs on the GPU node. Sleeps between curls; do not run this wait loop on the Cursor host.
set -euo pipefail
URL="${1:?usage: h3_wait_and_run.sh http://host:port <cmd...>}"
shift
for _ in $(seq 1 180); do
  if curl -sf "$URL/health" >/dev/null; then
    export H3_SERVER_URL="$URL"
    echo "[h3-wait] ready $URL"
    "$@"
    exit $?
  fi
  sleep 10
done
echo "[h3-wait] timeout waiting for $URL" >&2
exit 2
