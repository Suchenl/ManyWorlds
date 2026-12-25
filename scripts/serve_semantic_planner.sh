#!/usr/bin/env bash
# One semantic role server; planner/interpreter and verifier models are independently selectable.
set -euo pipefail

PLANNER_PROVIDER="${1:-${UNIROBO_PLANNER_PROVIDER:-${UNIROBO_SEMANTIC_PROVIDER:-minimax_m3_local}}}"
VERIFIER_PROVIDER="${2:-${UNIROBO_VERIFIER_PROVIDER:-$PLANNER_PROVIDER}}"
PLANNER_CONFIG="${UNIROBO_PLANNER_PROVIDER_CONFIG:-configs/semantic_models/${PLANNER_PROVIDER}.json}"
VERIFIER_CONFIG="${UNIROBO_VERIFIER_PROVIDER_CONFIG:-configs/semantic_models/${VERIFIER_PROVIDER}.json}"
PORT="${UNIROBO_SEMANTIC_PORT:-8110}"
AUDIT_DIR="${UNIROBO_SEMANTIC_AUDIT_DIR:-runs/semantic_planner}"

for CONFIG in "$PLANNER_CONFIG" "$VERIFIER_CONFIG"; do
  if [ ! -f "$CONFIG" ]; then
    echo "Unknown semantic provider config: $CONFIG" >&2
    echo "Available providers:" >&2
    find configs/semantic_models -maxdepth 1 -name '*.json' -printf '  %f\n' | sort >&2
    exit 2
  fi
done

echo "planner_provider=$PLANNER_PROVIDER"
echo "verifier_provider=$VERIFIER_PROVIDER"

exec python scripts/vlm_semantic_planner_server.py \
  --host 0.0.0.0 \
  --port "$PORT" \
  --planner-provider-config "$PLANNER_CONFIG" \
  --verifier-provider-config "$VERIFIER_CONFIG" \
  --audit-dir "$AUDIT_DIR"
