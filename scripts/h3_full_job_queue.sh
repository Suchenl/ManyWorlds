#!/usr/bin/env bash
# After the resident full H3 server is up: ball world-model C, then extra unlock seeds.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
cd "$REPO"
URL="${H3_SERVER_URL:-http://127.0.0.1:18080}"
bash "$REPO/scripts/h3_wait_and_run.sh" "$URL" bash "$REPO/scripts/g3_run_ball_world_model.sh"
export H3_SERVER_URL="$URL"
bash "$REPO/scripts/g2_gripper_unlock_seeds.sh"
