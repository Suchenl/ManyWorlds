#!/usr/bin/env bash
# Extra seeds for gripper-unlock (skip 42, already done). Requires H3_SERVER_URL.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
PROMPT="$REPO/_validation_exps/20260922-g2-h3-gripper-unlock/prompts/p2_contact_resolve.txt"
PICTURE="$REPO/_validation_exps/20260922-g2-h3-gripper-unlock/media/frames/picture1_from_object_fit_40mm_t00.png"
ROBOT="$REPO/outputs/g2_zero_train/proxies_legal_close/robot_rgb"
OUT_ROOT="$REPO/outputs/g2_zero_train/minimax_h3"
SEEDS="${SEEDS:-7 123 2026 99}"

if [[ -z "${H3_SERVER_URL:-}" ]]; then
  echo "set H3_SERVER_URL to the resident full server" >&2
  exit 2
fi

for seed in $SEEDS; do
  echo "[unlock-seeds] seed=$seed"
  bash "$REPO/scripts/g2_run_h3_ref2va.sh" 2 \
    --robot-rgb-dir "$ROBOT" \
    --picture "$PICTURE" \
    --out "$OUT_ROOT/ref2va_gripper_unlock_legal_close_s${seed}.mp4" \
    --prompt-file "$PROMPT" \
    --steps 40 \
    --seed "$seed"
done
