#!/usr/bin/env bash
# Render four physical-aperture robot RGBA proxies, then 40-step H3 Ref2VA.
# Object-fit sweep + apple compatibility. No Turbo.
set -euo pipefail
REPO=${MANYWORLDS_REPO}
BG="$REPO/outputs/g2_zero_train/proxies/background/chemistry_lab_cc0.jpg"
PY=python
VAL="$REPO/_validation_exps/20260922-g2-h3-aperture-sweep"
GPU_H3=2
MODE=all
if [[ "${1:-}" =~ ^(render|h3-object|h3-apple|all)$ ]]; then
  MODE="$1"
  shift || true
elif [[ -n "${1:-}" ]]; then
  GPU_H3="$1"
  shift || true
  MODE="${1:-all}"
  shift || true
fi

render_one() {
  local mm="$1"
  local out="$REPO/outputs/g2_zero_train/proxies_aperture_${mm}mm"
  mkdir -p "$out/background"
  cp -n "$BG" "$out/background/chemistry_lab_cc0.jpg"
  echo "[sweep] render ${mm}mm -> $out"
  "$PY" -u "$REPO/scripts/g2_render_robotwin_proxy.py" \
    --out "$out" --left-gripper-aperture-mm "$mm" --no-oidn
}

h3_one() {
  local mm="$1" kind="$2"
  local rgb="$REPO/outputs/g2_zero_train/proxies_aperture_${mm}mm/robot_rgb"
  local prompt="$VAL/prompts/${kind}_${mm}mm.txt"
  local out="$REPO/outputs/g2_zero_train/minimax_h3/ref2va_aperture_${kind}_${mm}mm.mp4"
  echo "[sweep] H3 ${kind} ${mm}mm"
  bash "$REPO/scripts/g2_run_h3_ref2va.sh" "$GPU_H3" \
    --robot-rgb-dir "$rgb" \
    --out "$out" \
    --prompt-file "$prompt" \
    --steps 40 \
    --seed 42
}

case "$MODE" in
  render)
    for mm in 20 40 60 80; do render_one "$mm"; done
    ;;
  h3-object)
    for mm in 20 40 60 80; do h3_one "$mm" object_fit; done
    ;;
  h3-apple)
    for mm in 20 40 60 80; do h3_one "$mm" apple; done
    ;;
  all)
    for mm in 20 40 60 80; do render_one "$mm"; done
    for mm in 20 40 60 80; do h3_one "$mm" object_fit; done
    for mm in 20 40 60 80; do h3_one "$mm" apple; done
    ;;
  *)
    echo "usage: $0 [h3-gpu] render|h3-object|h3-apple|all" >&2
    exit 2
    ;;
esac
