#!/usr/bin/env bash
# Exactly one native 81-frame RoboRender canary, no downloads or training.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261021_external_engine_audit"
# The experiment-recorded official checkout lives at EXP/upstream/, NOT
# the repo-root upstream/ path accidentally used by the old runner.
# The preflight locates any pinned checkout and can clone code (not weights).
VENV_PY="${MANYWORLDS_HOME}/venvs/roborender-canary-20261021/bin/python"
if [ -n "$(printenv ROBORENDER_PYTHON || true)" ]; then
  PYTHON="$(printenv ROBORENDER_PYTHON)"
elif [ -x "$VENV_PY" ]; then
  PYTHON="$VENV_PY"
else
  PYTHON=python3
fi
RUN_DIR="$EXP/runs/roborender_robotwin_head_raw"
SAMPLE="$EXP/media/inputs/roborender_robotwin_head_canary81"
echo "Canary Python: $PYTHON"
mkdir -p "$RUN_DIR"
if ! "$PYTHON" "$EXP/preflight_roborender.py" --setup-code --link > "$RUN_DIR/preflight.json"; then
  cat "$RUN_DIR/preflight.json"
  echo "RoboRender was NOT launched. Supply the real LoRA path via ROBORENDER_LORA if staged elsewhere." >&2
  exit 2
fi
cat "$RUN_DIR/preflight.json"
UPSTREAM="$("$PYTHON" - "$RUN_DIR/preflight.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["status"] == "READY" and report["upstream"]
print(report["upstream"])
PY
)"
"$PYTHON" "$EXP/prepare_roborender_inputs.py" --max-frames 81
"$PYTHON" - "$SAMPLE/input_manifest.json" <<'PY'
import json,sys
m = json.load(open(sys.argv[1]))
assert m["prepared_frames"] == 81 and m["is_truncated_canary"], m
print("Native source-aligned depth/mask prefix verified: 81 frames.")
PY
mkdir -p "$RUN_DIR"
cd "$UPSTREAM"
export PYTHONPATH="$UPSTREAM"
"$PYTHON" infer.py \
  --views head \
  --sample_dir "$SAMPLE" \
  --model_dir "$RUN_DIR/model_links" \
  --lora_path "$RUN_DIR/roborender_lora.safetensors" \
  --output_dir "$RUN_DIR" \
  --height 240 --width 416 --clip_length 81 --overlap 1 \
  --seed 42 --cfg_scale 5 --num_inference_steps 50 --fps 15 --save_clips \
  2>&1 | tee "$RUN_DIR/inference.log"
