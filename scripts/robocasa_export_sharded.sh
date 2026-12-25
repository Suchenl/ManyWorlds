#!/usr/bin/env bash
# Sharded CPU (Mesa llvmpipe EGL) export of RoboCasa source / Visual-Action assets on one node.
# Usage: tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash scripts/robocasa_export_sharded.sh <num_shards> <out_dir> <export args...>
set -euo pipefail
REPO=${MANYWORLDS_REPO}
MESA=${MANYWORLDS_TOOLS}/osmesa
PY=python
N="${1:?num_shards}"; OUT="${2:?out_dir}"; shift 2
cd "$REPO"
mkdir -p "$OUT/logs"
export LD_LIBRARY_PATH="$MESA/lib" __EGL_VENDOR_LIBRARY_DIRS="$MESA/share/glvnd/egl_vendor.d"
export EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=2 PYTHONPATH="$REPO/src"
for ((k = 0; k < N; k++)); do
  nohup "$PY" scripts/robocasa_export_sources.py --out-dir "$OUT" --shard "$k" --num-shards "$N" "$@" \
    > "$OUT/logs/shard$(printf %03d "$k").log" 2>&1 < /dev/null &
done
echo "launched $N shards -> $OUT"
