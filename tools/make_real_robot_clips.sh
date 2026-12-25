#!/usr/bin/env bash
# Real-robot rollout clips for the project page and the supplementary material.
#   bash tools/make_real_robot_clips.sh <dir with the raw <run>_{base,wrist}.mp4 recordings>...
# Base | wrist side by side, 4x speed, no audio, container metadata dropped, files renamed
# so that no operator or run identifier reaches the page.
set -euo pipefail
: "${1:?raw video directory}"
src=("$@")
out=$(cd "$(dirname "$0")/.." && pwd)/site/assets/media/real
mkdir -p "$out"
video() { local d; for d in "${src[@]}"; do ls "$d"/*_"$1"_"$2".mp4 2>/dev/null || true; done | head -n 1; }
clip() {  # <run suffix> <output name> [seconds to keep] [seconds the wrist recording starts before the base one]
  local b w t=(-t 100000)
  b=$(video "$1" base) w=$(video "$1" wrist)
  [ -n "$b" ] && [ -n "$w" ] || { echo "missing recordings for $1" >&2; exit 1; }
  if [ -n "${3:-}" ]; then t=(-t "$3"); fi
  ffmpeg -v error -y "${t[@]}" -i "$b" -ss "${4:-0}" "${t[@]}" -i "$w" -filter_complex \
    "[0:v]setpts=PTS/4,scale=480:360[a];[1:v]setpts=PTS/4,scale=480:360[b];[a][b]hstack=inputs=2,fps=30[v]" \
    -map "[v]" -an -map_metadata -1 -map_chapters -1 -c:v libx264 -crf 27 -preset slow -pix_fmt yuv420p \
    -movflags +faststart "$out/$2.mp4"
  ffmpeg -v error -y -ss 4 -i "$out/$2.mp4" -frames:v 1 -q:v 4 "$out/$2.jpg"
}
clip 165404 flashlight_cups
clip 164517 flashlight_regrasp
clip 153033 clean_stack
# The operator stopped late; after 88 s the arm re-grasps the top block of the finished stack.
clip 160319 black_table 88 1.09
ls -la "$out"
