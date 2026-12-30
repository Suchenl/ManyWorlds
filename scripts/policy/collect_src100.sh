#!/usr/bin/env bash
# src100 arm ("more unique trajectories" reference): 50 MORE clean demos per task from the upstream RoboTwin collector,
# continuing the seed sequence of the official aloha-agilex_clean_50 release (its seed.txt + hdf5 are linked in, so
# collect_data.py plans only seeds > max(official) and replays only episodes 50..99). Output:
#   <W_POL>/src100_collect/<task>/mw_src100_clean/data/episode{0..99}.hdf5 (0..49 = symlinks to the official files)
# Upstream's final language-instruction step (writes inside the RoboTwin checkout) is skipped: DP uses no language.
#   tgpu --ip <ip> bash -lc 'GPU=<g> nice -n 15 bash <repo>/scripts/policy/collect_src100.sh <task>'
set -eu
TASK=$1
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
RT=${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin
OFF=${MANYWORLDS_DATA}/RoboTwin2.0/unpacked/$TASK/aloha-agilex_clean_50
D=$W/src100_collect/$TASK/mw_src100_clean
[ -f "$RT/task_config/mw_src100_clean.yml" ] || { echo "missing mw_src100_clean.yml (make_eval_configs.py)"; exit 2; }
mkdir -p "$D/data"
[ -e "$D/seed.txt" ] || cp "$OFF/seed.txt" "$D/seed.txt"
for i in $(seq 0 49); do [ -e "$D/data/episode$i.hdf5" ] || ln -s "$OFF/data/episode$i.hdf5" "$D/data/episode$i.hdf5"; done
source ${MANYWORLDS_HOME}/MODELS/Robotics/env/setup_env.sh 2>/dev/null || true
cd "$RT"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU
export PATH=$W/pylib_collect/bin:$PATH   # ffmpeg (imageio_ffmpeg's binary) for the episode videos; none in the env
PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1 \
  python - "$TASK" <<'EOF'
import os, runpy, sys
sys.path.insert(0, "script")
os.system = lambda cmd: print("[src100] skipped:", cmd) or 0
sys.argv = ["script/collect_data.py", sys.argv[1], "mw_src100_clean"]
runpy.run_path("script/collect_data.py", run_name="__main__")
EOF
n=$(ls "$D/data" | grep -c 'episode.*\.hdf5$')
echo "src100 $TASK: $n episodes in $D/data"
[ "$n" -ge 100 ]
