#!/usr/bin/env bash
# Flow-matching variant of train_dp.sh (same args, data, steps and recipe; scripts/policy/fm_patch.py). Writes
# <run>/fm.json first: the eval adapter (mw_dp/deploy_policy.py) switches to the flow-matching sampler for every
# checkpoint whose run dir has it. Meant for the separate FM workspace (MW_POL=<...>/policy_rt_fm).
#   tgpu --ip <ip> bash -lc 'GPU=<g> MW_POL=<W_FM> bash <repo>/scripts/policy/train_fm.sh <task> <arm> <seed>'
set -eu
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt_fm}
RUN=${RUN_DIR:-$W/dp_runs/$1-$2-50-seed${3:-0}}
mkdir -p "$RUN"
[ -e "$RUN/fm.json" ] || echo '{"objective": "rectified_flow", "sampler": "euler"}' > "$RUN/fm.json"
export MW_POL=$W MW_FM=1 AMP=${AMP:-1}
[ "$AMP" = 1 ] || [ "${DEVICE:-}" = cpu ] || { echo "train_fm.sh needs AMP=1 or DEVICE=cpu (the shim applies fm_patch)"; exit 2; }
exec bash "$(dirname "$0")/train_dp.sh" "$@"
