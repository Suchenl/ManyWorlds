#!/usr/bin/env bash
# Partial sim results -> <W>/results/RESULTS.md (mirrored to outputs/tmp/policy when the repo is writable):
# aggregate_results.py over every finished 10-episode chunk (cells show n and the Wilson 95% CI, so partial cells are
# explicit) plus the gate v11 render counts per task/arm. LOOP=<s> repeats every <s> seconds.
#   tgpu --ip <ip> bash -lc 'LOOP=1800 setsid nohup bash <repo>/scripts/policy/write_results.sh &'
set -u
R=${MANYWORLDS_REPO}
W=${MW_POL:-${MANYWORLDS_OUTPUT}/policy_rt}
OUT=${OUT:-$W/results}
MIRROR=${MIRROR:-$R/outputs/tmp/policy}
TAG=${SEL_TAG:-v11}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"
while :; do
  T=$W/results/dp_partial
  python3 "$R/scripts/policy/aggregate_results.py" --min-n 10 --out "$T" > /dev/null 2>&1
  {
    echo "# ManyWorlds sim policy results (partial, auto-updated $(date -u '+%F %H:%M') UTC)"
    echo
    echo "RoboTwin 2.0 aloha-agilex, Diffusion Policy. **Main comparison = the *_ddpm rows** (100-step DDPM, the"
    echo "official RoboTwin DP sampler; clean + background first, every arm). Rows without a suffix use DDIM-10 (faster,"
    echo "supplementary; on click_bell src it scores ~10 pts below DDPM, so DDIM and DDPM cells are never compared)."
    echo "Cells: success % [Wilson 95% CI] (n episodes, training seeds); a cell appears once a run has 10 finished"
    echo "episodes, target n = 150 (50 x 3 seeds). Δ rows: arm minus src over the same (seed, env seed)."
    echo "ManyWorlds arms (mwv/mwu/mwr/mwk*) use renders released by gate $TAG (the paper's release rule: v10 + start-state"
    echo "leak check), trained at matched steps (EPOCHS_SRC = 300); they appear once trained. src100 rows are the"
    echo "matched-steps retrain (src100m). The earlier gate v10 runs (K = 3 after a W1 scorer OOM) and the 600-epoch"
    echo "src100 runs are superseded and not shown."
    echo
    echo "**K per task** (no retry round; table below): every arm compared within a task has the same number of extra"
    echo "episodes. K-matched at K: src + K for mwv, mwu, aug, dr (aug / dr retrained at the task's K as aug_v11 / dr_v11)."
    echo "K-matched at K_r: mwr vs mwvr / mwur (mwv / mwu subsampled to the K_r of mwr; on pick_dual_bottles K_r = K, so"
    echo "mwr is compared with mwv / mwu directly). Not K-matched by design: mwk1/3/6 (renders-per-demo axis, mwk6 = mwv)"
    echo "and src100 (+50 real demos). aug200 / dr200: the earlier aug / dr runs at K = 200, supplementary only, not"
    echo "compared with the render arms."
    echo "Plan: docs/policy_experiment_plan.md; status: bash scripts/policy/status.sh."
    echo
    tail -n +2 "$T/table.md" 2>/dev/null || echo "(no finished chunk yet)"
    echo
    python3 - "$W" "$TAG" <<'EOF' 2>/dev/null
import json, sys
W, tag = sys.argv[1:]
s = json.load(open(f"{W}/arms/select_summary.{tag}.json"))
arms = ["mwv", "mwu", "aug", "dr", "mwr", "mwvr", "mwur", "mwk1", "mwk3", "mwk6"]
scale = ("click_bell", "beat_block_hammer")


def extra(t, a):   # extra episodes in the trained zarr (render arms may drop a unit that fails to assemble)
    try:
        return json.load(open(f"{W}/dp_zarr/{t}-{a}_{tag}-50.info.json"))["episodes"] - 50
    except (OSError, KeyError, ValueError):
        return None


print(f"## Extra episodes per arm (gate {tag}; trained zarr, selection in parentheses when different)\n")
print("| task | demos | units | released | K (target) | K_r | " + " | ".join(arms) + " |")
print("|---|" + "---|" * (5 + len(arms)))
for t, v in s.items():
    cells = []
    for a in arms:
        n, sel = extra(t, a), v.get(f"n_{a}", v["K"] if a in ("aug", "dr") else None)
        if a.startswith("mwk") and t not in scale or n is None and sel is None:
            cells.append("–")
        else:
            cells.append(f"{n}" + (f" ({sel})" if sel is not None and n != sel else "") if n is not None else f"({sel})")
    print(f"| {t} | {v['demos']} | {v['units']} | {v['released']} | {v['K']} ({v['K_target']}) | {v['K_r']} | "
          + " | ".join(cells) + " |")
EOF
  } > "$OUT/RESULTS.md.tmp"
  mv "$OUT/RESULTS.md.tmp" "$OUT/RESULTS.md"
  cp "$T/table.json" "$OUT/results.json" 2>/dev/null
  if [ "$OUT" != "$MIRROR" ] && mkdir -p "$MIRROR" 2>/dev/null; then
    cp "$OUT/RESULTS.md" "$MIRROR/RESULTS.md.tmp" 2>/dev/null && mv "$MIRROR/RESULTS.md.tmp" "$MIRROR/RESULTS.md"
    cp "$OUT/results.json" "$MIRROR/results.json" 2>/dev/null
  fi
  [ -z "${LOOP:-}" ] && break
  sleep "$LOOP"
done
