"""Shared paths / task list / arm definitions for the RoboTwin downstream-policy experiment
(docs/policy_experiment_plan.md). Pure stdlib + numpy at import time; h5py / cv2 are imported lazily."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROBOTICS = Path(os.path.expandvars("${MANYWORLDS_HOME}/MODELS/Robotics"))
ROBOTWIN_ROOT = ROBOTICS / "thrid_party/benchmark/RoboTwin"
DP_ROOT = ROBOTWIN_ROOT / "policy/DP"
UNPACKED = Path(os.path.expandvars("${MANYWORLDS_DATA}/RoboTwin2.0/unpacked"))
PROD = Path(os.environ.get("MW_PROD", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
# policy workspace: new sources / renders / gate files / arm datasets / zarr / checkpoints (never inside PROD)
W_POL = Path(os.environ.get("MW_POL", os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt")))
PROD_RUNS = ("h3_sv_turbo", "h3_sv_turbo_pf", "h3_sv_turbo_s1", "h3_sv_turbo_s2")

EMB_DIR = "aloha-agilex"
# place_empty_cup was dropped (demos up to 190 frames are cut by the 10 s clip); lift_pot replaces it
TASKS = ("beat_block_hammer", "click_bell", "pick_dual_bottles", "lift_pot")
N_DEMOS = 50
PLAN = W_POL / "plan_v2.json"
# renders per demo: only the families with a RoboTwin eval counterpart (light / background / clutter)
FAMILY_COUNTS = (("lighting", 2), ("scene", 2), ("material", 1), ("clutter", 1))
# extra episodes per task for every non-src arm; aug / dr are trained before the renders exist, so K is fixed up front
# and the render arms are subsampled to it (select_renders.py records the shortfall if fewer renders were released)
K_EXTRA = 200

# arm id -> (letter, description); zarr / checkpoint names are <task>-<arm>-<N_DEMOS>
ARMS = {
    "src": ("a", "50 clean source demos only"),
    "mwv": ("b", "source + K verified ManyWorlds renders of the same demos (released by gate v8, incl. one retry round)"),
    "mwu": ("c", "source + K renders drawn uniformly from the first attempt of every unit, whatever its verdict"),
    "mwr": ("f", "source + K renders drawn from the REJECTED attempts only (K_r = min(K, #rejected))"),
    "aug": ("d", "source + K 2D-augmented copies (photometric jitter + random resized crop)"),
    "augp": ("d+", "aug_v11 variants + rule-based illumination (RGB gain + smooth shadow; InternW0-Delta)"),
    "dr": ("e", "upper bound: source + K official domain-randomized demos"),
    # mwv / mwu subsampled to K_r, only when #rejected < K (the mwr comparison is then run at K_r)
    "mwvr": ("b2", "mwv subsampled to the K_r of mwr"),
    "mwur": ("c2", "mwu subsampled to the K_r of mwr"),
    # renders-per-demo scaling on SCALE_TASKS (k = 0 is src) and the "more unique trajectories" reference
    "mwk1": ("k1", "source + up to 1 released render per demo"),
    "mwk3": ("k3", "source + up to 3 released renders per demo"),
    "mwk6": ("k6", "source + up to 6 released renders per demo (all families)"),
    # compositional renders (2-3 families in one generation, workspace W_COMBO), released by the same gate, K as mwv
    "mwc": ("h", "source + K verified compositional ManyWorlds renders (scene / lighting / material / clutter pairs)"),
    "src100": ("g", "100 clean demos, no renders (official 50 + 50 from the upstream collector, next seeds)"),
    # the aug / dr runs at K_EXTRA = 200, before the renders existed: not K-matched to the render arms (supplementary)
    "aug200": ("d'", "aug at K = 200 (not K-matched)"),
    "dr200": ("e'", "dr at K = 200 (not K-matched)"),
}
SCALE_K = (1, 3, 6)
SCALE_TASKS = ("click_bell", "beat_block_hammer")
SCALE_SETTINGS = ("mw_eval_clean", "mw_eval_light", "mw_eval_background", "mw_eval_clutter")
RENDER_ARMS = ("mwv", "mwu", "mwr", "mwvr", "mwur", "mwk1", "mwk3", "mwk6", "mwc")
W_COMBO = Path(os.environ.get("MW_COMBO", os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt_combo")))
# Run names (arms/, dp_zarr/, dp_runs/, eval_logs/) of the render arms selected with gate v11 (the paper's rule) and of
# src100 at the matched steps (EPOCHS_SRC = 300) carry these names; the runs under the plain names (gate v10 picks of
# OOM-unscored renders, K = 3; src100 at EPOCHS_SRC = 600) are superseded and never reported (scripts/policy/chain_v11.sh).
RUN_TAG = "_v11"
# aug / dr are retrained at each task's gate v11 K (aug_v11 / dr_v11: same K as mwv / mwu, see select_summary.v11.json);
# the K = 200 runs stay as supplementary rows aug200 / dr200.
RUN_ALIAS = {**{f"{a}{RUN_TAG}": a for a in (*RENDER_ARMS, "aug", "dr")}, "src100m": "src100",
             "aug": "aug200", "dr": "dr200"}
SUPERSEDED = frozenset((*RENDER_ARMS, "src100"))
# scripts/policy/make_eval_configs.py: clean / randomized = demo_clean / demo_randomized (video off) + 3 single factors
EVAL_SETTINGS = ("mw_eval_clean", "mw_eval_randomized", "mw_eval_light", "mw_eval_background", "mw_eval_clutter")
DR_SETTINGS = ("mw_eval_clean", "mw_eval_randomized")   # dr trains on randomized data: single factors are not held out

SRC_RE = re.compile(r"rt-aloha-(?P<task>.+)-(?P<scene>clean|randomized)-pub(?P<ep>\d+)-head$")


def clean_dir(task: str) -> Path:
    return UNPACKED / task / f"{EMB_DIR}_clean_50"


def rand_dir(task: str) -> Path:
    return UNPACKED / task / f"{EMB_DIR}_randomized_500"


def episode_seeds(d: Path) -> list[int]:
    """seed.txt: the planner seed of episode i is the i-th entry."""
    return [int(s) for s in (d / "seed.txt").read_text().split()]


def source_id(task: str, ep: int, scene: str = "clean") -> str:
    return f"rt-aloha-{task}-{scene}-pub{ep}-head"


def parse_source(sid: str) -> dict | None:
    m = SRC_RE.match(sid)
    return None if m is None else {"task": m["task"], "scene": m["scene"], "ep": int(m["ep"])}


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def gate_files() -> list[Path]:
    """Gate verdict files of the policy workspace: after the retry round (picks over both runs) before round 0.
    Every policy demo (also the 12 reused production sources) is rendered and gated here, so prod verdicts are unused."""
    c = [W_POL / "gate_v8_s1.jsonl", W_POL / "gate_v8.jsonl"]
    return [p for p in c if p.exists()]


def load_gate(task_filter: set[str] | None = None) -> dict[str, dict]:
    """unit -> gate record (first file that has the unit wins, so v8 overrides v7)."""
    out: dict[str, dict] = {}
    for p in gate_files():
        for r in read_jsonl(p):
            u = r["unit"]
            meta = parse_source(u.split("__")[0])
            if meta is None or (task_filter and meta["task"] not in task_filter):
                continue
            if u not in out:
                out[u] = {**r, "_gate_file": str(p)}
    return out


def unit_dir(rec: dict) -> Path | None:
    """Generation dir of a gate record (prod runs or the policy workspace)."""
    run, u = rec.get("run"), rec["unit"]
    for root in (W_POL / "generations", PROD / "generations"):
        d = root / str(run) / u
        if d.is_dir():
            return d
    return None


def source_dir(sid: str) -> Path | None:
    for root in (W_POL / "sources", PROD / "sources", REPO / "outputs/dataset/sources"):
        d = root / sid
        if (d / "source.json").exists():
            return d
    return None
