#!/usr/bin/env python3
"""Plan the ManyWorlds sources for the policy experiment: every official clean demo of the chosen tasks
(aloha-agilex_clean_50/episode0..49), re-simulated with exactly its own planner seed (no fallback seed, so a render
is always a render of that demo). Demos that already have a production source (outputs/dataset/sources, prod
manifests) are marked ``reuse`` and are not re-collected.

    python scripts/policy/build_render_plan.py [--tasks ...] [--out <W_POL>/plan_v2.json]

Output rows use the dataset_sources RoboTwin plan schema (``manyworlds.bench.sources.robotwin.run_job``), with
job ids ``pol-aloha-<task>-clean-pub<ep>`` so raw re-sim data lands in <W_POL>/robotwin_raw/ (never in prod).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402


def interaction_types() -> dict[str, str]:
    p = C.REPO / "outputs/dataset/plans/rt-aloha-agilex.json"
    out = {}
    if p.exists():
        for r in json.loads(p.read_text())["rows"]:
            out.setdefault(r["task"], r.get("interaction_type", "pick_place"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(C.TASKS))
    ap.add_argument("--n", type=int, default=C.N_DEMOS)
    ap.add_argument("--out", default=str(C.PLAN))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; pass a new --out")
    itype = interaction_types()
    rows, n_reuse = [], 0
    for t in args.tasks:
        d = C.clean_dir(t)
        seeds = C.episode_seeds(d)
        for ep in range(min(args.n, len(seeds))):
            sid = C.source_id(t, ep)
            reuse = C.source_dir(sid)
            row = {
                "job_id": f"pol-aloha-{t}-clean-pub{ep}", "config": "aloha", "embodiment": [C.EMB_DIR], "task": t,
                "interaction_type": itype.get(t, "pick_place"), "scene": "clean", "camera": "head",
                "cameras": ["head"], "tier": "broad", "rank": ep, "seeds": [seeds[ep]],
                "seed_episodes": {str(seeds[ep]): f"{t}/{C.EMB_DIR}_clean_50/episode{ep}"},
                "published_episode": f"{t}/{C.EMB_DIR}_clean_50/episode{ep}", "published_dir": str(d),
                "heterogeneous": False, "pool_rule": "policy_rt: official clean_50 demo, exact seed", "kind": "robotwin",
                "source_id": sid, "raw_episode": str(d / "data" / f"episode{ep}.hdf5"), "sim": True,
                "camera_name": "head_camera", "reuse": str(reuse) if reuse else None,
            }
            n_reuse += bool(reuse)
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"group": "rt-aloha-policy", "tasks": args.tasks, "n_per_task": args.n,
                               "max_s": 10.0, "rows": rows}, indent=1))
    print(f"{len(rows)} rows ({n_reuse} reuse an existing production source, {len(rows) - n_reuse} to collect) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
