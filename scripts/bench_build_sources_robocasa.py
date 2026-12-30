#!/usr/bin/env python
"""RoboCasa dense-tier sources.

  plan      rank candidate episodes per task (layout/style spread) -> configs/bench/sources_robocasa.json
  export    native 480 px replay + gt.npz into outputs/bench/_staging/robocasa/ (sharded)
  finalize  validate views, keep the first 10 valid episodes per task as dense and the next 2 as
            calibration, publish them under outputs/bench/sources/

Remote only (robocasa env + software EGL), e.g.
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'source outputs/bench/_run/rc_env.sh; \
      $PY scripts/bench_build_sources_robocasa.py export --shard k --num-shards N'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manyworlds.bench.paths import BENCH_OUT  # noqa: E402
from manyworlds.bench.sources import robocasa as rc  # noqa: E402
from manyworlds.bench.sources.common import CONFIG_DIR, SOURCES_OUT, STAGING, dump_json, load_json, materialize  # noqa: E402

PLAN = CONFIG_DIR / "sources_robocasa.json"
CACHE = BENCH_OUT / "_cache" / "robocasa365"
STAGE = STAGING / "robocasa"


def cmd_plan(args) -> int:
    tasks = {t: rc.TASKS[t] for t in (args.tasks or rc.TASKS)}
    plan = rc.build_plan(tasks)
    rc.write_plan(plan, PLAN)
    for t in tasks:
        rows = [r for r in plan if r["task"] == t]
        print(json.dumps({"task": t, "n": len(rows), "layouts": len({r["layout_id"] for r in rows}),
                          "styles": len({r["style_id"] for r in rows})}))
    return 0


def cmd_export(args) -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    plan = load_json(PLAN)["episodes"]
    if args.tasks:
        plan = [r for r in plan if r["task"] in args.tasks]
    if args.episodes:
        plan = [r for r in plan if r["episode"] in args.episodes]
    out_root = Path(args.out_root) if args.out_root else STAGE
    work = plan[args.shard::args.num_shards]
    log = BENCH_OUT / "_logs" / f"robocasa_export.shard{args.shard:03d}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        for row in work:
            done = all((out_root / rc.source_id(row["task"], row["episode"], c) / "source.json").exists()
                       for c in row["cameras"])
            if done and not args.overwrite:
                continue
            t0 = time.time()
            try:
                res = rc.export_episode(row, CACHE, out_root, size=args.size, max_frames=args.max_frames)
                rec = {"task": row["task"], "episode": row["episode"], "ok": True, "sources": res.source_ids,
                       "alignment": res.alignment, "seconds": round(time.time() - t0, 1)}
            except Exception as e:  # keep going; failures are listed in the log
                rec = {"task": row["task"], "episode": row["episode"], "ok": False, "error": repr(e),
                       "trace": traceback.format_exc()[-2000:]}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: v for k, v in rec.items() if k != "trace"}), flush=True)
    return 0


def cmd_finalize(args) -> int:
    plan = load_json(PLAN)["episodes"]
    by_task: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    staged: dict[tuple[str, int], dict[str, Path]] = {}
    reasons = {}
    for row in plan:
        dirs = {}
        for cam in row["cameras"]:
            sid = rc.source_id(row["task"], row["episode"], cam)
            for base in (SOURCES_OUT, STAGE):     # smoke-test exports were written straight to sources/
                if (base / sid / "source.json").exists() and not (base / sid / "source.json").is_symlink():
                    dirs[cam] = base / sid
                    if base == STAGE:
                        break
        if set(dirs) != set(row["cameras"]):
            reasons[(row["task"], row["rank"])] = "not exported"
            by_task[row["task"]].append((row["rank"], False))
            continue
        recs = {c: json.loads((d / "source.json").read_text()) for c, d in dirs.items()}
        ok, why = rc.episode_valid(recs)
        reasons[(row["task"], row["rank"])] = why
        by_task[row["task"]].append((row["rank"], ok))
        staged[(row["task"], row["rank"])] = dirs
    tiers = rc.assign_tiers(by_task)
    summary = []
    for row in plan:
        key = (row["task"], row["rank"])
        tier = tiers.get(key, "rejected")
        summary.append({"task": row["task"], "episode": row["episode"], "rank": row["rank"], "tier": tier,
                        "reason": reasons.get(key, "")})
        if tier not in ("dense", "calibration"):
            continue
        for cam, d in staged[key].items():
            if d.parent == SOURCES_OUT:
                rec = json.loads((d / "source.json").read_text())
                rec["tier"] = tier
                (d / "source.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
            else:
                materialize(d, tier)
    # earlier direct exports into sources/ that did not make the final cut stay on disk but are marked
    for s in summary:
        if s["tier"] in ("dense", "calibration"):
            continue
        for cam in rc.TASKS[s["task"]][2] and ("left", "right", "wrist") or ("left", "right"):
            p = SOURCES_OUT / rc.source_id(s["task"], s["episode"], cam) / "source.json"
            if p.exists() and not p.is_symlink():
                rec = json.loads(p.read_text())
                rec.setdefault("extra", {})["excluded"] = f"not selected at finalize ({s['tier']}: {s['reason']})"
                p.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    doc = load_json(PLAN)
    doc["final"] = summary
    dump_json(doc, PLAN)
    calib_path = PLAN.parent / "sources_calibration.json"
    cal = load_json(calib_path) if calib_path.exists() else {
        "version": 1, "description": "W4 calibration sources for W3 (disjoint from eval sources).", "sources": {}}
    by_ep = {(r["task"], r["episode"]): r["cameras"] for r in plan}
    cal["sources"]["robocasa"] = sorted(rc.source_id(s["task"], s["episode"], c) for s in summary
                                        if s["tier"] == "calibration" for c in by_ep[(s["task"], s["episode"])])
    dump_json(cal, calib_path)
    counts = defaultdict(lambda: defaultdict(int))
    for s in summary:
        counts[s["task"]][s["tier"]] += 1
    for t, c in counts.items():
        print(t, dict(c))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--tasks", nargs="*")
    b = sub.add_parser("export")
    b.add_argument("--tasks", nargs="*")
    b.add_argument("--episodes", nargs="*", type=int)
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--num-shards", type=int, default=1)
    b.add_argument("--size", type=int, default=480)
    b.add_argument("--max-frames", type=int)
    b.add_argument("--out-root")
    b.add_argument("--overwrite", action="store_true")
    sub.add_parser("finalize")
    args = p.parse_args()
    return {"plan": cmd_plan, "export": cmd_export, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
