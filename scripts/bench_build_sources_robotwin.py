#!/usr/bin/env python
"""Build the RoboTwin 2.0 broad tier (+ RoboTwin calibration sources).

    plan      -> configs/bench/sources_robotwin.json (11 configs x 20 tasks + 2 calibration jobs/config)
    collect   -> outputs/bench/_staging/robotwin_raw/<job_id>/w4_frames.{npz,json}
                 (robotwin-collection-rt13c3c47 env, GPU, remote; sharded)
    export    -> outputs/bench/_staging/robotwin/<source_id>/ (GT, CPU; any env with imageio)
    finalize  -> outputs/bench/sources/<source_id> symlinks, feasibility table in the plan json,
                 RoboTwin part of configs/bench/sources_calibration.json

Articulated extension (PartNet-Mobility doors / lids / drawers, robotwin_art):
    plan-art      -> "articulated_extension" section of the same plan json (frozen "jobs" untouched)
    collect/export --art -> same raw / staging dirs, articulated jobs only
    finalize-art  -> symlinks + "articulated_extension.final" (per-instance feasibility)

Collection must run with cwd = RoboTwin root; the script chdirs there itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.sources import robotwin as rt  # noqa: E402
from manyworlds.bench.sources.common import CONFIG_DIR, dump_json, load_json, materialize, rel  # noqa: E402

PLAN = CONFIG_DIR / "sources_robotwin.json"
CALIB = CONFIG_DIR / "sources_calibration.json"
LOGS = REPO / "outputs" / "bench" / "_logs"


def _jobs(args) -> list[dict]:
    plan = load_json(PLAN)
    jobs = plan.get("articulated_extension", {}).get("jobs", []) if getattr(args, "art", False) else plan["jobs"]
    if args.configs:
        jobs = [j for j in jobs if j["config"] in args.configs]
    if args.tasks:
        jobs = [j for j in jobs if j["task"] in args.tasks]
    if args.job_ids:
        jobs = [j for j in jobs if j["job_id"] in args.job_ids]
    if getattr(args, "pending_only", False):
        jobs = [j for j in jobs if not (rt.RAW / j["job_id"] / "w4_frames.json").exists()
                and not (rt.RAW / j["job_id"] / "w4_infeasible.json").exists()]
    # interleave so every shard gets a mix of configs (heterogeneous planning is the slow part)
    jobs = sorted(jobs, key=lambda j: rt.stable_hash(j["job_id"]))
    return jobs[args.shard::args.num_shards]


def cmd_plan(args) -> None:
    if PLAN.exists() and "final" in load_json(PLAN):
        raise SystemExit(f"{rel(PLAN)} is finalized (frozen broad tier); refusing to re-plan")
    jobs = rt.build_plan()
    dump_json({
        "version": 1, "description": "W4 RoboTwin 2.0 broad tier plan: one trajectory per (config, task) cell; "
                                     "scene alternates and camera rotates per cell (robotwin.cell_assignment).",
        "configs": {c: rt.embodiment_arg(c) for c in rt.CONFIGS}, "tasks": rt.TASKS,
        "camera_type": rt.CAMERA_TYPE, "fps": rt.FPS, "jobs": jobs,
    }, PLAN)
    print(f"{len(jobs)} jobs -> {rel(PLAN)}")


def cmd_collect(args) -> None:
    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"robotwin_collect.shard{args.shard:03d}.jsonl"
    for job in _jobs(args):
        if not args.overwrite and ((rt.RAW / job["job_id"] / "w4_frames.json").exists()
                                   or (rt.RAW / job["job_id"] / "w4_infeasible.json").exists()):
            continue
        t0 = time.time()
        try:
            res = rt.run_job(job)
            row = {"job_id": job["job_id"], "ok": bool(res.get("ok")), "seed": res.get("seed"),
                   "tried": len(res.get("tried", [])), "n_frames": res.get("n_frames")}
        except (Exception, rt.JobTimeout) as e:
            row = {"job_id": job["job_id"], "ok": False, "error": repr(e)[:300], "trace": traceback.format_exc()[-1500:]}
        row["seconds"] = round(time.time() - t0, 1)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)


def cmd_export(args) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"robotwin_export.shard{args.shard:03d}.jsonl"
    for job in _jobs(args):
        raw = rt.RAW / job["job_id"] / "w4_frames.json"
        if not raw.exists():
            continue
        done = [rt.STAGE / rt.source_id(job, c) / "source.json" for c in job["cameras"]]
        if not args.overwrite and all(p.exists() for p in done):
            continue
        try:
            row = {"job_id": job["job_id"], "ok": True, "sources": rt.export_job(job)}
        except Exception as e:
            row = {"job_id": job["job_id"], "ok": False, "error": repr(e)[:300], "trace": traceback.format_exc()[-1500:]}
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)


def _status(job: dict) -> tuple[str, dict]:
    d = rt.RAW / job["job_id"]
    if (d / "w4_frames.json").exists():
        meta = load_json(d / "w4_frames.json")
        if not meta.get("ok"):
            return "replay_fail", meta
        staged = [rt.STAGE / rt.source_id(job, c) for c in job["cameras"]]
        if not all((s / "source.json").exists() for s in staged):
            return "not_exported", meta
        return "ok", meta
    if (d / "w4_infeasible.json").exists():
        return "infeasible", load_json(d / "w4_infeasible.json")
    return "pending", {}


def cmd_finalize(args) -> None:
    plan = load_json(PLAN)
    table: dict[str, dict[str, str]] = defaultdict(dict)
    counts, calib, broad = Counter(), [], []
    for job in plan["jobs"]:
        st, meta = _status(job)
        counts[(job["tier"], st)] += 1
        if job["tier"] == "broad":
            table[job["config"]][job["task"]] = st
        if st != "ok":
            continue
        for cam in job["cameras"]:
            sid = rt.source_id(job, cam)
            staged = rt.STAGE / sid
            src = load_json(staged / "source.json")
            # wrist views legitimately show little or no robot; only a robot-free head view is broken
            if cam == "head" and src["extra"]["robot_mask_fraction_mean"] < rt.ROBOT_VISIBLE_MIN:
                counts[(job["tier"], "rejected_no_robot")] += 1
                continue
            if src["task_sentence"] == job["task"].replace("_", " "):   # exported before task_sentence()
                src["task_sentence"] = rt.task_sentence(job["task"])
                dump_json(src, staged / "source.json")
            visible = src["extra"]["robot_mask_fraction_mean"] >= rt.ROBOT_VISIBLE_MIN
            counts[(job["tier"], f"{cam}:robot_visible={visible}")] += 1
            materialize(staged, job["tier"], extra={"robot_visible": visible})
            (calib if job["tier"] == "calibration" else broad).append(sid)
    plan["final"] = {
        "broad_sources": sorted(broad), "calibration_sources": sorted(calib),
        "status_counts": {f"{t}:{s}": n for (t, s), n in sorted(counts.items())},
        "feasibility": table,
    }
    dump_json(plan, PLAN)
    cal = load_json(CALIB) if CALIB.exists() else {"version": 1, "description": "W4 calibration sources for W3 "
                                                   "(disjoint from eval sources).", "sources": {}}
    cal["sources"]["robotwin"] = sorted(calib)
    dump_json(cal, CALIB)
    print(json.dumps(plan["final"]["status_counts"], indent=1))
    print(f"broad={len(broad)} calibration={len(calib)}")


# round 2 raised the quotas of the categories with headroom (append-only; round-1 jobs are kept verbatim)
ART_PER_CATEGORY = {"Microwave": 8, "Oven": 9, "Refrigerator": 8, "Dishwasher": 12, "WashingMachine": 4, "Safe": 6,
                    "StorageFurniture": 41, "Box": 6, "TrashCan": 13, "Laptop": 11, "Kettle": 4}


def cmd_plan_art(args) -> None:
    from manyworlds.bench.sources import robotwin_art as ra

    rows = ra.index_zips()
    plan = load_json(PLAN)
    old = plan.get("articulated_extension", {})
    if args.overwrite:
        old = {}
    # append-only: planned jobs are kept verbatim; new instances only fill the remaining per-category quota
    kept = old.get("jobs", [])
    have = Counter(j["art"]["category"] for j in kept)
    planned = {j["art"]["model_id"] for j in kept}
    quota = {c: n - have[c] for c, n in ART_PER_CATEGORY.items() if n > have[c]}
    pool = {m: r for m, r in rows.items() if m not in planned}
    insts = ra.select_instances(pool, quota)
    jobs = kept + ra.build_art_plan(insts, list(rt.CONFIGS), offset=len(kept))
    plan["articulated_extension"] = {
        "description": "W4-art: PartNet-Mobility articulated instances (doors / lids / drawers) opened by the "
                       "RoboTwin expert planner with simulator-derived grasp frames (robotwin_art). One job per "
                       "instance; configs cycle; scene alternates and camera rotates as in the frozen broad tier.",
        "asset_root": str(ra.PM_ROOT), "instance_rule": ra.POOL_RULE,
        "excluded": "instances shipped with RoboTwin (assets/objects/*/<id>)",
        "per_category_request": ART_PER_CATEGORY,
        "indexed_instances": len(rows), "jobs": jobs,
        **({"final": old["final"]} if "final" in old else {}),
    }
    dump_json(plan, PLAN)
    print(f"{len(jobs)} articulated jobs ({len(jobs) - len(kept)} new) from {len(rows)} indexed instances:",
          dict(Counter(f"{j['art']['category']}:{j['art']['kind']}" for j in jobs)))


def cmd_finalize_art(args) -> None:
    plan = load_json(PLAN)
    sec = plan["articulated_extension"]
    counts, sources, table = Counter(), [], {}
    for job in sec["jobs"]:
        st, meta = _status(job)
        a = job["art"]
        counts[st] += 1
        table[job["job_id"]] = {"status": st, "config": job["config"], "category": a["category"], "kind": a["kind"],
                                "model_id": a["model_id"], "seeds_tried": len(meta.get("tried", []))}
        if st != "ok":
            continue
        for cam in job["cameras"]:
            sid = rt.source_id(job, cam)
            staged = rt.STAGE / sid
            src = load_json(staged / "source.json")
            if cam == "head" and src["extra"]["robot_mask_fraction_mean"] < rt.ROBOT_VISIBLE_MIN:
                counts["rejected_no_robot"] += 1
                continue
            if src["extra"].get("part_visible_fraction", 0.0) < 0.5:
                counts["rejected_part_not_visible"] += 1
                table[job["job_id"]]["status"] = "rejected_part_not_visible"
                continue
            visible = src["extra"]["robot_mask_fraction_mean"] >= rt.ROBOT_VISIBLE_MIN
            counts[f"{cam}:robot_visible={visible}"] += 1
            materialize(staged, job["tier"], extra={"robot_visible": visible, "source_set": "w4_articulated"})
            sources.append(sid)
    sec["final"] = {"sources": sorted(sources), "status_counts": dict(sorted(counts.items())),
                    "by_category": dict(Counter(table[j]["category"] for j in table if table[j]["status"] == "ok")),
                    "feasibility": table}
    dump_json(plan, PLAN)
    print(json.dumps(sec["final"]["status_counts"], indent=1))
    print(f"articulated sources={len(sources)}", sec["final"]["by_category"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("plan-art").add_argument("--overwrite", action="store_true")
    sub.add_parser("finalize-art")
    for name in ("collect", "export"):
        p = sub.add_parser(name)
        p.add_argument("--art", action="store_true", help="articulated_extension jobs instead of the frozen plan")
        p.add_argument("--configs", nargs="*")
        p.add_argument("--tasks", nargs="*")
        p.add_argument("--job-ids", nargs="*")
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--pending-only", action="store_true", help="shard only jobs without a collect result")
    sub.add_parser("finalize")
    args = ap.parse_args()
    {"plan": cmd_plan, "collect": cmd_collect, "export": cmd_export, "finalize": cmd_finalize,
     "plan-art": cmd_plan_art, "finalize-art": cmd_finalize_art}[args.cmd](args)


if __name__ == "__main__":
    main()
