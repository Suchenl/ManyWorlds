#!/usr/bin/env python
"""W4b extra heterogeneous broad-tier sources.

    plan     --dataset <name>                      -> configs/bench/sources_<name>.json
    export   --dataset <name> [--shard/--num-shards] -> outputs/bench/_staging/<domain>/<source_id>/
    finalize --dataset <name>                      -> outputs/bench/sources/<source_id> + "final" in the plan json
    assign                                         -> configs/bench/assignments_extra.jsonl (+ stats json)

Datasets: robocoin galaxea realsource dexora rh20t agibot table30 oxe_bridge oxe_fractal
oxe_language_table oxe_toto robomind1 libero. Plan reads only metadata (index files, info.json,
tar headers); export decodes video / replays the simulator and must run on a remote node (tgpu).
Assignment reuses W4's ``requests.latin_square_broad`` (same Latin-square rows, same objective)
over the W4b sources only.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.sources.common import CONFIG_DIR, SOURCES_OUT, dump_json, load_json, materialize, rel  # noqa: E402
from manyworlds.bench.sources_extra.base import SOURCE_SET, WORK, stage_dir  # noqa: E402

LEROBOT = ("robocoin", "galaxea", "realsource", "dexora")
OXE = ("oxe_bridge", "oxe_fractal", "oxe_language_table", "oxe_toto")
DATASETS = LEROBOT + ("rh20t", "agibot", "table30") + OXE + ("robomind1", "libero")


def module(ds: str):
    if ds in LEROBOT:
        from manyworlds.bench.sources_extra import lerobot21 as m
    elif ds in OXE:
        from manyworlds.bench.sources_extra import oxe as m
    else:
        import importlib

        m = importlib.import_module(f"manyworlds.bench.sources_extra.{ds}")
    return m


def plan_path(ds: str) -> Path:
    return CONFIG_DIR / f"sources_{ds}.json"


def cmd_plan(args) -> None:
    m = module(args.dataset)
    rows = m.select(args.dataset) if args.dataset in LEROBOT + OXE else m.select()
    strata = {k: dict(Counter(str(r.get(k)) for r in rows)) for k in ("platform", "task", "camera") if any(k in r for r in rows)}
    doc = {"version": 1, "dataset": args.dataset, "source_set": SOURCE_SET, "tier": "broad",
           "module": m.__name__, "description": (m.__doc__ or "").strip().splitlines()[0],
           "strata": strata, "episodes": rows}
    if hasattr(m, "plan_extra"):
        doc.update(m.plan_extra(rows))
    dump_json(doc, plan_path(args.dataset))
    print(f"{len(rows)} episodes -> {rel(plan_path(args.dataset))}")
    print(json.dumps(strata, indent=1)[:3000])


def cmd_export(args) -> None:
    m = module(args.dataset)
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    doc = load_json(plan_path(args.dataset))
    rows = doc["episodes"][args.shard::args.num_shards]
    if args.only:
        rows = [r for r in rows if r["source_id"] in set(args.only)]
    log = logs / f"{args.dataset}_export.shard{args.shard:03d}.jsonl"
    for r in rows:
        dom = r.get("domain", args.dataset)
        if not args.overwrite and (stage_dir(dom) / r["source_id"] / "source.json").exists():
            continue
        try:
            out = {"source_id": m.export_episode(r), "ok": True}
        except Exception as e:
            out = {"source_id": r["source_id"], "ok": False, "error": repr(e)[:300], "trace": traceback.format_exc()[-1500:]}
        with log.open("a") as f:
            f.write(json.dumps(out) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "trace"}), flush=True)


def cmd_finalize(args) -> None:
    doc = load_json(plan_path(args.dataset))
    done, missing = [], []
    for r in doc["episodes"]:
        staged = stage_dir(r.get("domain", args.dataset)) / r["source_id"]
        if (staged / "source.json").exists():
            materialize(staged, "broad")
            done.append(r["source_id"])
        else:
            missing.append(r["source_id"])
    doc["final"] = {"sources": done, "missing": missing}
    dump_json(doc, plan_path(args.dataset))
    print(f"{args.dataset}: {len(done)} sources, {len(missing)} missing")


def extra_sources() -> list[dict]:
    out = []
    for ds in DATASETS:
        p = plan_path(ds)
        if not p.exists():
            continue
        for sid in load_json(p).get("final", {}).get("sources", []):
            f = SOURCES_OUT / sid / "source.json"
            if f.exists():
                s = json.loads(f.read_text())
                if not s.get("extra", {}).get("excluded"):
                    out.append(s)
    return out


def cmd_assign(args) -> None:
    from manyworlds.bench import requests as rq
    from manyworlds.bench.schema import write_jsonl

    sources = extra_sources()
    rows = rq.build_assignments(sources)
    for r in rows:
        r["source_set"] = SOURCE_SET
    out = CONFIG_DIR / "assignments_extra.jsonl"
    write_jsonl(rows, out)
    stats = {
        "source_set": SOURCE_SET,
        "scheme": "manyworlds.bench.requests.latin_square_broad (W4), applied to W4b sources only",
        "requests_file": rel(CONFIG_DIR / "requests_v1.json"),
        "sources_by_domain": dict(Counter(s["domain"] for s in sources)),
        "sources_by_gt_kind": dict(Counter(f"{s['domain']}:{s['gt_kind']}" for s in sources)),
        "assignments": len(rows),
        "assignments_by_request": dict(sorted(Counter(r["request_id"] for r in rows).items())),
        "broad_balance": rq.balance_report(sources, rows),
    }
    dump_json(stats, CONFIG_DIR / "assignments_extra_stats.json")
    print(f"{len(sources)} sources, {len(rows)} assignments -> {rel(out)}")
    print(json.dumps(stats, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "export", "finalize", "assign"])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.cmd != "assign" and not args.dataset:
        ap.error("--dataset is required")
    {"plan": cmd_plan, "export": cmd_export, "finalize": cmd_finalize, "assign": cmd_assign}[args.cmd](args)


if __name__ == "__main__":
    main()
