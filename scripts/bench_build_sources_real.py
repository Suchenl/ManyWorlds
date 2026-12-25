#!/usr/bin/env python
"""Build the real-robot broad-tier sources (DROID calibrated, RoboMIND 2.0 tracker-pseudo).

    plan     --domain droid|robomind2   -> configs/bench/sources_<domain>.json
    export   --domain ... [--shard/--num-shards]  -> outputs/bench/_staging/<domain>/<source_id>/
    finalize --domain ...               -> outputs/bench/sources/<source_id> + summary in the plan json

Selection only draws from W2's reserved_for_eval split (manyworlds.bench.realism.pool).
Run export remotely (video decode/encode).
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

from manyworlds.bench.sources import droid, robomind2  # noqa: E402
from manyworlds.bench.sources.common import CONFIG_DIR, dump_json, load_json, materialize, rel  # noqa: E402
from manyworlds.bench.sources.pool import pool_rule  # noqa: E402

LOGS = REPO / "outputs" / "bench" / "_logs"
MOD = {"droid": droid, "robomind2": robomind2}


def plan_path(domain: str) -> Path:
    return CONFIG_DIR / f"sources_{domain}.json"


def _sid(domain: str, row: dict) -> str:
    return droid.source_id(row["episode"], row["camera"]) if domain == "droid" else \
        robomind2.source_id(row["task"], row["episode_dir"])


def cmd_plan(args) -> None:
    if args.domain == "droid":
        import json as _j

        pool = _j.loads((CONFIG_DIR / "realism_pool.json").read_text())["reserved_for_eval"]["episodes"]["droid"]
        eps = sorted(int(k.split("_")[1]) for k in pool)
        rows = droid.select(droid.scan(eps))
        strata = {"building": Counter(r["building"] for r in rows), "verb": Counter(r["verb"] for r in rows),
                  "camera": Counter(r["camera"] for r in rows), "interaction_type": Counter(r["interaction_type"] for r in rows)}
    else:
        rows = robomind2.select()
        strata = {"task": Counter(r["task"] for r in rows), "interaction_type": Counter(r["interaction_type"] for r in rows)}
    for r in rows:
        r["source_id"] = _sid(args.domain, r)
    dump_json({"version": 1, "domain": args.domain, "pool_rule": pool_rule(args.domain),
               "strata": {k: dict(v) for k, v in strata.items()}, "episodes": rows}, plan_path(args.domain))
    print(f"{len(rows)} episodes -> {rel(plan_path(args.domain))}")
    print(json.dumps({k: dict(v) for k, v in strata.items()}, indent=1))


def cmd_export(args) -> None:
    mod = MOD[args.domain]
    LOGS.mkdir(parents=True, exist_ok=True)
    rows = load_json(plan_path(args.domain))["episodes"][args.shard::args.num_shards]
    log = LOGS / f"{args.domain}_export.shard{args.shard:03d}.jsonl"
    for r in rows:
        if not args.overwrite and (mod.STAGE / r["source_id"] / "source.json").exists():
            continue
        try:
            out = {"source_id": mod.export_episode(r), "ok": True}
        except Exception as e:
            out = {"source_id": r["source_id"], "ok": False, "error": repr(e)[:300], "trace": traceback.format_exc()[-1200:]}
        with log.open("a") as f:
            f.write(json.dumps(out) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "trace"}), flush=True)


def cmd_finalize(args) -> None:
    mod = MOD[args.domain]
    doc = load_json(plan_path(args.domain))
    done, missing = [], []
    for r in doc["episodes"]:
        staged = mod.STAGE / r["source_id"]
        if (staged / "source.json").exists():
            materialize(staged, "broad")
            done.append(r["source_id"])
        else:
            missing.append(r["source_id"])
    doc["final"] = {"sources": done, "missing": missing}
    dump_json(doc, plan_path(args.domain))
    print(f"{args.domain}: {len(done)} sources, {len(missing)} missing")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "export", "finalize"])
    ap.add_argument("--domain", choices=list(MOD), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"plan": cmd_plan, "export": cmd_export, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
