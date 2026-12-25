#!/usr/bin/env python3
"""Gate v8 motion tracking queue for ManyWorlds-Bench (CPU). Same worker / claim protocol as the production queue
(scripts/dataset/motion_v8_track.py, via scripts/bench/motion_v8_bench_track.py), but over the bench
(model, unit) pairs and into its own directory, so the v7 bench scores are left untouched:

    <F>/motion_v8/jobs.jsonl              groups {"gid", "tier", "source_id", "units": [{"run": <model>, "unit"}]}
    <F>/motion_v8/<model>/<unit>.json     motion_sym_pck03, motion_cov, ... (gate.evaluate(motion_dirs=(<F>/motion_v8,)))
    <F>/motion_v8/_src/<key>.s<k>.npz     source tracks, shared by every model (source x valid box x stride)

<F> = outputs/bench/cache/w1/pilot/full. Units: the paper pilot (outputs/tmp/bench_tables/pilot_units.json) plus every
phase of <F>/phases.json, restricted to the 8 table models and to units whose generation.json exists under
outputs/bench/generations. One group = up to --chunk units of one source (all models together, so the shared unit
sets of the tables grow source by source); later chunks of a source reuse its cached track. Tier 1 = pilot sources,
tier 2 = the rest; within a tier the first chunk of every source comes before any second chunk.

    python scripts/bench/motion_v8_bench_queue.py build
    python scripts/bench/motion_v8_bench_queue.py status [--eta]     (run on a GPU node for fresh listings)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "outputs" / "bench"
FULL = BENCH / "cache" / "w1" / "pilot" / "full"
PILOT_UNITS = REPO / "outputs" / "tmp" / "bench_tables" / "pilot_units.json"
MODELS = ["h3_sv", "vace_sv", "cosmos_transfer_sv", "robotransfer_sv_system",
          "h3_act", "animate2_act", "cosmos_predict2_base_act", "anchordream_act"]


def candidates() -> tuple[set, set]:
    pilot = {(m, u) for m, us in json.loads(PILOT_UNITS.read_text()).items() for u in us if m in MODELS}
    rest = set()
    for plan in json.loads((FULL / "phases.json").read_text()).values():
        rest |= {(m, u) for m, us in plan.items() if m in MODELS for u in us}
    return pilot, rest - pilot


def build(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pilot, rest = candidates()
    cand = sorted(pilot | rest)
    with ThreadPoolExecutor(args.workers) as ex:
        ok = list(ex.map(lambda a: (BENCH / "generations" / a[0] / a[1] / "generation.json").exists(), cand))
    rows = [a for a, o in zip(cand, ok) if o]
    missing = [f"{m}/{u}" for (m, u), o in zip(cand, ok) if not o]
    pilot_src = {u.split("__")[0] for _, u in pilot}
    by_src: dict[str, list] = collections.defaultdict(list)
    for m, u in rows:
        by_src[u.split("__")[0]].append({"run": m, "unit": u})
    lines = []
    for sid, units in by_src.items():
        units.sort(key=lambda x: (x["unit"], MODELS.index(x["run"])))
        tier = 1 if sid in pilot_src else 2
        for k in range(0, len(units), args.chunk):
            ch = units[k:k + args.chunk]
            h = hashlib.sha1(json.dumps(ch).encode()).hexdigest()[:8]
            lines.append({"gid": f"t{tier}-{sid}-c{k // args.chunk}-{h}", "tier": tier, "source_id": sid,
                          "chunk": k // args.chunk, "units": ch})
    lines.sort(key=lambda g: (g["tier"], g["chunk"], hashlib.sha1(g["source_id"].encode()).hexdigest()))
    jobs = out / "jobs.jsonl"
    tmp = jobs.with_name(f"jobs.jsonl.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(g) + "\n" for g in lines))
    os.replace(tmp, jobs)
    summary = {"pairs": len(rows), "groups": len(lines), "sources": len(by_src), "missing_generation": len(missing),
               "by_model": dict(collections.Counter(m for m, _ in rows)),
               "by_tier": dict(collections.Counter(g["tier"] for g in lines for _ in g["units"])),
               "chunk": args.chunk, "built": time.strftime("%F %T")}
    (out / "jobs_summary.json").write_text(json.dumps({**summary, "missing_examples": missing[:20]}, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


def status(args) -> int:
    out = Path(args.out)
    groups = [json.loads(x) for x in (out / "jobs.jsonl").read_text().splitlines() if x.strip()]
    want = collections.Counter(u["run"] for g in groups for u in g["units"])
    done, recent, now = collections.Counter(), [], time.time()
    srcs_done = set()
    for run in want:
        d = out / run
        if not d.is_dir():
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".json"):
                    done[run] += 1
                    if args.eta and now - e.stat().st_mtime < 3600:
                        recent.append(1)
    errs = {r: len(os.listdir(out / "_errors" / r)) if (out / "_errors" / r).is_dir() else 0 for r in want}
    claims = out / f"_claims_{args.tag}"
    n_claim = len(os.listdir(claims)) if claims.is_dir() else 0
    n_done_g = sum((claims / g["gid"] / "done").exists() for g in groups) if args.groups else None
    print(f"{'model':26s} {'done':>6s} / {'total':>6s}  errors")
    for r in MODELS:
        if r in want:
            print(f"{r:26s} {done[r]:6d} / {want[r]:6d}  {errs[r]}")
    td, tw = sum(done.values()), sum(want.values())
    print(f"all {td}/{tw}  groups claimed {n_claim}/{len(groups)}" + (f" done {n_done_g}" if args.groups else ""))
    for n in ("STOP", "_drained"):
        if (out / n).exists():
            print(f"{n}: {(out / n).read_text().strip()!r}")
    ys = sorted(p.name for p in out.glob("_yield_*"))
    if ys:
        print("yield:", {y[7:]: (out / y).read_text().split()[0] for y in ys})
    if args.eta and recent:
        print(f"last hour {len(recent)} units; ETA {(tw - td) / len(recent):.1f} h at that rate")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "status"])
    ap.add_argument("--out", default=str(FULL / "motion_v8"))
    ap.add_argument("--chunk", type=int, default=8, help="build: max units per group")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--tag", default="a", help="status: claims tag")
    ap.add_argument("--eta", action="store_true", help="status: throughput from result mtimes")
    ap.add_argument("--groups", action="store_true", help="status: count finished groups (stats every claim)")
    args = ap.parse_args()
    return {"build": build, "status": status}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
