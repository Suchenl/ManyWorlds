#!/usr/bin/env python3
"""Gate v8 motion queue for the production workspace <W> (CPU; run on a GPU node, the dev machine's ceph client
caches directory listings). Workers: scripts/dataset/motion_v8_track.py; launcher: scripts/dataset/prod/motion_v8_fill.sh.

    build     <W>/motion_v8/jobs.jsonl: every attempt of every set below, one group per (tier, source) so the source
              track is computed once per group. Tier 1 = existing attempts whose v7 verdict depends only on the motion
              check (accepted, or rejected by pck alone); tier 2 = v3 (h3_sv_turbo, manifest_v3_new) generations;
              tier 3 = the remaining existing attempts (rejected / unscored by another check). Re-runnable: finished
              units are skipped by the workers, and a group whose unit list changed gets a new id.
    status    results / errors / claims per run and an ETA from the recent worker throughput.
    fallback  units of a --skip-tracker run that need the v7 tracker pass (no usable v8 motion keys) -> units file.

    python scripts/dataset/motion_v8_queue.py build --root <W> [--no-v3]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.release.gate import evaluate  # noqa: E402

NR_RUNS = ["h3_sv_turbo", "h3_sv_turbo_s1", "h3_sv_turbo_s2"]
SETS = {  # name: (manifest relative to <W>, runs, tier when the verdict does not decide it)
    "nr": ("tmp/manifest_nonrisky.jsonl", NR_RUNS, None),
    "pf": ("manifest_pf.jsonl", ["h3_sv_turbo_pf"], None),
    "v3": ("manifest_v3_new.jsonl", ["h3_sv_turbo"], 2),
}
MOTION_KEY = "pck_0.05"


def manifest_units(path: Path) -> list[tuple[str, str]]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("skip"):
                out.append((f"{r['source_id']}__{r['request_id']}", r["family"]))
    return out


def tier_of(root: Path, run: str, unit: str, family: str) -> int:
    res = evaluate(run, unit, family, extra_score_dirs=(root / "scores",), require_view=True, require_edit=True,
                   motion="v7")
    if res.status == "accepted" or (res.status == "rejected" and set(res.failed) <= {MOTION_KEY}):
        return 1
    return 3


def build(args) -> int:
    root = Path(args.root)
    out = root / "motion_v8"
    out.mkdir(parents=True, exist_ok=True)
    cand = []   # (set, run, unit, family, fixed tier)
    for name, (man, runs, tier) in SETS.items():
        if name == "v3" and args.no_v3:
            continue
        for unit, fam in manifest_units(root / man):
            cand += [(name, run, unit, fam, tier) for run in runs]
    print(f"[queue] {len(cand)} candidate attempts", flush=True)
    cache_f = out / "tiers_existing.json"   # the existing runs are scored and finished: their tiers do not change
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}

    def one(c):
        name, run, unit, fam, tier = c
        if tier is None and f"{run}/{unit}" in cache:
            return (cache[f"{run}/{unit}"], run, unit, name)
        d = root / "generations" / run / unit
        if not (d / "generation.json").exists():
            return None
        if tier is not None:   # a run still generating: canonical.json is written after a successful unit
            return (tier, run, unit, name) if (d / "canonical.json").exists() else None
        return (tier_of(root, run, unit, fam), run, unit, name)

    with ThreadPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(one, cand) if r is not None]
    cache.update({f"{run}/{unit}": t for t, run, unit, name in rows if name != "v3"})
    cache_f.write_text(json.dumps(cache))
    grp: dict[tuple[int, str], list] = collections.defaultdict(list)
    for tier, run, unit, _ in rows:
        grp[(tier, unit.split("__")[0])].append({"run": run, "unit": unit})
    lines = []
    for (tier, sid), units in grp.items():
        units.sort(key=lambda u: (u["run"], u["unit"]))
        h = hashlib.sha1(json.dumps(units).encode()).hexdigest()[:8]
        lines.append({"gid": f"t{tier}-{sid}-{h}", "tier": tier, "source_id": sid, "units": units})
    # spread sources of one dataset across workers: order by tier, then by a hash of the source id
    lines.sort(key=lambda g: (g["tier"], hashlib.sha1(g["source_id"].encode()).hexdigest()))
    jobs = out / "jobs.jsonl"
    tmp = jobs.with_name(f"jobs.jsonl.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(g) + "\n" for g in lines))
    os.replace(tmp, jobs)
    st = collections.Counter((r[3], r[0]) for r in rows)
    summary = {"attempts": len(rows), "groups": len(lines), "by_set_tier": {f"{k[0]}/t{k[1]}": v for k, v in sorted(st.items())},
               "built": time.strftime("%F %T")}
    (out / "jobs_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


def status(args) -> int:
    root = Path(args.root)
    out = root / "motion_v8"
    groups = [json.loads(x) for x in (out / "jobs.jsonl").read_text().splitlines() if x.strip()]
    want = collections.Counter()
    for g in groups:
        for u in g["units"]:
            want[(g["tier"], u["run"])] += 1
    done, recent = collections.Counter(), []
    now = time.time()
    runs = sorted({u["run"] for g in groups for u in g["units"]})
    have = {}
    for run in runs:
        d = out / run
        have[run] = set()
        if d.is_dir():
            with os.scandir(d) as it:
                for e in it:
                    if e.name.endswith(".json"):
                        have[run].add(e.name[:-5])
                        if args.eta:
                            m = e.stat().st_mtime
                            if now - m < 3600:
                                recent.append(m)
    for g in groups:
        for u in g["units"]:
            if u["unit"] in have[u["run"]]:
                done[(g["tier"], u["run"])] += 1
    errs = {}
    for run in runs:
        d = out / "_errors" / run
        errs[run] = len(os.listdir(d)) if d.is_dir() else 0
    print(f"{'tier/run':28s} {'done':>7s} / {'total':>7s}")
    for k in sorted(want):
        print(f"t{k[0]} {k[1]:25s} {done[k]:7d} / {want[k]:7d}")
    td, tw = sum(done.values()), sum(want.values())
    print(f"all {td}/{tw}  errors {sum(errs.values())} {errs}")
    if args.eta and recent:
        rate = len(recent) / 3600.0
        print(f"last hour {len(recent)} units ({rate * 3600:.0f}/h); ETA {(tw - td) / max(rate, 1e-9) / 3600:.1f} h")
    return 0


def tierdone(args) -> int:
    """exit 0 when every group with tier <= --tier is marked done under _claims_<tag>."""
    out = Path(args.root) / "motion_v8"
    groups = [json.loads(x) for x in (out / "jobs.jsonl").read_text().splitlines() if x.strip()]
    left = [g["gid"] for g in groups if g["tier"] <= args.tier
            and not (out / f"_claims_{args.tag}" / g["gid"] / "done").exists()]
    print(f"[tierdone] tier<={args.tier}: {len(left)} groups not done")
    return 1 if left else 0


def fallback(args) -> int:
    root = Path(args.root)
    units = [u for u in manifest_units(root / args.manifest)
             if (root / "generations" / args.run / u[0] / "generation.json").exists()]

    def one(u):
        res = evaluate(args.run, u[0], u[1], extra_score_dirs=(root / "scores",), require_view=True,
                       require_edit=True, motion="v8", motion_dirs=(root / "motion_v8",))
        return u[0] if res.sources.get("motion") == "pending_v7_tracker" else None

    with ThreadPoolExecutor(args.workers) as ex:
        need = [u for u in ex.map(one, units) if u]
    Path(args.out).write_text("".join(u + "\n" for u in need))
    print(f"[fallback] {len(need)}/{len(units)} units need the v7 tracker pass -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "status", "tierdone", "fallback"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-v3", action="store_true", help="build: existing runs only")
    ap.add_argument("--eta", action="store_true", help="status: throughput from result mtimes (stats every file)")
    ap.add_argument("--run", default="h3_sv_turbo", help="fallback: run scored with --skip-tracker")
    ap.add_argument("--manifest", default="manifest_v3_new.jsonl", help="fallback: manifest relative to <W>")
    ap.add_argument("--out", default=None, help="fallback: units file")
    ap.add_argument("--tier", type=int, default=2, help="tierdone: highest tier that must be finished")
    ap.add_argument("--tag", default="a", help="tierdone: claims tag")
    args = ap.parse_args()
    return {"build": build, "status": status, "tierdone": tierdone, "fallback": fallback}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
