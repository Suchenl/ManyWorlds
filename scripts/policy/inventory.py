#!/usr/bin/env python3
"""Per-task inventory for the RoboTwin policy experiment: official demos, production ALOHA sources, renders and
gate verdicts (v7 / v8). Reads known files only (manifests, gate jsonl, per-source dirs); no directory walks
of the generation trees.

    python scripts/policy/inventory.py [--tasks all|<t> ...] [--out <W_POL>/inventory.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(C.TASKS) + list(C.RESERVE_TASKS))
    ap.add_argument("--out", default=str(C.W_POL / "inventory.json"))
    args = ap.parse_args()
    if args.tasks == ["all"]:
        args.tasks = sorted(p.name for p in C.UNPACKED.iterdir() if (p / f"{C.EMB_DIR}_clean_50").is_dir())
    tasks = set(args.tasks)

    prod_src: dict[tuple, set] = collections.defaultdict(set)
    units_by_src: dict[str, set] = collections.defaultdict(set)
    for mf in ("manifest.jsonl", "manifest_pf.jsonl", "manifest_v3_new.jsonl"):
        for r in C.read_jsonl(C.PROD / mf):
            m = C.parse_source(r["source_id"])
            if m and m["task"] in tasks:
                prod_src[(m["task"], m["scene"])].add(r["source_id"])
                units_by_src[r["source_id"]].add(r["unit_id"])
    for r in C.read_jsonl(C.W_POL / "manifest.jsonl"):
        m = C.parse_source(r["source_id"])
        if m and m["task"] in tasks:
            prod_src[(m["task"], "clean_policy_ws")].add(r["source_id"])
            units_by_src[r["source_id"]].add(r["unit_id"])

    gates = {}
    for p in C.gate_files():
        g = collections.defaultdict(collections.Counter)
        for r in C.read_jsonl(p):
            m = C.parse_source(r["unit"].split("__")[0])
            if m and m["task"] in tasks:
                g[(m["task"], m["scene"])][r["status"]] += 1
        gates[p.name] = g

    out = {"tasks": {}, "gate_files": [str(p) for p in C.gate_files()]}
    for t in sorted(tasks):
        cd, rd = C.clean_dir(t), C.rand_dir(t)
        n_clean = len(list((cd / "data").glob("episode*.hdf5"))) if cd.is_dir() else 0
        n_rand = len(list((rd / "data").glob("episode*.hdf5"))) if rd.is_dir() else 0
        clean_src = sorted(prod_src[(t, "clean")] | prod_src[(t, "clean_policy_ws")])
        v8_files = 0
        for sid in clean_src:
            for u in units_by_src[sid]:
                v8_files += sum((C.PROD / "motion_v8" / run / f"{u}.json").exists() for run in C.PROD_RUNS)
        out["tasks"][t] = {
            "official_clean_50": n_clean, "official_randomized_500": n_rand,
            "prod_clean_sources": clean_src, "n_prod_clean_sources": len(clean_src),
            "n_prod_randomized_sources": len(prod_src[(t, "randomized")]),
            "n_planned_units_clean": sum(len(units_by_src[s]) for s in clean_src),
            "gate_clean": {k: dict(v[(t, "clean")]) for k, v in gates.items()},
            "motion_v8_result_files_clean": v8_files,
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for t, d in out["tasks"].items():
        print(f"{t:22s} official clean={d['official_clean_50']} rand={d['official_randomized_500']} | prod clean src="
              f"{d['n_prod_clean_sources']} units={d['n_planned_units_clean']} v8 files={d['motion_v8_result_files_clean']}"
              f" | gate {d['gate_clean']}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
