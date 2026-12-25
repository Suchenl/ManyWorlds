"""Pick a pilot subset of a requests manifest: ``--per-group`` units per embodiment group, one unit per
source, cycling over the (family, variant) cells so every group covers all cells as evenly as possible.

    python scripts/dataset/select_pilot.py --manifest outputs/dataset/plans/requests_manifest_v2.jsonl \
        --sources-manifest outputs/dataset/sources_manifest.jsonl --per-group 16 --out outputs/dataset/plans/pilot.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sources-manifest", required=True)
    ap.add_argument("--per-group", type=int, default=16)
    ap.add_argument("--seed", default="pilot-v1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    group = {}
    for l in Path(a.sources_manifest).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            group[r["source_id"]] = r["group"]
    by_cell: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for l in Path(a.manifest).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("skip"):
            continue
        by_cell[group[r["source_id"]]][r["request_id"]].append(r)

    picked = []
    for g in sorted(by_cell):
        cells = sorted(by_cell[g], key=lambda c: h(f"{a.seed}:{g}:{c}"))
        for c in cells:
            by_cell[g][c].sort(key=lambda r: h(f"{a.seed}:{r['unit_id']}"))
        used, out, i = set(), [], 0
        while len(out) < a.per_group and any(by_cell[g][c] for c in cells):
            c = cells[i % len(cells)]
            i += 1
            while by_cell[g][c]:
                r = by_cell[g][c].pop(0)
                if r["source_id"] not in used:
                    used.add(r["source_id"])
                    out.append(r)
                    break
        picked += out

    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    stats = {"units": len(picked),
             "groups": Counter(group[r["source_id"]] for r in picked),
             "cells": Counter(r["request_id"] for r in picked),
             "request_source": Counter(r["request_source"] for r in picked)}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: (v if k == "units" else dict(v)) for k, v in stats.items()}))


if __name__ == "__main__":
    main()
