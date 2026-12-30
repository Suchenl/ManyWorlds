#!/usr/bin/env python3
"""Requests manifest of the policy renders: per demo exactly the families with a RoboTwin eval counterpart,
lighting x2, scene x2, material x1, clutter x1 (mw_policy_common.FAMILY_COUNTS), library requests only.

A family with 2 units takes 2 distinct variants; variants rotate over demos (Latin-square style, like
manyworlds.dataset.requests.schedule) so each (family, variant) cell is used about equally often. Text and fidelity
question come from the request library (requests.assign with the schedule replaced); no request planner is called
(vlm_ratio 0), since object units, the only ones that need it, are not part of the recipe.

    PYTHONPATH=src <F3GS python> scripts/policy/make_requests.py [--sources <W_POL>/sources_manifest.jsonl] [--out <W_POL>/manifest.jsonl]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "src"))
from manyworlds.dataset import requests as RQ  # noqa: E402


def policy_schedule(sources: list[dict], per_source: int = 6, families: tuple[str, ...] = (),
                    seed: str = "v1") -> list[tuple[str, str, str]]:
    cells = []
    nv = len(RQ.VARIANTS)
    for i, s in enumerate(RQ.source_order(sources, seed)):
        for fi, (fam, n) in enumerate(C.FAMILY_COUNTS):
            for r in range(n):
                cells.append((s["source_id"], fam, RQ.VARIANTS[(i + fi + r) % nv]))
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=str(C.W_POL / "sources_manifest.jsonl"))
    ap.add_argument("--out", default=str(C.W_POL / "manifest.jsonl"))
    ap.add_argument("--seed", default="v1")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; pass a new --out")
    spec = importlib.util.spec_from_file_location("assign_requests", C.REPO / "scripts/dataset/assign_requests.py")
    AR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AR)
    sources = AR.load_sources(args.sources, 0)
    library = RQ.load_library(RQ.LIBRARY_PATH)
    bad = RQ.validate_library(library)
    if bad:
        raise SystemExit(f"library invalid: {bad}")
    fams = tuple(f for f, _ in C.FAMILY_COUNTS)
    RQ.schedule = policy_schedule
    rows = RQ.assign(sources, library, per_source=sum(n for _, n in C.FAMILY_COUNTS), vlm_ratio=0.0,
                     seed=args.seed, families=fams)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats = RQ.assignment_stats(rows)
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(rows)} units over {len(sources)} sources -> {out}")
    print(json.dumps(stats, ensure_ascii=False)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
