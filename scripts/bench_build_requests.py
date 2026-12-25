#!/usr/bin/env python
"""Freeze the 15 edit requests and assign them to evaluation sources.

    configs/bench/requests_v1.json     15 EditRequests + digest (frozen before any model runs)
    outputs/bench/requests.jsonl       same, one EditRequest per line
    outputs/bench/assignments.jsonl    {source_id, request_id, tier, domain}: dense 15/source, broad 5/source
                                       (W4 core domains only)
    outputs/bench/assignments_all.jsonl  core rows + W4-articulated rows (extend_assignments: core rows fixed,
                                       balanced jointly) + W4b rows copied from configs/bench/assignments_extra.jsonl
    configs/bench/kling_spotcheck.json 50 (source, request) cells for Kling web manual spot-check

``--requests-only`` writes the first two files without touching assignments. Re-running on the same
sources is deterministic; an existing requests_v1.json with a different digest is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import requests as rq  # noqa: E402
from manyworlds.bench.schema import write_jsonl  # noqa: E402
from manyworlds.bench.sources.common import CONFIG_DIR, SOURCES_OUT, dump_json, load_gt, rel  # noqa: E402

BENCH = REPO / "outputs" / "bench"
REQ_CFG = CONFIG_DIR / "requests_v1.json"
KLING = CONFIG_DIR / "kling_spotcheck.json"
EXTRA_ASSIGN = CONFIG_DIR / "assignments_extra.jsonl"
CORE_SET, EXTRA_SET, ART_SET = "w4_core", "w4b_extra", "w4_articulated"


def load_sources() -> list[dict]:
    out = []
    for p in sorted(SOURCES_OUT.glob("*/source.json")):
        s = json.loads(p.read_text())
        if s.get("extra", {}).get("excluded"):
            continue
        out.append(s)
    return out


def write_requests(force: bool) -> list:
    reqs = rq.build_requests()
    digest = rq.requests_digest(reqs)
    if REQ_CFG.exists() and not force:
        old = json.loads(REQ_CFG.read_text())
        if old.get("digest") != digest:
            raise SystemExit(f"{rel(REQ_CFG)} is frozen with digest {old.get('digest')}; refusing to overwrite "
                             f"with {digest} (use --force only before any model has run)")
    dump_json({"version": 1, "digest": digest, "families": list(rq.FAMILIES), "strengths": list(rq.STRENGTHS),
               "realism_clause": rq.REALISM_CLAUSE, "requests": [asdict(r) for r in reqs]}, REQ_CFG)
    write_jsonl(reqs, BENCH / "requests.jsonl")
    print(f"15 requests (digest {digest}) -> {rel(REQ_CFG)}, {rel(BENCH / 'requests.jsonl')}")
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    write_requests(args.force)
    if args.requests_only:
        return
    sources = load_sources()
    # W4b sources keep their own frozen Latin-square rows (configs/bench/assignments_extra.jsonl);
    # re-assigning them here would give the same source two different request sets.
    extra = [s for s in sources if s.get("extra", {}).get("source_set") == EXTRA_SET]
    art = [s for s in sources if s.get("extra", {}).get("source_set") == ART_SET]
    ev = [s for s in sources if s["tier"] in ("dense", "broad")
          and s.get("extra", {}).get("source_set") not in (EXTRA_SET, ART_SET)]
    rows = rq.build_assignments(ev)
    for r in rows:
        r["source_set"] = CORE_SET
    write_jsonl(rows, BENCH / "assignments.jsonl")
    # articulated extension: new rows only, balanced jointly with the unchanged core rows
    art_rows = rq.extend_assignments(ev, rows, art)
    for r in art_rows:
        r["source_set"] = ART_SET
    extra_rows = [json.loads(l) for l in EXTRA_ASSIGN.read_text().splitlines() if l.strip()] \
        if EXTRA_ASSIGN.exists() else []
    extra_ids = {s["source_id"] for s in extra}
    assigned_extra = {r["source_id"] for r in extra_rows}
    kept_extra = [r for r in extra_rows if r["source_id"] in extra_ids]
    all_rows = rows + art_rows + kept_extra
    write_jsonl(all_rows, BENCH / "assignments_all.jsonl")
    stats = {
        "w4b_extra": {"sources": len(extra), "rows": len(kept_extra),
                      "sources_without_rows": sorted(extra_ids - assigned_extra),
                      "rows_without_source": len(assigned_extra - extra_ids)},
        "w4_articulated": {"sources": len(art), "rows": len(art_rows),
                           "by_request": dict(sorted(Counter(r["request_id"] for r in art_rows).items())),
                           "broad_balance_core_plus_articulated": rq.balance_report(ev + art, rows + art_rows)},
        "sources_by_domain_tier": {f"{d}:{t}": n for (d, t), n in sorted(Counter((s["domain"], s["tier"]) for s in ev).items())},
        "assignments_by_domain": dict(Counter(r["domain"] for r in rows)),
        "assignments_by_request": dict(sorted(Counter(r["request_id"] for r in rows).items())),
        "broad_balance": rq.balance_report(ev, rows),
    }
    by = {s["source_id"]: s for s in sources}
    cells = []
    for s, rid in rq.pick_kling(ev, rows):
        gt = load_gt(Path(s["gt_path"]), s["width"])
        a, b = rq.clip_window(gt["contact"], s["fps"], s["num_frames"])
        cells.append({"source_id": s["source_id"], "request_id": rid, "domain": s["domain"], "task": s["task"],
                      "config": s["extra"].get("config", s["embodiment"]), "camera": s["camera"],
                      "heterogeneous": bool(s["extra"].get("heterogeneous", False)),
                      "start_frame": a, "end_frame": b, "start_s": round(a / s["fps"], 2),
                      "end_s": round(b / s["fps"], 2), "video_path": s["video_path"]})
    dump_json({"version": 1, "description": "Kling web manual spot-check: (source, request) cells; upload the clip "
               "[start_s, end_s) (<= 10 s, keeps the grasp/contact segment) with the request text.",
               "requests_file": rel(REQ_CFG), "counts": dict(Counter(c["domain"] for c in cells)),
               "cells": cells}, KLING)
    stats["kling"] = {"cells": len(cells), **dict(Counter(c["domain"] for c in cells)),
                      "robotwin_heterogeneous": sum(c["heterogeneous"] for c in cells if c["domain"] == "robotwin")}
    dump_json(stats, BENCH / "assignments_stats.json")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
