#!/usr/bin/env python
"""Embodiment-balanced dataset source pool (disjoint from the 1099 bench sources, per episode).

    inventory                          -> outputs/dataset/inventory.json (metadata only, cheap)
    plan --group <g>|--all             -> outputs/dataset/plans/<g>.json (candidates, bench-excluded)
    export --group <g> [--shard/--num-shards]   -> outputs/dataset/_staging/<g>/<source_id>/ (remote node)
    finalize [--group <g>]             -> outputs/dataset/sources/<source_id>/ + sources_manifest.jsonl
    pseudo_prep [--group <g>]          -> outputs/dataset/pseudo_gt_ids.txt + pseudo_gt_phrases.json (real sources)
    report                             -> manifest pseudo_gt_quality / production + outputs/dataset/pseudo_gt_summary.json

Export decodes video / replays simulators: run on a remote node (tgpu), see scripts/dataset_launch.sh.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.dataset_sources.common import DATASET_OUT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inventory", "plan", "collect", "dump", "export", "finalize", "pseudo_prep", "report", "status"])
    ap.add_argument("--group", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int, default=0, help="collect: first N candidates per group")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="export: redo only rows that left export_error.json")
    args = ap.parse_args()
    if args.cmd == "inventory":
        from manyworlds.dataset_sources import inventory

        res = inventory.run()
        DATASET_OUT.mkdir(parents=True, exist_ok=True)
        (DATASET_OUT / "inventory.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        return
    from manyworlds.dataset_sources import pipeline

    getattr(pipeline, f"cmd_{args.cmd}")(args)


if __name__ == "__main__":
    main()
