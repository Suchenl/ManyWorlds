#!/usr/bin/env python3
"""W8 pseudo ground truth for real-robot bench sources (DROID, RoboMIND 2.0, W4b extra).

Pipeline: LocateAnything-3B boxes -> SAM 3.1 masks -> CoWTracker keypoints -> contact / at-rest heuristics.
GPU stages run on remote nodes only (tgpu); ``list`` / ``report`` are cheap and run anywhere.

    # stage 1, LocateAnything env (transformers 4.57):
    PYTHONPATH=src:$T/pylib_la $ENVS/qwen/bin/python scripts/bench_pseudo_gt.py locate --shard 0 --num-shards 2
    # stage 2, bench metric env (W1 PYTHONPATH with sam3 + cowtracker):
    $ENVS/F3GS/bin/python scripts/bench_pseudo_gt.py build --shard 0 --num-shards 2
    python scripts/bench_pseudo_gt.py viz --ids <id> ...   # overlays -> outputs/bench/pseudo_gt/_viz/
    python scripts/bench_pseudo_gt.py report               # coverage / quality per domain
    python scripts/bench_pseudo_gt.py apply                # point source.json at merged gt, keep backups
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.pseudo_gt import common as C  # noqa: E402


def select(args) -> list[str]:
    if args.ids_file:
        args.ids = (args.ids or []) + Path(args.ids_file).read_text().split()
    ids = args.ids or C.targets(set(args.domains) if args.domains else None)
    return ids[args.shard::args.num_shards]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "locate", "build", "viz", "report", "apply", "val-sample", "val-score",
                                    "phrase-targets", "phrase", "phrase-adopt"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--ids-file")
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.cmd == "val-sample":
        from manyworlds.bench.pseudo_gt import validate

        for i in validate.sample():
            print(i)
        return
    if args.cmd in ("phrase-targets", "phrase"):
        from manyworlds.bench.pseudo_gt import vlm_phrase

        ids = args.ids or (Path(args.ids_file).read_text().split() if args.ids_file else vlm_phrase.refine_targets())
        if args.cmd == "phrase-targets":
            print("\n".join(ids))
            print(len(ids), file=sys.stderr)
            return
        out = C.BENCH_OUT / "pseudo_gt" / "_vlm_refine" / "phrases_raw.json"
        res = vlm_phrase.run(ids, out)
        C.write_json(vlm_phrase.flat(res), out.parent / "phrases.json")
        return
    if args.cmd == "phrase-adopt":
        import json

        from manyworlds.bench.pseudo_gt import vlm_phrase

        st = C.BENCH_OUT / "pseudo_gt" / "_vlm_refine"
        rows = vlm_phrase.adopt(st, json.loads((st / "phrases_raw.json").read_text()), C.OBJECTS_VLM_CFG,
                                dry_run=args.dry_run)
        C.write_json(rows, st / "adopt.json")
        n = sum(r["adopted"] for r in rows.values())
        to_good = sum(r["adopted"] and r["after"] == "good" and r["before"] != "good" for r in rows.values())
        print(f"staged {len(rows)} adopted {n} moved_to_good {to_good}")
        return
    ids = select(args)
    if args.cmd == "val-score":
        from manyworlds.bench.pseudo_gt import validate

        res = validate.run(ids)
        print({k: res["overall"][k] for k in ("n", "quality", "robot_iou_all", "good_flag_precision")})
        return
    if args.cmd == "list":
        for i in ids:
            print(i)
        print(len(ids), file=sys.stderr)
    elif args.cmd == "locate":
        from manyworlds.bench.pseudo_gt import stage_locate

        stage_locate.run(ids, overwrite=args.overwrite)
    elif args.cmd == "build":
        from manyworlds.bench.pseudo_gt import stage_build

        stage_build.run(ids, overwrite=args.overwrite)
    elif args.cmd == "viz":
        from manyworlds.bench.pseudo_gt import viz

        viz.run(ids)
    elif args.cmd == "report":
        from manyworlds.bench.pseudo_gt import report

        report.run(ids)
    elif args.cmd == "apply":
        from manyworlds.bench.pseudo_gt import report

        report.apply(ids, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
