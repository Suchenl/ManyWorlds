#!/usr/bin/env python
"""Download the released AnchorDream RoboCasa LoRA and processed HDF5 subset.

Runs on the dev machine (training nodes have no internet).
"""
from __future__ import annotations

import argparse

from manyworlds.io.hf_download import snapshot

PILOT_TASKS = ("PnPCounterToSink", "PnPCounterToCab", "OpenSingleDoor")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--task", action="append", default=[])
    p.add_argument("--human-only", action="store_true")
    p.add_argument("--skip-ckpt", action="store_true")
    p.add_argument("--connections", type=int, default=24)
    args = p.parse_args()

    tasks = tuple(args.task) or PILOT_TASKS
    patterns = [f"datasets/v0.1/single_stage/*/{t}/20*/*.hdf5" for t in tasks]
    if not args.human_only:
        patterns += [f"datasets/v0.1/single_stage/*/{t}/mg/*/*.hdf5" for t in tasks]

    if not args.skip_ckpt:
        snapshot("Jay-Ye/AnchorDream-RoboCasa", args.ckpt_dir, exclude=(".*",), connections=args.connections)
    snapshot(
        "Jay-Ye/AnchorDream-RoboCasa-HDF5",
        args.data_dir,
        repo_type="dataset",
        include=tuple(patterns),
        connections=args.connections,
    )
    print("all done", tasks, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
