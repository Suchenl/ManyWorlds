#!/usr/bin/env python
"""Convert ManyWorlds LeRobot v2.1 datasets to robomimic-style HDF5 (data/demo_i/{actions, states, obs/...}).

  # one dataset
  python scripts/dataset_lerobot_to_hdf5.py --lerobot outputs/dataset/release_test/release/<group> --out x.hdf5
  # every dataset of an export -> <export>/hdf5/<subset>/<group>.hdf5 (video paths only)
  python scripts/dataset_lerobot_to_hdf5.py --export outputs/dataset/release_test
  # embed decoded frames as obs/rendered_image (large)
  python scripts/dataset_lerobot_to_hdf5.py --export outputs/dataset/release_test --images
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.release.hdf5 import check_hdf5, lerobot_to_hdf5  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lerobot", help="one LeRobot v2.1 dataset root")
    g.add_argument("--export", help="an export dir from dataset_export_lerobot.py (all subsets / groups)")
    ap.add_argument("--out", help="output .hdf5 (with --lerobot) or directory (with --export; default <export>/hdf5)")
    ap.add_argument("--images", action="store_true", help="store decoded frames instead of video paths")
    args = ap.parse_args()

    if args.lerobot:
        jobs = [(Path(args.lerobot), Path(args.out or Path(args.lerobot).name + ".hdf5"))]
    else:
        exp = Path(args.export)
        dst = Path(args.out) if args.out else exp / "hdf5"
        jobs = [(p.parent.parent, dst / p.parent.parent.parent.name / f"{p.parent.parent.name}.hdf5")
                for p in sorted(exp.glob("*/*/meta/info.json")) if p.parent.parent.parent.name != "hdf5"]
    ok = True
    results = []
    for root, out in jobs:
        if out.exists():
            print(f"exists, skipped: {out}")
            continue
        r = lerobot_to_hdf5(root, out, images=args.images)
        c = check_hdf5(out, root)
        r["check"] = c
        results.append(r)
        ok &= c["ok"]
        print(f"{'OK ' if c['ok'] else 'ERR'} {out} demos={r['demos']} frames={r['frames']} {c['errors'][:3]}")
    if args.export and results:
        (Path(args.out) if args.out else Path(args.export) / "hdf5").joinpath("conversion.json").write_text(json.dumps(results, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
