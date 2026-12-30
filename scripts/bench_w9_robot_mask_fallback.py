#!/usr/bin/env python
"""Fallback robot-only video for RoboTwin sources whose kinematic replay diverged from the recorded episode
(frame count mismatch): the source frames masked by the recorded SAPIEN robot segmentation (w4_frames.npz
{cam}_rgb/_seg + robot_ids). Unlike the replay render, parts of the robot occluded by objects stay black.

    python scripts/bench_w9_robot_mask_fallback.py --ids <sid,...>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from manyworlds.bench import w9_inputs as W  # noqa: E402
from bench_w9_controls_robotwin import CAM_KEY  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", required=True)
    args = ap.parse_args()
    for sid in args.ids.split(","):
        src = W.load_source(sid)
        cam = CAM_KEY[src["camera"]]
        z = np.load(src["extra"]["raw_frames"])
        rgb, seg, ids = z[f"{cam}_rgb"], z[f"{cam}_seg"], z["robot_ids"]
        if len(rgb) != src["num_frames"] or rgb.shape[1:3] != (src["height"], src["width"]):
            raise RuntimeError(f"{sid}: raw {rgb.shape} != source")
        m = np.isin(seg, ids)
        W.write_mp4_ffmpeg(np.where(m[..., None], rgb, 0).astype(np.uint8), W.SOURCES / sid / "robot_only.mp4",
                           float(src["fps"]))
        W.update_marker(sid, src, robot_only={"path": "robot_only.mp4", "provenance": "sim_gt_robot_mask_of_source"},
                        extra={"robot_only_from": "kinematic replay diverged from the recorded episode; source frames "
                                                  "masked by the recorded SAPIEN robot segmentation (occluded robot "
                                                  "parts black); black background",
                               "robot_only_mask_fraction_mean": float(m.mean()),
                               "robot_only_script": "scripts/bench_w9_robot_mask_fallback.py"})
        print(json.dumps({"ok": sid, "frames": len(rgb), "robot_frac": round(float(m.mean()), 4)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
