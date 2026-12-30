#!/usr/bin/env python
"""Calibrate the depth-ring task-geometry score on real source videos only.

Positives (geometry preserved): photometric edits of the source (gamma/brightness
and per-channel color shifts, standing in for lighting/material changes).
Negatives (geometry changed): another demo's video (different kitchen layout)
and the horizontally flipped source. The pre-registered threshold is the
midpoint between the lowest positive and the highest negative.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from manyworlds.engine.geometry_metric import DepthGeometryScorer
from score_action_preserving_runs import read_frames


def gamma(frames, g, gain):
    return [np.clip(255 * (f / 255.0) ** g * gain, 0, 255).astype(np.uint8) for f in frames]


def channel_shift(frames):
    m = np.array([0.55, 0.85, 1.35])
    return [np.clip(f * m + np.array([30, 0, -10]), 0, 255).astype(np.uint8) for f in frames]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = [json.loads(x) for x in Path(args.sources).read_text().splitlines() if x.strip()]
    scorer = DepthGeometryScorer()
    data = []
    for row in rows:
        gt = np.load(row["metadata"]["gt_robot_masks"])["masks"].astype(bool)
        data.append((row["source_action_id"], read_frames(Path(row["source_video"]), gt.shape[0], gt.shape[1:]), gt))

    report = {"positives": {}, "negatives": {}}
    for k, (sid, src, gt) in enumerate(data):
        other = data[(k + 1) % len(data)][1]
        cases = {
            "pos_gamma": (True, gamma(src, 0.6, 1.1)),
            "pos_channel_shift": (True, channel_shift(src)),
            "neg_other_demo": (False, other),
            "neg_hflip": (False, [np.ascontiguousarray(f[:, ::-1]) for f in src]),
        }
        for name, (positive, gen) in cases.items():
            s = scorer.score(src, gen, gt)["depth_ring_corr"]
            report["positives" if positive else "negatives"][f"{sid}/{name}"] = s
            print(json.dumps({"source": sid, "case": name, "depth_ring_corr": s}), flush=True)
    pos = [v for v in report["positives"].values() if v is not None]
    neg = [v for v in report["negatives"].values() if v is not None]
    report["summary"] = {
        "min_positive": min(pos),
        "max_negative": max(neg),
        "separable": min(pos) > max(neg),
        "threshold_midpoint": (min(pos) + max(neg)) / 2,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
