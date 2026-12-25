#!/usr/bin/env python
"""Ceiling of the automatic action-consistency metric.

Runs the text-prompted robot segmenter on the *real* source videos, whose
ground-truth robot masks are exact (simulator segmentation). The resulting IoU
is the best any generated video can score and calibrates acceptance_v1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from manyworlds.engine.robot_segmenter import GroundedSam2, SegmenterConfig
from score_action_preserving_runs import action_metrics, read_frames


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True, help="sources.jsonl from robocasa_export_sources.py")
    p.add_argument("--out", required=True)
    p.add_argument("--text", default=SegmenterConfig.text)
    p.add_argument("--box-threshold", type=float, default=SegmenterConfig.box_threshold)
    p.add_argument("--text-threshold", type=float, default=SegmenterConfig.text_threshold)
    p.add_argument("--max-boxes", type=int, default=SegmenterConfig.max_boxes)
    args = p.parse_args()

    cfg = SegmenterConfig(
        text=args.text, box_threshold=args.box_threshold,
        text_threshold=args.text_threshold, max_boxes=args.max_boxes,
    )
    seg = GroundedSam2(cfg)
    rows = [json.loads(x) for x in Path(args.sources).read_text().splitlines() if x.strip()]
    report = {"_config": cfg.__dict__}
    for row in rows:
        gt = np.load(row["metadata"]["gt_robot_masks"])["masks"].astype(bool)
        frames = read_frames(Path(row["source_video"]), gt.shape[0], gt.shape[1:])
        pred, counts = seg.segment(frames)
        m = action_metrics(pred, gt)
        m.pop("robot_mask_iou_per_frame")
        m["boxes_per_frame_mean"] = float(np.mean(counts))
        report[row["source_action_id"]] = m
        print(json.dumps({row["source_action_id"]: m}), flush=True)
    ious = [v["robot_mask_iou"] for k, v in report.items() if not k.startswith("_")]
    report["_summary"] = {"mean_iou": float(np.mean(ious)), "min_iou": float(np.min(ious)), "n": len(ious)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["_summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
