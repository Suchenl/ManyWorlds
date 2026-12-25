#!/usr/bin/env python
"""Automatic scoring of generated runs under a frozen acceptance config.

Writes scores.json (schema of init_action_preserving_scores.py) for every
successful run. Needs a GPU for segmentation; the VLM judge is an HTTP call.

  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'CUDA_VISIBLE_DEVICES=0 python scripts/score_action_preserving_runs.py \
      --run-root <dir> --acceptance configs/experiments/acceptance_v1.json \
      --vlm-url http://<ip>:8000/v1 --shard 0 --num-shards 7'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from manyworlds.engine.geometry_metric import DepthGeometryScorer
from manyworlds.engine.robot_segmenter import GroundedSam2
from manyworlds.engine.verification import mask_iou
from manyworlds.engine.vlm_judge import HARD_TAGS, JudgeConfig, judge, judged_tags, strip

STRIP_FRACTIONS = (0.0, 1 / 3, 2 / 3, 1.0)


def read_frames(path: Path, n: int | None = None, size: tuple[int, int] | None = None) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path))
    frames = [f for f in reader]
    reader.close()
    if n is not None and len(frames) != n:
        idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
        frames = [frames[i] for i in idx]
    if size is not None:
        h, w = size
        frames = [
            f if f.shape[:2] == (h, w)
            else np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BILINEAR))
            for f in frames
        ]
    return frames


def centroid(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else np.array([xs.mean(), ys.mean()])


def action_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    ious = [mask_iou(g, p) for g, p in zip(gt, pred)]
    h, w = gt.shape[1:]
    diag = float(np.hypot(h, w))
    errs = []
    for g, p in zip(gt, pred):
        cg, cp = centroid(g), centroid(p)
        if cg is not None:
            errs.append(diag if cp is None else float(np.linalg.norm(cg - cp)))
    return {
        "robot_mask_iou": float(np.mean(ious)),
        "robot_mask_iou_per_frame": [round(x, 4) for x in ious],
        "centroid_error_px": float(np.mean(errs)) if errs else None,
        "centroid_score": float(np.clip(1 - np.mean(errs) / diag, 0, 1)) if errs else None,
        "frames_without_detection": int(sum(int(p.sum() == 0) for p in pred)),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--acceptance", required=True)
    p.add_argument("--vlm-url", default="")
    p.add_argument("--vlm-model", default="unirobo-qwen")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-frames", type=int, default=0, help="score a uniform subsample of the valid frames")
    args = p.parse_args()

    acc = json.loads(Path(args.acceptance).read_text())
    ac_min = acc["action_consistency"]["min"]
    tf_min = acc["target_fidelity"]["min"]
    auto_iou = acc["validity"]["auto_tags"]["articulation_drift_if_mean_iou_below"]
    hard = set(acc["validity"]["hard_tags"])
    assert hard == set(HARD_TAGS), "acceptance hard tags must match the judge taxonomy"

    runs = []
    for job_path in sorted(Path(args.run_root).rglob("job.json")):
        res = job_path.parent / "result.json"
        if res.exists() and json.loads(res.read_text()).get("status") == "success":
            runs.append(job_path.parent)
    runs = runs[args.shard :: args.num_shards]
    geo_min = (acc.get("task_geometry") or {}).get("min")
    geo = DepthGeometryScorer() if geo_min is not None else None
    seg = GroundedSam2()
    jcfg = JudgeConfig(base_url=args.vlm_url, model=args.vlm_model) if args.vlm_url else None

    for run_dir in runs:
        out = run_dir / "scores.json"
        if out.exists() and not args.overwrite and json.loads(out.read_text()).get("action_consistency") is not None:
            continue
        job = json.loads((run_dir / "job.json").read_text())
        meta = job.get("case_metadata") or {}
        gt = np.load(meta["gt_robot_masks"])["masks"].astype(bool)
        total, size = gt.shape[0], gt.shape[1:]
        valid = int(meta.get("valid_frames", total))
        pick = np.linspace(0, valid - 1, min(valid, args.max_frames or valid)).round().astype(int)
        gt = gt[pick]
        n = len(pick)
        gen_all = read_frames(run_dir / "generated.mp4", total, size)
        gen = [gen_all[i] for i in pick]
        pred, counts = seg.segment(gen)
        am = action_metrics(pred, gt)
        np.savez_compressed(run_dir / "pred_robot_masks.npz", masks=pred)

        tags: list[str] = []
        if am["robot_mask_iou"] < auto_iou:
            tags.append("articulation_drift")
        src_all = read_frames(Path(job["source_video"]), total, size)
        src = [src_all[i] for i in pick]
        geo_out = geo.score(src, gen, gt) if geo is not None else None
        if geo_out and geo_out["depth_ring_corr"] is not None and geo_out["depth_ring_corr"] < geo_min:
            tags.append("task_geometry_changed")
        tf, tgp, judge_out = None, None, None
        if jcfg is not None:
            idx = [round(f * (n - 1)) for f in STRIP_FRACTIONS]
            try:
                judge_out = judge(
                    strip([src[i] for i in idx]), strip([gen[i] for i in idx]),
                    job["target_prompt"], jcfg, task=str(meta.get("lang", "")),
                )
                parsed = judge_out["parsed"]
                tf = float(np.clip(float(parsed["target_fidelity"]) / 10.0, 0, 1))
                if isinstance(parsed.get("task_geometry_preserved"), (int, float)):
                    tgp = float(parsed["task_geometry_preserved"]) / 10.0
                tags += [t for t in judged_tags(parsed) if t not in tags]
            except Exception as exc:
                judge_out = {"error": f"{type(exc).__name__}: {exc}"}
        validity = None if jcfg is None or tf is None else float(not (set(tags) & hard))
        ac = am["robot_mask_iou"]
        accepted = bool(tf is not None and validity == 1.0 and ac >= ac_min and tf >= tf_min)
        score = {
            "backbone": job["backbone"],
            "case_id": job["case_id"],
            "source_action_id": job["source_action_id"],
            "target_id": job["target_id"],
            "target_family": job["target_family"],
            "route": job["route"],
            "seed": job["seed"],
            "action_consistency": ac,
            "target_fidelity": tf,
            "validity": validity,
            "accepted": accepted,
            "failure_tags": tags,
            "acceptance_version": acc["version"],
            "metrics": {
                "projected_keypoint_error_px": None,
                "robot_mask_iou": ac,
                "centroid_error_px": am["centroid_error_px"],
                "centroid_score": am["centroid_score"],
                "frames_without_detection": am["frames_without_detection"],
                "boxes_per_frame_mean": float(np.mean(counts)),
                "gripper_phase_error": None,
                "target_metric": tf,
                "task_geometry_preserved": tgp,
                "depth_ring_corr": geo_out["depth_ring_corr"] if geo_out else None,
                "human_audit": None,
            },
            "per_frame": {
                "robot_mask_iou": am["robot_mask_iou_per_frame"],
                "depth_ring_corr": geo_out["depth_ring_corr_per_frame"] if geo_out else None,
            },
            "judge": judge_out,
        }
        text = json.dumps(score, indent=2, ensure_ascii=False) + "\n"
        out.write_text(text)
        (run_dir / f"scores.{acc['version']}.json").write_text(text)
        print(json.dumps({"run": str(run_dir), "ac": round(ac, 3), "tf": tf, "accepted": accepted, "tags": tags}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
