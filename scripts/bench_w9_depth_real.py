#!/usr/bin/env python
"""Estimated depth controls for real-robot sources (W9), in the W5 input contract
(outputs/bench/generations/_queue/INPUT_SCHEMA.md): sources/<sid>/controls/*, marker inputs_meta.json last.

  controls/depth.mp4    Video-Depth-Anything-Large (relative, temporally consistent; the estimator Cosmos-Transfer
                        uses for its on-the-fly depth), output is inverse depth -> 1-99 percentile per video, near=bright
  controls/depth_m.npz  Metric-Video-Depth-Anything-Large, metres, float16 (T, H, W)
  controls/normal.mp4   normals from the metric depth by finite differences, OpenGL camera frame; intrinsics from the
                        source camera.npz K when present, else an assumed 60 deg horizontal FOV (recorded in the marker)
Provenance labels say "estimated"; every frame i matches source frame i. Remote GPU only
(ubench-cosmos-transfer env: torch 2.7 cu128 + video_depth_anything).
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import w9_inputs as W  # noqa: E402
from manyworlds.bench.models.media import read_frames, write_video  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

WEIGHTS = Path(os.path.expandvars("${MANYWORLDS_MODELS}/depth-anything"))
REL_CKPT = WEIGHTS / "Video-Depth-Anything-Large" / "video_depth_anything_vitl.pth"
MET_CKPT = WEIGHTS / "Metric-Video-Depth-Anything-Large" / "metric_video_depth_anything_vitl.pth"
REAL_DOMAINS = {"droid", "robomind2", "rh20t", "robocoin", "agibot", "galaxea", "table30", "realsource",
                "oxe_bridge", "oxe_fractal", "oxe_language_table", "oxe_toto", "dexora"}
# broad-tier priority from INPUT_SCHEMA.md: DROID -> W4b extra -> RoboMIND
PRIORITY = {"droid": 0, "robomind2": 2}
ASSUMED_HFOV_DEG = 60.0


def load_model(metric: bool):
    import torch

    for mod in ("xformers", "xformers.ops"):   # the env's xformers has no sm_120 kernels; VDA falls back to torch attention
        sys.modules[mod] = None
    from video_depth_anything.video_depth import VideoDepthAnything

    m = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], metric=metric)
    m.load_state_dict(torch.load(MET_CKPT if metric else REL_CKPT, map_location="cpu"), strict=True)
    return m.to("cuda").eval()


def intrinsics(src: dict, w: int, h: int) -> tuple[float, float, float, float, str]:
    cf = src.get("extra", {}).get("camera_file")
    if cf and Path(cf).exists():
        z = np.load(cf)
        for key in ("K", "intrinsics", "camera_K"):
            if key in z.files:
                K = np.asarray(z[key], np.float64).reshape(-1, 3, 3)[0]
                note = src["extra"].get("intrinsics", f"camera.npz[{key}]")
                return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), f"source camera.npz {key} ({note})"
    f = 0.5 * w / np.tan(np.deg2rad(ASSUMED_HFOV_DEG) / 2)
    return f, f, w / 2, h / 2, f"assumed {ASSUMED_HFOV_DEG:.0f} deg horizontal FOV (no intrinsics in source)"


def resize_stack(d: np.ndarray, w: int, h: int) -> np.ndarray:
    if d.shape[1:] == (h, w):
        return d
    import cv2

    return np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in d])


def process(src: dict, rel, met, overwrite: bool) -> dict:
    sid = src["source_id"]
    sd = W.SOURCES / sid
    mp = sd / "inputs_meta.json"
    if not overwrite and mp.exists() and {"depth", "depth_m"} <= set(json.loads(mp.read_text()).get("controls", {})):
        return {"skipped": True}
    t0 = time.time()
    frames = np.stack([np.asarray(f) for f in read_frames(src["video_path"])])
    T, h, w = frames.shape[:3]
    if T != src["num_frames"] or (w, h) != (src["width"], src["height"]):
        raise RuntimeError(f"{sid}: decoded {T}x{w}x{h} vs source.json {src['num_frames']}x{src['width']}x{src['height']}")
    fps = float(src["fps"])
    inv, _ = rel.infer_video_depth(frames, fps, input_size=518, device="cuda")
    depth_m, _ = met.infer_video_depth(frames, fps, input_size=518, device="cuda")
    inv = resize_stack(np.asarray(inv, np.float32), w, h)
    depth_m = resize_stack(np.asarray(depth_m, np.float32), w, h)
    depth_m = np.clip(depth_m, 0.01, 100.0)
    fx, fy, cx, cy, knote = intrinsics(src, w, h)
    import cv2

    sigma = max(2.0, min(w, h) / 60)             # estimated depth is noisy at pixel scale; normals need a smooth surface
    smooth = [cv2.GaussianBlur(d, (0, 0), sigma) for d in depth_m]
    c = sd / "controls"
    write_video([np.repeat(d[..., None], 3, -1) for d in W.inv_depth_vis(inv)], c / "depth.mp4", fps)
    write_video([W.normal_rgb(W.normals_from_depth(d, fx, fy, cx, cy)) for d in smooth], c / "normal.mp4", fps)
    W.save_depth_m(c / "depth_m.npz", depth_m)
    controls = {
        "depth": {"path": "controls/depth.mp4", "provenance": "estimated:video_depth_anything_vitl"},
        "depth_m": {"path": "controls/depth_m.npz", "provenance": "estimated:metric_video_depth_anything_vitl"},
        "normal": {"path": "controls/normal.mp4", "provenance": "estimated:normals_from_metric_video_depth_anything"},
    }
    extra = {"depth_vis": W.DEPTH_VIS + " (VDA-L relative output is inverse depth)",
             "normal_frame": W.NORMAL_FRAME + f"; metric depth Gaussian-smoothed (sigma {sigma:.1f} px) before differencing",
             "normal_intrinsics": knote, "normal_fx_fy_cx_cy": [fx, fy, cx, cy],
             "depth_m_range": [float(np.percentile(depth_m, 1)), float(np.percentile(depth_m, 99))],
             "depth_input_size": 518, "depth_script": "scripts/bench_w9_depth_real.py"}
    W.update_marker(sid, src, controls=controls, extra=extra)
    return {"frames": T, "size": [w, h], "s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    ap.add_argument("--domains", default=",".join(sorted(REAL_DOMAINS)))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="walk the shard back to front (a second worker per shard)")
    args = ap.parse_args()
    import torch

    doms = set(args.domains.split(","))
    ids = W.source_ids(Path(args.assignments), doms)
    if args.ids:
        keep = set(args.ids.split(","))
        ids = [s for s in ids if s in keep]
    srcs = [W.load_source(s) for s in ids]
    srcs.sort(key=lambda s: (PRIORITY.get(s["domain"], 1), s["source_id"]))
    i, n = (int(x) for x in args.shard.split("/"))
    mine = [s for k, s in enumerate(srcs) if k % n == i][::-1 if args.reverse else 1]
    rel, met = load_model(False), load_model(True)
    with torch.no_grad():
        for s in mine:
            try:
                print(json.dumps({"ok": s["source_id"], **process(s, rel, met, args.overwrite)}), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"failed": s["source_id"], "error": f"{type(exc).__name__}: {exc}"[:500]}), flush=True)
            torch.cuda.empty_cache()
    print(json.dumps({"shard_done": args.shard, "n": len(mine)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
