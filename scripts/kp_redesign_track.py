#!/usr/bin/env python3
"""Robot-motion check redesign (offline study): forward + backward dense CoWTracker passes on the source and the
generated video of each job, stored compactly so every candidate rule can be scored on CPU afterwards.

Remote GPU only. Jobs are jsonl rows {"id", "root", "model", "unit"} (root = bench-style workspace with
generations/<model>/<unit>/generation.json and sources/<sid>/source.json). Any number of workers share a job file
(claims are atomic mkdirs under <out>/claims). Per video (aligned to the source like the W1 scorer, valid box
cropped):

  kf / kfv    GT frame-0 keypoints tracked forward            (T, K, 2) / (T, K)
  kb / kbv    GT last-frame keypoints tracked backward         (indexed in forward time)
  fb / bf     cycle tracks: backward field sampled at kf[T-1]; forward field sampled at kb[0]
  F / B       dense forward / backward fields on a coarse grid (float16, original pixels), Fv / Bv visibility

    tgpu --ip <ip> bash -lc 'cd <repo> && CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=... python scripts/kp_redesign_track.py \
        --jobs outputs/tmp/kp_redesign/jobs.jsonl --out outputs/tmp/kp_redesign/tracks'
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.schema import GenerationRecord, SourceRecord  # noqa: E402

_spec = importlib.util.spec_from_file_location("bsp", REPO / "scripts" / "bench_score_preservation.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

GRID = 8          # coarse field stride in tracker pixels
MAX_FRAMES = int(os.environ.get("KP_MAX_FRAMES", 120))  # longer videos are subsampled in time (same stride on both)
MAX_SIDE = int(os.environ.get("KP_MAX_SIDE", 448))      # tracker long side (the W1 scorer uses 560)


class Dense:
    def __init__(self):
        from manyworlds.bench.metrics.trackers import make_tracker

        self.w = make_tracker("cowtracker", max_side=MAX_SIDE)

    def __call__(self, frames: np.ndarray):
        """Dense (T, h, w, 2) tracks of every tracker-resolution frame-0 pixel in ORIGINAL pixel coordinates, (T, h, w)
        vis*conf, and the per-axis scale."""
        import cv2

        from manyworlds.bench.metrics.trackers import patch_aligned_size

        w, torch = self.w, self.w.torch
        H, W = frames.shape[1:3]
        h, ww = patch_aligned_size(H, W, w.max_side)
        small = np.stack([cv2.resize(f, (ww, h), interpolation=cv2.INTER_AREA) for f in frames])
        sx, sy = ww / W, h / H
        video = torch.from_numpy(small).permute(0, 3, 1, 2).float().to(w.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=w.dtype, enabled=w.device != "cpu"):
            pred = w.model(video=video)
        tr = pred["track"][0].float().cpu().numpy()
        vis = (pred["vis"][0].float() * pred["conf"][0].float()).cpu().numpy()
        del pred, video
        torch.cuda.empty_cache()
        tr = (tr + 0.5) / np.array([sx, sy], np.float32) - 0.5
        return tr, vis, (sx, sy)


def sample(field: np.ndarray, pts: np.ndarray, s: tuple[float, float]) -> np.ndarray:
    """field (T, h, w, C) at ORIGINAL-pixel points (N, 2) of its frame-0 grid -> (T, N, C); NaN points -> NaN."""
    from manyworlds.bench.metrics.trackers import bilinear_sample

    ok = np.isfinite(pts).all(-1)
    q = (np.nan_to_num(pts).astype(np.float64) + 0.5) * np.array(s) - 0.5
    out = np.stack([bilinear_sample(field[t], q) for t in range(len(field))]).astype(np.float32)
    out[:, ~ok] = np.nan
    return out


def passes(dense: Dense, frames: np.ndarray, kp: np.ndarray, kpvis: np.ndarray) -> dict:
    t0 = time.time()
    F, Fv, s = dense(frames)
    t1 = time.time()
    R, Rv, _ = dense(np.ascontiguousarray(frames[::-1]))   # reversed time: grid = last-frame pixels
    t2 = time.time()
    T = len(frames)
    H, W = frames.shape[1:3]
    inside = lambda p: np.isfinite(p).all(-1) & (p[..., 0] >= 0) & (p[..., 0] < W) & (p[..., 1] >= 0) & (p[..., 1] < H)
    q0 = np.where((kpvis[0] & inside(kp[0]))[:, None], kp[0], np.nan)
    qT = np.where((kpvis[-1] & inside(kp[-1]))[:, None], kp[-1], np.nan)
    kf, kfv = sample(F, q0, s), sample(Fv[..., None], q0, s)[..., 0]
    kb, kbv = sample(R, qT, s)[::-1], sample(Rv[..., None], qT, s)[::-1][..., 0]
    fb = sample(R, kf[-1], s)[::-1]
    bf = sample(F, kb[0], s)
    B, Bv = R[::-1], Rv[::-1]
    g = (slice(None), slice(GRID // 2, None, GRID), slice(GRID // 2, None, GRID))
    return {"kf": kf, "kfv": kfv, "kb": kb, "kbv": kbv, "fb": fb, "bf": bf,
            "F": F[g].astype(np.float16), "Fv": Fv[g].astype(np.float16),
            "B": B[g].astype(np.float16), "Bv": Bv[g].astype(np.float16),
            "grid_scale": np.array(s, np.float32), "grid_stride": np.int32(GRID),
            "t_fwd": np.float32(t1 - t0), "t_bwd": np.float32(t2 - t1), "T": np.int32(T)}


def save(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)


def load_job(job: dict):
    root = Path(job["root"])
    gdir = root / "generations" / job["model"] / job["unit"]
    g = GenerationRecord(**json.loads((gdir / "generation.json").read_text()))
    sdir = root / "sources" / g.source_id
    srec = SourceRecord(**json.loads((sdir / "source.json").read_text()))
    pol = S.source_policy(srec.extra or {})
    src = S.read_video(srec.video_path)
    gt = S.load_gt(srec.gt_path, srec.height, srec.width)
    vb = S.valid_box(gdir, srec.height, srec.width)
    key = g.source_id
    if vb is None:
        gen, info = S.align_to_source(S.read_video(g.output_path), len(src), srec.height, srec.width)
    else:
        x0, y0, x1, y1 = vb[1]
        src, gt = src[:, y0:y1, x0:x1], S.crop_gt(gt, vb[1])
        gen, info = S.align_to_source(S.read_video(vb[0])[:, y0:y1, x0:x1], len(src), y1 - y0, x1 - x0)
        info["valid_box"] = vb[1]
        key = f"{g.source_id}.box{x0}_{y0}_{x1}_{y1}"
    stride = int(np.ceil(len(src) / MAX_FRAMES))
    info["stride"] = stride
    return g, srec, pol, src[::stride], gen[::stride], gt, key, info, stride


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slot", default=None, help="heartbeat file of the GPU slot this worker holds")
    ap.add_argument("--claims-tag", default="a", help="new tag = retry jobs that failed under an older tag")
    ap.add_argument("--gpu-label", default="", help="unused; makes the GPU index visible to pgrep")
    args = ap.parse_args()
    out = Path(args.out)
    claims = out / f"claims_{args.claims_tag}"
    claims.mkdir(parents=True, exist_ok=True)
    import torch

    hold = torch.empty(int(2.5 * 2**30), dtype=torch.uint8, device="cuda")  # look busy to idle-GPU pollers at once
    dense = Dense()
    del hold
    jobs = [json.loads(x) for x in Path(args.jobs).read_text().splitlines() if x.strip()]
    host = socket.gethostname()
    for job in jobs:
        if args.slot:
            Path(args.slot).write_text(f"{host} {os.getpid()} {time.time():.0f}\n")
        if (out / "gen" / f"{job['id']}.npz").exists():
            continue
        try:
            os.mkdir(claims / job["id"])
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            g, srec, pol, src, gen, gt, key, info, stride = load_job(job)
            if "keypoints" in gt:
                kp, kv = gt["keypoints"][::stride], gt["keypoint_visible"][::stride].astype(bool)
            else:
                kp, kv = np.zeros((len(src), 0, 2), np.float32), np.zeros((len(src), 0), bool)
            sp = out / "src" / f"{key}.s{stride}.npz"
            if not sp.exists():
                save(sp, passes(dense, src, kp, kv))
            d = passes(dense, gen, kp, kv)
            d["meta"] = np.array(json.dumps({**job, "source_id": g.source_id, "src_key": sp.name, "info": info,
                                             "real": pol["real"], "fps": srec.fps, "host": host,
                                             "max_side": MAX_SIDE, "max_frames": MAX_FRAMES,
                                             "unit_s": round(time.time() - t0, 1)}))
            save(out / "gen" / f"{job['id']}.npz", d)
            print(f"[kp] {job['id']} ok {time.time() - t0:.0f}s T={len(src)}", flush=True)
        except Exception:
            (claims / job["id"] / "error.txt").write_text(traceback.format_exc())
            print(f"[kp] {job['id']} FAILED\n{traceback.format_exc()}", flush=True)
    if args.slot:
        Path(args.slot).write_text("free\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
