#!/usr/bin/env python
"""Estimated instance segmentation control (controls/seg.mp4) for real-robot sources (W9), W5 input contract.

SAM 2.1 hiera-L: automatic masks on frame 0 (the Cosmos-Transfer on-the-fly seg is also SAM2-based, but needs a
GroundingDINO text prompt; we have no per-source object vocabulary, so we seed with automatic masks), plus masks of
things that enter later (found on 2 low-coverage keyframes of a cheap strided probe pass), then the SAM2 video
predictor propagates every seeded instance through the whole video. Pixel label = instance with the highest
positive logit; one fixed colour per instance id, unassigned pixels black. Remote GPU, ubench-cosmos-transfer env.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import w9_inputs as W  # noqa: E402
from manyworlds.bench.models.media import read_frames, write_video  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

SAM2_CKPT = os.path.expandvars("${MANYWORLDS_MODELS}/facebook/sam2.1-hiera-large/sam2.1_hiera_large.pt")
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
MAX_INSTANCES = 32          # 48 for the first ~55 sources (recorded per source as seg_instances); cost ~ instances
FRAME0_INSTANCES = 24
PROBE_STRIDE = 4
PALETTE_N = 48              # fixed so colours stay identical across the two settings
MIN_AREA_FRAC = 0.002
sys.path.insert(0, str(REPO / "scripts"))
from bench_w9_depth_real import PRIORITY, REAL_DOMAINS  # noqa: E402


def palette(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    pal = rng.integers(40, 256, size=(n + 1, 3), dtype=np.uint8)
    pal[0] = 0
    return pal


def seed_masks(gen, frame: np.ndarray) -> list[np.ndarray]:
    h, w = frame.shape[:2]
    anns = [a for a in gen.generate(frame) if a["area"] >= MIN_AREA_FRAC * h * w]
    anns.sort(key=lambda a: a["predicted_iou"] * a["stability_score"], reverse=True)
    taken = np.zeros((h, w), bool)
    out = []
    for a in anns:
        m = a["segmentation"] & ~taken
        if m.sum() < MIN_AREA_FRAC * h * w:
            continue
        out.append(m)
        taken |= m
        if len(out) >= MAX_INSTANCES:
            break
    return out


def process(src: dict, gen, vp, overwrite: bool) -> dict:
    import torch

    sid = src["source_id"]
    sd = W.SOURCES / sid
    mp = sd / "inputs_meta.json"
    if not overwrite and mp.exists() and "seg" in json.loads(mp.read_text()).get("controls", {}):
        return {"skipped": True}
    t0 = time.time()
    frames = np.stack([np.asarray(f) for f in read_frames(src["video_path"])])
    T, h, w = frames.shape[:3]
    if T != src["num_frames"] or (w, h) != (src["width"], src["height"]):
        raise RuntimeError(f"{sid}: decoded {T}x{w}x{h} vs source.json")
    seeds = [(0, m) for m in seed_masks(gen, frames[0])[:FRAME0_INSTANCES]]
    labels = np.zeros((T, h, w), np.int32)
    keyframes: list[int] = []
    if seeds:
        with tempfile.TemporaryDirectory(prefix="w9seg_") as tmp:
            from PIL import Image

            sub = Path(tmp) / "probe"
            sub.mkdir()
            probe_t = list(range(0, T, PROBE_STRIDE))
            for t, f in enumerate(frames):
                Image.fromarray(f).save(f"{tmp}/{t:05d}.jpg", quality=95)
            for j, t in enumerate(probe_t):
                (sub / f"{j:05d}.jpg").symlink_to(f"{tmp}/{t:05d}.jpg")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # pass 1 on every PROBE_STRIDE-th frame only locates things that enter after frame 0 (often the robot
                # arm): probe the 2 lowest-coverage frames (>= T/6 apart, not near frame 0) and keep new masks that
                # are >= 70% unlabelled there; pass 2 propagates all seeds over every frame
                probe = vp.init_state(video_path=str(sub), offload_video_to_cpu=True)
                plab = propagate(vp, probe, seeds, len(probe_t), h, w)
                vp.reset_state(probe)
                del probe
                cov = (plab > 0).reshape(len(probe_t), -1).mean(1)
                for j in np.argsort(cov, kind="stable"):
                    t = probe_t[int(j)]
                    if len(keyframes) >= 2:
                        break
                    if all(abs(t - k) > T // 6 for k in [0] + keyframes):
                        keyframes.append(t)
                for t in keyframes:
                    free = plab[probe_t.index(t)] == 0
                    new = [m for m in seed_masks(gen, frames[t]) if (m & free).sum() >= 0.7 * m.sum()]
                    seeds += [(t, m) for m in new[:MAX_INSTANCES - len(seeds)]]
                del plab
                state = vp.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=T > 300)
                labels = propagate(vp, state, seeds, T, h, w)
                vp.reset_state(state)
    pal = palette(PALETTE_N)
    write_video([pal[l] for l in labels], sd / "controls" / "seg.mp4", float(src["fps"]))
    cover = float((labels > 0).mean())
    W.update_marker(sid, src, controls={"seg": {"path": "controls/seg.mp4", "provenance": "estimated:sam2.1_hiera_l_auto_video"}},
                    extra={"seg": f"SAM2.1-L automatic masks (<= {MAX_INSTANCES}, area >= {MIN_AREA_FRAC:.1%}) seeded on frame 0 "
                                  f"(<= {FRAME0_INSTANCES}) and on the 2 lowest-coverage later keyframes of a stride-"
                                  f"{PROBE_STRIDE} probe pass (new masks >= 70% unlabelled there), "
                                  "propagated forward with the SAM2 video predictor; fixed palette per instance, unassigned black",
                           "seg_settings": {"max_instances": MAX_INSTANCES, "frame0_instances": FRAME0_INSTANCES,
                                            "probe_stride": PROBE_STRIDE},
                           "seg_instances": len(seeds), "seg_keyframes": [0] + keyframes, "seg_coverage": cover,
                           "seg_script": "scripts/bench_w9_seg_real.py"})
    return {"frames": T, "instances": len(seeds), "keyframes": keyframes, "coverage": round(cover, 3),
            "s": round(time.time() - t0, 1)}


def propagate(vp, state, seeds: list[tuple[int, np.ndarray]], T: int, h: int, w: int) -> np.ndarray:
    import torch

    vp.reset_state(state)
    for k, (t, m) in enumerate(seeds, start=1):
        vp.add_new_mask(state, frame_idx=t, obj_id=k, mask=m)
    labels = np.zeros((T, h, w), np.int32)
    for t, obj_ids, logits in vp.propagate_in_video(state, start_frame_idx=0):
        lg = logits[:, 0].float()
        if lg.shape[-2:] != (h, w):
            lg = torch.nn.functional.interpolate(lg[None], size=(h, w), mode="bilinear")[0]
        best, idx = lg.max(0)
        ids = torch.as_tensor(list(obj_ids), device=idx.device)[idx]
        labels[t] = torch.where(best > 0, ids, torch.zeros_like(ids)).cpu().numpy()
    return labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    ap.add_argument("--domains", default=",".join(sorted(REAL_DOMAINS)))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="walk the shard back to front (a second worker per shard)")
    ap.add_argument("--mid", action="store_true", help="start in the middle of the shard (a third worker per shard)")
    args = ap.parse_args()
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2, build_sam2_video_predictor

    ids = W.source_ids(Path(args.assignments), set(args.domains.split(",")))
    if args.ids:
        keep = set(args.ids.split(","))
        ids = [s for s in ids if s in keep]
    srcs = sorted((W.load_source(s) for s in ids), key=lambda s: (PRIORITY.get(s["domain"], 1), s["source_id"]))
    i, n = (int(x) for x in args.shard.split("/"))
    mine = [s for k, s in enumerate(srcs) if k % n == i][::-1 if args.reverse else 1]
    if args.mid:
        mine = mine[len(mine) // 2:] + mine[:len(mine) // 2]
    gen = SAM2AutomaticMaskGenerator(build_sam2(SAM2_CFG, SAM2_CKPT, device="cuda"), points_per_side=32,
                                     pred_iou_thresh=0.8, stability_score_thresh=0.9)
    vp = build_sam2_video_predictor(SAM2_CFG, SAM2_CKPT, device="cuda")
    with torch.inference_mode():
        for s in mine:
            try:
                print(json.dumps({"ok": s["source_id"], **process(s, gen, vp, args.overwrite)}), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"failed": s["source_id"], "error": f"{type(exc).__name__}: {exc}"[:500]}), flush=True)
            torch.cuda.empty_cache()
    print(json.dumps({"shard_done": args.shard, "n": len(mine)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
