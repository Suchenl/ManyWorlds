#!/usr/bin/env python
"""Export matched source / Visual-Action / GT-mask assets for RoboCasa demos.

For each demo, on the same N uniformly sampled trajectory indices:
  source_video   stored robot0_agentview_left RGB (128px) -> bicubic HxW mp4 (direct route)
  visual_action  robot-only FK render at the stored resolution from the episode camera,
                 upsampled and encoded exactly like the source video (visual_action route)
  gt_robot_masks visible-robot mask from RoboCasa's stored segmentation, nearest HxW (scoring)
  alignment      IoU / precision of the FK render against the stored segmentation

Run on a GPU node with EGL (never on the dev machine):
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'MUJOCO_GL=egl <robocasa-python> scripts/robocasa_export_sources.py ...'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from manyworlds.engine.verification import mask_iou
from manyworlds.rendering.robocasa_replay import RobotOnlyRenderer, ensure_headless_gl, stored_robot_mask

CAMERA = "robot0_agentview_left"


def demo_sort_key(name: str) -> int:
    return int(name.split("_")[-1])


def select_demos(f: h5py.File, per_task: int, min_len: int, max_len: int) -> list[str]:
    names = sorted(f["data"].keys(), key=demo_sort_key)
    picked = [n for n in names if min_len <= f["data"][n]["actions"].shape[0] <= max_len]
    return picked[:per_task]


def up(frames: np.ndarray, h: int, w: int, resample) -> list[Image.Image]:
    return [Image.fromarray(np.asarray(x)).resize((w, h), resample) for x in frames]


def h3_frame_count(n: int) -> int:
    """Smallest H3-valid frame count (n % 17 == 5) that is >= n."""
    n = max(int(n), 5)
    while n % 17 != 5:
        n += 1
    return n


def frame_indices(length: int, n: int, full_length: bool) -> np.ndarray:
    if not full_length:
        return np.linspace(0, length - 1, n).round().astype(int)
    padded = h3_frame_count(length)
    return np.minimum(np.arange(padded), length - 1)


def export_demo(
    hdf5: Path, task: str, demo: str, out: Path, n: int, h: int, w: int, fps: int,
    *, full_length: bool = False, id_prefix: str = "robocasa", camera: str = CAMERA,
) -> dict:
    with h5py.File(hdf5, "r") as f:
        ep = f["data"][demo]
        states = ep["states"][()]
        rgb = ep["obs"][f"{camera}_image"][()]
        seg = ep["obs"][f"{camera}_segmentation_class"][()]
        model_file = ep.attrs["model_file"]
        ep_meta = json.loads(ep.attrs["ep_meta"])
        lang = ep_meta.get("lang", "")
        length = ep["actions"].shape[0]
    idx = frame_indices(length, n, full_length)
    n = len(idx)
    sid = f"{id_prefix}_{task}_{demo}" + ("" if camera == CAMERA else f"__{camera}")
    visible = stored_robot_mask(seg)

    renderer = RobotOnlyRenderer(
        model_file, cam_configs=ep_meta.get("cam_configs"), camera=camera, height=rgb.shape[1], width=rgb.shape[2]
    )
    va_small, va_mask = [], []
    for i in idx:
        im, m = renderer.render(states[i])
        va_small.append(im)
        va_mask.append(m)
    renderer.close()
    va_mask = np.stack(va_mask)

    ious = [mask_iou(visible[i], va_mask[k]) for k, i in enumerate(idx)]
    prec = [
        float((visible[i] & va_mask[k]).sum() / max(visible[i].sum(), 1)) for k, i in enumerate(idx)
    ]

    src_path = out / "source" / f"{sid}.mp4"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    w_src = imageio.get_writer(str(src_path), fps=fps, quality=9, macro_block_size=1)
    for im in up(rgb[idx], h, w, Image.Resampling.BICUBIC):
        w_src.append_data(np.asarray(im))
    w_src.close()

    # Both motion references go through the same resize + mp4 encode.
    va_path = out / "visual_action" / f"{sid}.mp4"
    va_path.parent.mkdir(parents=True, exist_ok=True)
    w_va = imageio.get_writer(str(va_path), fps=fps, quality=9, macro_block_size=1)
    for im in up(np.stack(va_small), h, w, Image.Resampling.BICUBIC):
        w_va.append_data(np.asarray(im))
    w_va.close()

    gt = np.stack([np.asarray(Image.fromarray(visible[i]).resize((w, h), Image.Resampling.NEAREST)) for i in idx])
    gt_path = out / "gt_robot_masks" / f"{sid}.npz"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gt_path, masks=gt, frame_indices=idx)

    k3 = [0, n // 2, n - 1]
    strip = np.concatenate(
        [np.concatenate([rgb[idx[k]], va_small[k], (visible[idx[k]][..., None] * 255).repeat(3, -1).astype(np.uint8)], 0) for k in k3],
        1,
    )
    (out / "alignment").mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).resize((strip.shape[1] * 2, strip.shape[0] * 2), Image.Resampling.NEAREST).save(
        out / "alignment" / f"{sid}.png"
    )

    return {
        "source_action_id": sid,
        "source_video": str(src_path.resolve()),
        "visual_action": str(va_path.resolve()),
        "metadata": {
            "dataset": "AnchorDream-RoboCasa-HDF5 v0.1 human",
            "task": task,
            "hdf5": str(hdf5),
            "demo": demo,
            "lang": lang,
            "episode_length": int(length),
            "control_hz": 20,
            "frame_indices": idx.tolist(),
            "full_length": full_length,
            "valid_frames": int(length) if full_length else n,
            "camera": camera,
            "stored_resolution": list(rgb.shape[1:3]),
            "export_resolution": [h, w],
            "gt_robot_masks": str(gt_path.resolve()),
            "alignment_render_vs_stored_seg": {
                "mean_iou": float(np.mean(ious)),
                "min_iou": float(np.min(ious)),
                "mean_precision_visible_in_render": float(np.mean(prec)),
            },
        },
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", action="append", required=True, help="TASK=path/to/human.hdf5")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--demo", action="append", default=[], help="TASK=demo_k to force a demo")
    p.add_argument("--min-len", type=int, default=150)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--full-length", action="store_true",
                   help="every step 0..L-1, padded by holding the last step to an H3-valid length")
    p.add_argument("--all-demos", action="store_true")
    p.add_argument("--camera", default=CAMERA)
    p.add_argument("--id-prefix", default="robocasa")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    ensure_headless_gl()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    forced: dict[str, list[str]] = {}
    for x in args.demo:
        t, d = x.split("=", 1)
        forced.setdefault(t, []).append(d)
    work = []
    for spec in args.hdf5:
        task, path = spec.split("=", 1)
        with h5py.File(path, "r") as f:
            if forced.get(task):
                demos = forced[task]
            elif args.all_demos:
                demos = sorted(f["data"].keys(), key=demo_sort_key)
            else:
                demos = select_demos(f, args.per_task, args.min_len, args.max_len)
        work += [(task, path, d) for d in demos]
    rows = []
    for task, path, demo in work[args.shard :: args.num_shards]:
        row = export_demo(
            Path(path), task, demo, out, args.num_frames, args.height, args.width, args.fps,
            full_length=args.full_length, id_prefix=args.id_prefix, camera=args.camera,
        )
        rows.append(row)
        print(json.dumps({"source": row["source_action_id"], **row["metadata"]["alignment_render_vs_stored_seg"]}), flush=True)
    name = "sources.jsonl" if args.num_shards == 1 else f"sources.shard{args.shard:03d}.jsonl"
    with open(out / name, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
