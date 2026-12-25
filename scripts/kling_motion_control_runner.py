#!/usr/bin/env python
"""Kling adapter for the paired runner (backend=command).

Per (source, target) a subject keyframe is produced once with Kling
image_to_image from the source first frame and cached; both routes reuse it.

Modes:
  omni_frames (default): Kling 3.0 Omni image_to_video with 图片1 = keyframe and
      图片2..7 = frames sampled uniformly from the route's motion video.
  motion_control: Kling motion_control with the route's motion video. The
      service rejects non-human/animal subjects, so robot keyframes fail here.

Only the motion-bearing frames/video differ between routes; keyframe, prompt,
duration and resolution are shared. Kling is not seedable: `--seed` is
recorded as a replicate index.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from math import gcd
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from manyworlds.video_prior.h3_ref2va import load_reference_frames, save_mp4
from manyworlds.video_prior.kling_cli import download, first_url, submit_and_wait

KEYFRAME_INSTRUCTION = (
    "Edit this robot manipulation camera frame. Apply only this visual change: {target} "
    "Keep the robot arm, gripper, their pose and geometry, the camera viewpoint, and every "
    "task-relevant object and its position exactly unchanged. Photorealistic."
)
OMNI_INSTRUCTION = (
    "图片1 is the first frame of the video. 图片2 to 图片{last} show the robot arm's motion in time order; "
    "the robot must pass through exactly these arm and gripper poses, in this order, at an even pace, "
    "ending at the pose in 图片{last}. Keep the camera fixed as in 图片1. {target} "
    "Keep the robot geometry and all task objects unchanged. No extra robot, arm or gripper."
)
MOTION_INSTRUCTION = (
    "{target} The robot arm follows the reference motion exactly; keep the robot geometry, "
    "camera viewpoint and task objects unchanged. No extra robot, arm or gripper."
)


def _aspect(h: int, w: int) -> str:
    """Kling reframes to its default ratio unless the source ratio is passed."""
    g = gcd(w, h)
    return f"{w // g}:{h // g}"


def _keyframe(source_video: Path, target: str, cache: Path, h: int, w: int, n: int, model: str) -> tuple[Path, dict]:
    key = hashlib.sha256(f"{source_video.resolve()}|{target}|{model}|{h}x{w}|aspect".encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    png, meta_path = cache / f"{key}.png", cache / f"{key}.json"
    with open(cache / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if png.exists() and meta_path.exists():
            return png, json.loads(meta_path.read_text())
        src_png = cache / f"{key}_source_first.png"
        load_reference_frames(source_video, h, w, n)[0].save(src_png)
        res = submit_and_wait(
            "image_to_image", "--model", model, "--image", str(src_png),
            "--imageCount", "1", "--aspect_ratio", _aspect(h, w),
            KEYFRAME_INSTRUCTION.format(target=target),
            record=cache / f"{key}.submission.json",
        )
        download(first_url(res["works"], "image"), png)
        meta = {"model": model, "source_first_frame": str(src_png), "target": target, **res}
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        return png, meta


def _normalize(raw: Path, out: Path, h: int, w: int, n: int, fps: int) -> dict:
    reader = imageio.get_reader(str(raw))
    src_fps = float(reader.get_meta_data().get("fps", fps))
    frames = [Image.fromarray(f).convert("RGB").resize((w, h), Image.Resampling.BILINEAR) for f in reader]
    reader.close()
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    save_mp4([frames[i] for i in idx], out, fps)
    return {"raw_frames": len(frames), "raw_fps": src_fps, "resampled_to": n, "index_map": "uniform_linspace"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--motion-ref", required=True)
    p.add_argument("--source-video", required=True)
    p.add_argument("--target-prompt-file", required=True)
    p.add_argument("--route", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--keyframe-cache", required=True)
    p.add_argument("--mode", choices=("omni_frames", "motion_control"), default="omni_frames")
    p.add_argument("--omni-model", default="kling-video-v3_0_omni")
    p.add_argument("--motion-model", default="kling-video-v3_0")
    p.add_argument("--image-model", default="kling-image-v3_0")
    p.add_argument("--motion-frames", type=int, default=6)
    p.add_argument("--duration", default="5")
    p.add_argument("--resolution", default="720p")
    args = p.parse_args()

    out = Path(args.out)
    work = out.parent
    target = Path(args.target_prompt_file).read_text(encoding="utf-8").strip()
    h, w, n = args.height, args.width, args.num_frames
    t0 = time.time()
    key_png, key_meta = _keyframe(Path(args.source_video), target, Path(args.keyframe_cache), h, w, n, args.image_model)
    motion = load_reference_frames(Path(args.motion_ref), h, w, n)

    if args.mode == "omni_frames":
        idx = np.linspace(0, n - 1, args.motion_frames + 1).round().astype(int)[1:]
        ref_paths = []
        for k, i in enumerate(idx):
            path = work / f"kling_motion_ref_{k + 2}_idx{i:03d}.png"
            motion[i].save(path)
            ref_paths.append(path)
        prompt = OMNI_INSTRUCTION.format(last=len(ref_paths) + 1, target=target)
        image_args = [a for pth in (key_png, *ref_paths) for a in ("--image", str(pth))]
        model = args.omni_model
        res = submit_and_wait(
            "image_to_video", "--model", model, *image_args,
            "--duration", args.duration, "--aspect_ratio", _aspect(h, w),
            "--resolution", args.resolution, "--prefer_multi_shots", "false",
            "--enable_audio", "false", prompt,
            record=work / "kling_submission.json",
        )
        motion_input = {"frames": [str(x) for x in ref_paths], "frame_indices": idx.tolist()}
    else:
        clip = work / "kling_motion_input.mp4"
        save_mp4(motion, clip, args.fps)
        prompt = MOTION_INSTRUCTION.format(target=target)
        model = args.motion_model
        res = submit_and_wait(
            "motion_control", "--model", model, "--image", str(key_png), "--video", str(clip),
            "--motionDirection", "motion_direction", "--resolution", args.resolution,
            "--keepOriginalSound", "false", prompt,
            record=work / "kling_submission.json",
        )
        motion_input = {"video": str(clip)}

    raw = download(first_url(res["works"], "video"), work / "kling_raw.mp4")
    norm = _normalize(raw, out, h, w, n, args.fps)
    meta = {
        "backbone": "kling",
        "mode": args.mode,
        "route": args.route,
        "replicate_index": args.seed,
        "seed_controllable": False,
        "video_model": model,
        "image_model": args.image_model,
        "resolution": args.resolution,
        "duration_sec": args.duration,
        "keyframe": str(key_png),
        "keyframe_generation": {k: key_meta.get(k) for k in ("generationId", "model")},
        "keyframe_credits": (key_meta.get("submitted") or {}).get("creditsConsumed"),
        "motion_input": motion_input,
        "prompt": prompt,
        "generationId": res["generationId"],
        "credits_consumed": res["submitted"].get("creditsConsumed"),
        "raw_video": str(raw),
        "normalization": norm,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"ok": True, "out": str(out), "credits": meta["credits_consumed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
