#!/usr/bin/env python3
"""Prepare source-aligned RoboRender inputs; --max-frames N creates a separate
untracked N-frame canary without overwriting the full source package.
No model downloads or generation are performed.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ID = "rt-piper_arx-open_door_microwave-pm7265-clean-art0-head"
SOURCE = ROOT / "outputs/bench/sources" / SOURCE_ID
BASE_OUTPUT = Path(__file__).resolve().parent / "media/inputs/roborender_robotwin_head"


def prefix_video(src: Path, dst: Path, fps: float, max_frames: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(dst), fps=fps, codec="libx264", macro_block_size=1,
                                ffmpeg_params=["-crf", "0", "-pix_fmt", "yuv444p"])
    reader = imageio.get_reader(str(src))
    count = 0
    try:
        for frame in reader:
            if count >= max_frames:
                break
            writer.append_data(frame)
            count += 1
    finally:
        reader.close()
        writer.close()
    if count != max_frames:
        raise RuntimeError(f"Expected {max_frames} frames in {src}, decoded {count}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        ap.error("--max-frames must be positive")
    output = (BASE_OUTPUT if args.max_frames is None else
              BASE_OUTPUT.with_name(BASE_OUTPUT.name + "_canary" + str(args.max_frames)))
    view = output / "head"
    meta = json.loads((SOURCE / "source.json").read_text())
    controls = json.loads((SOURCE / "inputs_meta.json").read_text())
    for name in ("depth", "seg"):
        if controls["controls"][name]["provenance"] != "sim_gt":
            raise ValueError(f"{name} is not source-aligned simulation GT")
    fps = float(meta["fps"])
    if fps <= 0:
        raise ValueError("Source fps must be positive")
    (view / "depth").mkdir(parents=True, exist_ok=True)
    (view / "mask").mkdir(parents=True, exist_ok=True)
    depth = view / "depth/original_depth_vda.mp4"
    if args.max_frames is None:
        shutil.copy2(SOURCE / "controls/depth.mp4", depth)
    else:
        prefix_video(SOURCE / "controls/depth.mp4", depth, fps, args.max_frames)
    (output / "original_instruction.txt").write_text(meta["task_sentence"].strip() + "\n")
    mask = view / "mask/rgb_robot.mp4"
    writer = imageio.get_writer(str(mask), fps=fps, codec="libx264",
                                macro_block_size=1,
                                ffmpeg_params=["-crf", "0", "-pix_fmt", "yuv444p"])
    reader = imageio.get_reader(str(SOURCE / "controls/seg.mp4"))
    fractions = []
    try:
        for frame in reader:
            if args.max_frames is not None and len(fractions) >= args.max_frames:
                break
            rgb = np.asarray(frame, dtype=np.int16)
            robot = np.max(np.abs(rgb - 200), axis=2) <= 12
            fractions.append(float(robot.mean()))
            writer.append_data(np.repeat((robot.astype(np.uint8) * 255)[..., None],
                                         3, axis=2))
    finally:
        reader.close()
        writer.close()
    if not fractions or (args.max_frames is not None and
                         len(fractions) != args.max_frames):
        raise RuntimeError("Mask controls do not match requested frame count")
    if not 0.002 <= float(np.mean(fractions)) <= 0.10:
        raise ValueError("Implausible mean robot mask coverage")
    manifest = {
        "source_id": SOURCE_ID, "prepared_frames": len(fractions),
        "source_fps": fps, "output_fps": fps,
        "source_size": [meta["width"], meta["height"]],
        "depth_input": str(depth.relative_to(output)),
        "depth_provenance": "source-aligned sim-GT depth (prefix re-encoded if trimmed)",
        "mask_input": str(mask.relative_to(output)),
        "mask_provenance": "source-aligned sim-GT segmentation RGB(200,200,200), tolerance 12",
        "robot_mask_fraction_mean": float(np.mean(fractions)),
        "robot_mask_fraction_min": float(np.min(fractions)),
        "robot_mask_fraction_max": float(np.max(fractions)),
        "task_instruction": meta["task_sentence"],
        "robot_only_replay_used": False,
        "is_truncated_canary": args.max_frames is not None,
    }
    (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"directory": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
