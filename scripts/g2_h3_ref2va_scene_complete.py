#!/usr/bin/env python
"""Priority test: MiniMax-H3 Ref2VA with a RoboTwin-rendered robot video as <Video 1>.

Keep the robot's appearance and joint trajectory. Complete a physically
plausible tabletop scene in which the gripper grasps a red apple.
This is Ref2VA, not FL2VA latent SDEdit.

If H3_SERVER_URL is set, this process is a client and does not load weights.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

PROMPT = """subject_definitions:
<Subject 1> is the Aloha-AgileX dual-arm tabletop robot in <Video 1>: two 6-DoF ARX-style white-and-black arms with parallel-jaw grippers on a shared white torso and mast, glossy painted covers, visible joint hardware, AGILEX marking on the forearm.
<Video 1> is the source rendered robot video. It supplies the exact camera framing, the exact robot appearance, and the exact arm and gripper motion over time. The gray grid floor in <Video 1> is not a scene to keep; it is only the render backdrop.

summary:
[reference generation] Generate a photoreal live-action tabletop video whose robot is <Subject 1> copied from <Video 1>. Fully preserve <Subject 1>'s appearance and the entire joint-space trajectory and gripper motion from <Video 1>. Replace the empty gray render backdrop with a physically plausible wooden kitchen table and a real red apple so that the same gripper motion reads as reaching for and grasping the apple. Do not invent extra robot links, do not retarget the arms, do not change timing.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identity, white/black AgileX materials, dual-arm kinematics, gripper aperture, and the frame-by-frame 3D motion from <Video 1> are kept exactly.
<Video 1> (motion and appearance source): fully_preserved for the robot layer and camera; not preserved for the gray grid background, which is replaced by a real tabletop.

detailed_description:
The target video is realistic photographic live action, 24 fps, static camera matching <Video 1>.
[Shot 1] The shot matches the camera of <Video 1>. <Subject 1> occupies the same pixels and silhouette as in <Video 1> at every moment. A light wooden table sits under the arms at a height consistent with the gripper path. A single red apple rests on the table where the approaching gripper will meet it. Soft indoor daylight, no text, no watermark. As the arms move exactly as in <Video 1>, one gripper closes around the apple with physically plausible contact: the apple stays put until the jaws close, then lifts only if the gripper actually clamps it. Gripper jaws and the apple must keep physical contact only: no interpenetration, no clipping through the fruit. The unused arm follows <Video 1> and does not hallucinate extra objects. Shadows of the arms fall on the table in agreement with the lighting.

overall_soundscape:
Quiet indoor room tone, faint servo whir consistent with the robot motion, a soft contact tap if the gripper meets the apple. No music, no speech.

non_diegetic_music:
None.
"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--robot-rgb-dir", default=str(REPO / "outputs/g2_zero_train/proxies/robot_rgb"))
    p.add_argument("--out", default=str(REPO / "outputs/g2_zero_train/minimax_h3/ref2va_tabletop_apple.mp4"))
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Park H3 weights on CPU (slow). Default is GPU-resident; also H3_CPU_OFFLOAD=1.",
    )
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--picture", default=None)
    p.add_argument("--lora", default=None)
    p.add_argument("--lora-alpha", type=float, default=8.0)
    args = p.parse_args()
    prompt = PROMPT
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if args.prompt is not None:
        prompt = args.prompt
    if not str(prompt).strip():
        raise ValueError("prompt must be non-empty")

    server = os.environ.get("H3_SERVER_URL", "").strip()
    if server:
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(REPO / "scripts" / "h3_ref2va_client.py"),
                "--server",
                server,
                "--robot-rgb-dir",
                args.robot_rgb_dir,
                "--out",
                args.out,
                "--prompt",
                prompt,
                *(["--picture", args.picture] if args.picture else []),
                "--height",
                str(args.height),
                "--width",
                str(args.width),
                "--num-frames",
                str(args.num_frames),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
            ],
        )

    from manyworlds.video_prior.h3_ref2va import load_pipeline, offline, run_ref2va_job

    offline()
    pipe, lora_audit, vram = load_pipeline(
        cpu_offload=args.cpu_offload, lora=args.lora, lora_alpha=args.lora_alpha
    )
    summary = run_ref2va_job(
        pipe,
        robot_rgb_dir=args.robot_rgb_dir,
        out=args.out,
        prompt=prompt,
        picture=args.picture,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        steps=args.steps,
        seed=args.seed,
        lora=args.lora,
        lora_alpha=args.lora_alpha if args.lora else None,
        lora_audit=lora_audit,
        vram_config=vram,
        cpu_offload=args.cpu_offload,
    )
    return 0 if summary.get("output_path") and not summary.get("error") else 2


if __name__ == "__main__":
    sys.exit(main())
