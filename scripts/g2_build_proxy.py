#!/usr/bin/env python
"""Build the G2 temporary proxy video. Does not wait for G1.

P_t = A_t R_t + (1-A_t) B_t

Robot RGBA comes from:
  1. --robot-rgba-dir (later: outputs/g1_robot_renderer/) if it exists, else
  2. G0 toy planar chain rendered along a q trajectory.

Background is a deterministic robot-free tabletop (no region-dependent noise).
"""
from __future__ import annotations

import argparse, json, math, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manyworlds.video_prior.proxy import alpha_composite, load_rgb_alpha_dir, uint8_image


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "outputs/g2_zero_train/proxies"))
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num-frames", type=int, default=81)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--robot-rgba-dir", default="", help="One-path G1 swap. Empty = toy chain.")
    p.add_argument("--g1-default", default=str(ROOT / "outputs/g1_robot_renderer"))
    return p.parse_args()


def synthetic_tabletop(h: int, w: int) -> np.ndarray:
    """Robot-free lab table: wall, table, red cube, green cylinder, gray tray."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn, xn = yy / max(h - 1, 1), xx / max(w - 1, 1)
    wall = np.stack([0.78 + 0.04 * yn, 0.76 + 0.03 * yn, 0.72 + 0.02 * (1 - xn)], axis=-1)
    table_y0 = 0.58
    table = (yn > table_y0)[:, :, None]
    wood = np.stack([0.45 + 0.08 * xn, 0.32 + 0.04 * yn, 0.18 + 0.03 * xn], axis=-1)
    img = np.where(table, wood, wall)
    def _rect(x0, y0, x1, y1, color):
        m = (xn >= x0) & (xn <= x1) & (yn >= y0) & (yn <= y1)
        img[m] = np.array(color, dtype=np.float32)
    _rect(0.18, 0.70, 0.30, 0.86, (0.82, 0.16, 0.12))  # red cube
    # green cylinder (ellipse)
    cy, cx, ry, rx = 0.76, 0.72, 0.08, 0.045
    ell = ((xn - cx) / rx) ** 2 + ((yn - cy) / ry) ** 2 <= 1.0
    img[ell] = np.array([0.18, 0.62, 0.28], dtype=np.float32)
    _rect(0.40, 0.78, 0.58, 0.90, (0.42, 0.42, 0.44))  # gray tray
    return np.clip(img, 0, 1).astype(np.float32)


def _g1_ready(g1: Path) -> bool:
    if not g1.is_dir():
        return False
    for cand in (g1, g1 / "sample_alpha", g1 / "frames", g1 / "rgb", g1 / "sample_rgba"):
        if cand.is_dir() and any(cand.glob("*.png")):
            return True
    return False


def animate_g0_cutout(height: int, width: int, num_frames: int, g0: Path):
    """CPU fallback: G0 target RGBA sprite translated across the table (known alpha)."""
    rgb = Image.open(g0 / "target.png").convert("RGB")
    a_im = Image.open(g0 / "target_alpha.png").convert("L")
    sprite_h = int(height * 0.55)
    sprite_w = int(width * 0.38)
    rgb = rgb.resize((sprite_w, sprite_h), Image.Resampling.BILINEAR)
    a_im = a_im.resize((sprite_w, sprite_h), Image.Resampling.BILINEAR)
    rgb_np = np.asarray(rgb).astype(np.float32) / 255.0
    a_np = np.asarray(a_im).astype(np.float32) / 255.0
    frames_rgb, frames_a = [], []
    for i in range(num_frames):
        t = i / max(num_frames - 1, 1)
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        x = int((0.04 + 0.28 * s) * width)
        y = int((0.18 + 0.12 * s) * height)
        canvas_r = np.zeros((height, width, 3), dtype=np.float32)
        canvas_a = np.zeros((height, width), dtype=np.float32)
        x1, y1 = min(width, x + sprite_w), min(height, y + sprite_h)
        sl = canvas_r[y:y1, x:x1]
        sa = canvas_a[y:y1, x:x1]
        src_r = rgb_np[: sl.shape[0], : sl.shape[1]]
        src_a = a_np[: sa.shape[0], : sa.shape[1]]
        sl[:] = src_r
        sa[:] = src_a
        frames_rgb.append(canvas_r)
        frames_a.append(canvas_a)
    return frames_rgb, frames_a


def render_toy_rgba(height: int, width: int, num_frames: int, device: str, seed: int):
    import torch
    from manyworlds.rendering import (
        DifferentiableRobotRenderer, PlanarRevoluteChain, make_intrinsics_from_fov, make_planar_link_asset,
    )
    torch.manual_seed(seed)
    dev = torch.device(device)
    lengths = [0.78, 0.62, 0.46]
    fk = PlanarRevoluteChain(lengths, base_xyz=(-0.72, 0.05, 3.0)).to(dev)
    mesh = make_planar_link_asset(lengths, width=0.17, thickness=0.12).to(dev)
    K = make_intrinsics_from_fov(height, width, 48.0, device=dev)
    T_C_W = torch.eye(4, device=dev)
    renderer = DifferentiableRobotRenderer(height=height, width=width, near=0.1, far=10.0, antialias=True)
    q0 = torch.tensor([[0.05, -0.18, 0.10]], device=dev)
    q1 = torch.tensor([[0.62, -0.92, 0.75]], device=dev)
    rgb, alpha = [], []
    with torch.no_grad():
        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            s = 0.5 - 0.5 * math.cos(math.pi * t)
            q = q0 * (1 - s) + q1 * s
            out = renderer.render(fk(q), mesh, K, T_C_W)
            rgb.append(out.rgb[0].clamp(0, 1).cpu().numpy())
            alpha.append(out.alpha[0, ..., 0].clamp(0, 1).cpu().numpy())
    return rgb, alpha


def write_mp4(frame_dir: Path, mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(frame_dir / "%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4),
    ]
    try:
        subprocess.run(cmd, check=True)
        return
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print("ffmpeg unavailable, falling back to imageio:", exc)
    import imageio
    paths = sorted(frame_dir.glob("*.png"))
    writer = imageio.get_writer(str(mp4), fps=fps, codec="libx264", quality=8)
    try:
        for p in paths:
            writer.append_data(np.asarray(Image.open(p).convert("RGB")))
    finally:
        writer.close()


def main():
    args = _parse()
    out = Path(args.out)
    for sub in ("frames", "robot_rgb", "alpha", "background"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    g1 = Path(args.robot_rgba_dir) if args.robot_rgba_dir else Path(args.g1_default)
    source = "g1_robot_renderer"
    if _g1_ready(g1):
        robot_rgb, alpha = load_rgb_alpha_dir(g1, height=args.height, width=args.width)
        if len(robot_rgb) < args.num_frames:
            robot_rgb = robot_rgb + [robot_rgb[-1]] * (args.num_frames - len(robot_rgb))
            alpha = alpha + [alpha[-1]] * (args.num_frames - len(alpha))
        robot_rgb, alpha = robot_rgb[: args.num_frames], alpha[: args.num_frames]
    else:
        try:
            source = "g0_toy_planar_chain"
            robot_rgb, alpha = render_toy_rgba(args.height, args.width, args.num_frames, args.device, args.seed)
        except Exception as exc:
            print("TOY_RENDER_FALLBACK", type(exc).__name__, exc)
            source = "g0_target_rgba_cutout_cpu"
            robot_rgb, alpha = animate_g0_cutout(
                args.height, args.width, args.num_frames, ROOT / "outputs/render_gradient_canary"
            )

    bg = synthetic_tabletop(args.height, args.width)
    proxies = [alpha_composite(r, a, bg) for r, a in zip(robot_rgb, alpha)]
    for i, (p, r, a) in enumerate(zip(proxies, robot_rgb, alpha)):
        uint8_image(p).save(out / "frames" / f"{i:05d}.png")
        uint8_image(r).save(out / "robot_rgb" / f"{i:05d}.png")
        uint8_image(np.repeat(a[..., None], 3, axis=2)).save(out / "alpha" / f"{i:05d}.png")
        uint8_image(bg).save(out / "background" / f"{i:05d}.png")
    uint8_image(proxies[0]).save(out / "first_frame.png")
    uint8_image(bg).save(out / "background_static.png")
    write_mp4(out / "frames", out / "proxy_composited.mp4", args.fps)
    meta = {
        "formula": "P_t = A_t R_t + (1-A_t) B_t",
        "robot_source": source,
        "g1_swap_path": str(Path(args.g1_default)),
        "height": args.height, "width": args.width,
        "num_frames": args.num_frames, "fps": args.fps, "seed": args.seed,
        "background": "synthetic_robot_free_tabletop",
        "ti2v_first_frame": "proxy first frame (no external real capture yet)",
        "notes": "No region-dependent noise. Swapping G1 is one config path: proxy.robot_rgba_dir.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    # ponytail: compositing identity check
    recon = alpha_composite(robot_rgb[0], alpha[0], bg)
    err = float(np.abs(recon - proxies[0]).max())
    assert err < 1e-6, err
    print("PROXY_OK", out / "proxy_composited.mp4")


if __name__ == "__main__":
    sys.exit(main())
