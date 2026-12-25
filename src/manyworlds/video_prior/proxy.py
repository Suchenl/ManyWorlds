"""Deterministic RGBA proxy: P_t = A_t R_t + (1-A_t) B_t.

The G1 production renderer is swapped in by pointing config `proxy.robot_rgba_dir`
at `outputs/g1_robot_renderer/` (or a frame folder under it). Until that exists,
G2 builds a toy-chain / synthetic-alpha stand-in with the same composite formula.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def alpha_composite(robot_rgb: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    """P = A R + (1-A) B. Arrays are HWC float32 in [0, 1]; alpha is HW or HW1."""
    if robot_rgb.shape != background.shape:
        raise ValueError(f"robot/background shape mismatch: {robot_rgb.shape} vs {background.shape}")
    a = alpha.astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[2] != 1:
        a = a[..., :1]
    return np.clip(a * robot_rgb.astype(np.float32) + (1.0 - a) * background.astype(np.float32), 0.0, 1.0)


def _sorted_pngs(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        raise FileNotFoundError(f"no image frames in {folder}")
    return files


def load_rgb_alpha_dir(robot_rgba_dir: str | Path, *, height: int, width: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load robot RGB + alpha from RGBA PNGs or paired rgb/alpha folders."""
    root = Path(robot_rgba_dir)
    rgb_dir = root / "rgb" if (root / "rgb").is_dir() else root
    alpha_dir = root / "alpha" if (root / "alpha").is_dir() else None
    frames, alphas = [], []
    for path in _sorted_pngs(rgb_dir):
        im = Image.open(path).convert("RGBA").resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(im).astype(np.float32) / 255.0
        frames.append(arr[..., :3])
        if alpha_dir is None:
            alphas.append(arr[..., 3])
        else:
            a_path = alpha_dir / path.name
            a = Image.open(a_path).convert("L").resize((width, height), Image.Resampling.BILINEAR)
            alphas.append(np.asarray(a).astype(np.float32) / 255.0)
    return frames, alphas


def uint8_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
