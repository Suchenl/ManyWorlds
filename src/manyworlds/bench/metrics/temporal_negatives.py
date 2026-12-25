"""Temporal known-answer negatives for the v9 video-quality metrics, built from an edited positive (a kinematic replay
whose robot motion equals the source). Every perturbation acts on the analysis grid (the strided frames every v8 / v9
metric sees) and is deterministic given ``seed``.

  flicker       per-frame global gain 1 + a*u_t and per-channel gain 1 + a/2*v_tc, u, v ~ U(-1, 1); a = magnitude
  freeze        frames t0 .. t0+k-1 repeat frame t0, then the clip jumps back to the original frame t0+k; k = magnitude
  robot_blur    Gaussian blur (sigma = magnitude px) of the dilated robot region on WINDOW frames from t0
  robot_noise   additive Gaussian texture noise (std = magnitude, 0-255) on the dilated robot region on WINDOW frames
  robot_jitter  on every other frame the robot region is pasted shifted by magnitude px (x and y)
  identity      control (not a negative): the frames unchanged, e.g. to re-track the positive in the same run

Hallucination negative (GHOST_TYPES) and appearance-invariance controls (INVARIANCE: an edit family may do this by
design, so a structure metric should NOT flag it):
  ghost         the robot region mirrored left-right (shifted by half the width when the mirror lands on the robot),
                blurred, alpha-blended (alpha = magnitude) on every frame wherever it falls outside the source robot
                support of the whole clip: an extra arm that follows no recorded action
  robot_recolor the dilated robot region re-coloured to hue = magnitude (degrees), keeping its grey shading
  relight       whole clip: gamma = magnitude and a fixed horizontal shading ramp (no temporal change)
"""

from __future__ import annotations

import numpy as np

from .video_quality import GHOST_SUPPORT_FRAC, disk_dilate, gray, support_region

NEG_TYPES = {"flicker": (0.04, 0.08, 0.16), "freeze": (4, 8), "robot_blur": (2.0, 6.0),
             "robot_noise": (20.0, 50.0), "robot_jitter": (2, 4, 8)}
GHOST_TYPES = {"ghost": (0.5, 1.0)}
INVARIANCE = {"robot_recolor": (60, 240), "relight": (0.6, 1.6)}
WINDOW = 8
MASK_DILATE = 3
GHOST_SIGMA = 1.5
GHOST_MIN_FRAC = 0.003
RELIGHT_RAMP = 0.3


def variants() -> list[tuple[str, float]]:
    return [(k, m) for k, mags in NEG_TYPES.items() for m in mags]


def extra_variants() -> list[tuple[str, float]]:
    return [(k, m) for d in (GHOST_TYPES, INVARIANCE) for k, mags in d.items() for m in mags]


def variant_name(kind: str, mag: float) -> str:
    return f"{kind}@{mag:g}"


def parse_variant(name: str) -> tuple[str, float]:
    k, m = name.split("@")
    return k, float(m)


def onset(T: int, length: int, rng: np.random.Generator) -> int:
    """Start frame of a ``length``-frame event inside the middle half of the clip (clamped for short clips)."""
    lo, hi = T // 4, max(T // 4 + 1, (3 * T) // 4 - length + 1)
    return int(min(rng.integers(lo, hi), max(0, T - length)))


def flicker(frames: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    T = len(frames)
    g = 1 + amp * rng.uniform(-1, 1, (T, 1, 1, 1)) + 0.5 * amp * rng.uniform(-1, 1, (T, 1, 1, 3))
    return np.clip(frames.astype(np.float32) * g, 0, 255).round().astype(np.uint8)


def freeze(frames: np.ndarray, k: int, t0: int) -> np.ndarray:
    out = frames.copy()
    out[t0:t0 + k] = frames[t0]
    return out


def _region(mask: np.ndarray) -> np.ndarray:
    return disk_dilate(mask, MASK_DILATE)


def robot_blur(frames: np.ndarray, mask: np.ndarray, sigma: float, t0: int, w: int = WINDOW) -> np.ndarray:
    import cv2

    out = frames.copy()
    reg = _region(mask)
    for t in range(t0, min(len(frames), t0 + w)):
        b = cv2.GaussianBlur(frames[t], (0, 0), sigma)
        out[t][reg[t]] = b[reg[t]]
    return out


def robot_noise(frames: np.ndarray, mask: np.ndarray, std: float, t0: int, rng: np.random.Generator,
                w: int = WINDOW) -> np.ndarray:
    out = frames.copy()
    reg = _region(mask)
    for t in range(t0, min(len(frames), t0 + w)):
        n = rng.normal(0, std, frames.shape[1:]).astype(np.float32)
        f = frames[t].astype(np.float32) + n
        out[t][reg[t]] = np.clip(f, 0, 255).round().astype(np.uint8)[reg[t]]
    return out


def robot_jitter(frames: np.ndarray, mask: np.ndarray, px: int) -> np.ndarray:
    """Odd frames: the robot pixels (dilated mask) pasted ``px`` to the right and down; the uncovered original robot
    pixels stay (a real jitter leaves a ghost edge too)."""
    out = frames.copy()
    reg = _region(mask)
    for t in range(1, len(frames), 2):
        f = np.roll(frames[t], (px, px), axis=(0, 1))
        m = np.roll(reg[t], (px, px), axis=(0, 1))
        m[:px] = False
        m[:, :px] = False
        out[t][m] = f[m]
    return out


def ghost(frames: np.ndarray, mask: np.ndarray, alpha: float) -> tuple[np.ndarray, dict]:
    import cv2

    reg = _region(mask)
    outside = ~support_region(mask, None, GHOST_SUPPORT_FRAC)
    w = frames.shape[2]
    cands = {"mirror": (frames[:, :, ::-1], reg[:, :, ::-1]),
             "shift": (np.roll(frames, w // 2, 2), np.roll(reg, w // 2, 2))}
    fr = {k: float((m & outside).mean()) for k, (_, m) in cands.items()}
    mode = "mirror" if fr["mirror"] >= GHOST_MIN_FRAC else max(fr, key=fr.get)
    src, m = cands[mode]
    place = m & outside
    out = frames.astype(np.float32).copy()
    for t in range(len(frames)):
        if place[t].any():
            layer = cv2.GaussianBlur(src[t], (0, 0), GHOST_SIGMA).astype(np.float32)
            out[t][place[t]] = (1 - alpha) * out[t][place[t]] + alpha * layer[place[t]]
    return np.clip(out, 0, 255).round().astype(np.uint8), {"mode": mode, "ghost_frac": round(fr[mode], 5)}


def robot_recolor(frames: np.ndarray, mask: np.ndarray, hue: float) -> np.ndarray:
    import colorsys

    reg = _region(mask)
    c = np.asarray(colorsys.hsv_to_rgb((hue % 360) / 360.0, 0.8, 1.0), np.float32)
    c = c / max(float(gray(c[None, None, None] * 255.0)[0, 0, 0]) / 255.0, 1e-3)
    tint = gray(frames)[..., None] * c
    out = frames.copy()
    out[reg] = np.clip(tint[reg], 0, 255).round().astype(np.uint8)
    return out


def relight(frames: np.ndarray, gamma: float) -> np.ndarray:
    w = frames.shape[2]
    ramp = 1 + RELIGHT_RAMP * np.linspace(-1, 1, w, dtype=np.float32)[None, None, :, None]
    f = 255.0 * (frames.astype(np.float32) / 255.0) ** gamma * ramp
    return np.clip(f, 0, 255).round().astype(np.uint8)


def make(name: str, frames: np.ndarray, robot_mask: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """(perturbed frames, meta) for a ``variant_name``."""
    kind, mag = parse_variant(name)
    rng = np.random.default_rng(seed)
    T = len(frames)
    meta: dict = {"kind": kind, "mag": mag, "seed": seed}
    if kind == "identity":
        return frames, meta
    if kind == "flicker":
        return flicker(frames, mag, rng), meta
    if kind == "freeze":
        k = int(mag)
        meta["t0"] = t0 = onset(T, k + 1, rng)
        return freeze(frames, k, t0), meta
    if kind in ("robot_blur", "robot_noise"):
        meta["t0"] = t0 = onset(T, WINDOW, rng)
        if kind == "robot_blur":
            return robot_blur(frames, robot_mask, mag, t0), meta
        return robot_noise(frames, robot_mask, mag, t0, rng), meta
    if kind == "robot_jitter":
        return robot_jitter(frames, robot_mask, int(mag)), meta
    if kind == "ghost":
        out, m = ghost(frames, robot_mask, mag)
        return out, {**meta, **m}
    if kind == "robot_recolor":
        return robot_recolor(frames, robot_mask, mag), meta
    if kind == "relight":
        return relight(frames, mag), meta
    raise ValueError(f"unknown negative {name!r}")
