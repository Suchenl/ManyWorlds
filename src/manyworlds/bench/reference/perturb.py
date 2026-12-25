"""Simulator-free perturbation primitives for answer-known reference videos.

Everything here is numpy only (CPU unit-testable). Conventions:
  T frames, index t = 0..T-1; qpos arrays are (T, nq);
  cameras are OpenCV (x right, y down, z forward), ``T_C_W`` maps world -> camera;
  pixel (u, v) = (column, row), row 0 at the top of the image.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- time profiles
def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp(T: int, start: int, length: int) -> np.ndarray:
    """(T,) weights: 0 before ``start``, smooth rise over ``length`` frames, then 1."""
    t = np.arange(T, dtype=np.float64)
    if length <= 0:
        return (t >= start).astype(np.float64)
    return smoothstep((t - start) / float(length))


def linear_ramp(T: int) -> np.ndarray:
    """0 at the first frame, 1 at the last."""
    return np.linspace(0.0, 1.0, T) if T > 1 else np.zeros(T)


def interval_profile(T: int, start: int, end: int, hold_to_end: bool, rise_frac: float = 0.4,
                     fall_frac: float = 0.3) -> np.ndarray:
    """Weights that are 0 outside [start, end). Inside they rise to 1 over ``rise_frac`` of the
    interval; unless ``hold_to_end`` they fall back to 0 over the last ``fall_frac``."""
    w = np.zeros(T)
    n = max(int(end) - int(start), 1)
    k = np.arange(n, dtype=np.float64)
    up = smoothstep(k / max(rise_frac * n, 1.0))
    if not hold_to_end:
        down = smoothstep((n - 1 - k) / max(fall_frac * n, 1.0))
        up = np.minimum(up, down)
    w[start:start + n] = up[: max(0, min(n, T - start))]
    if hold_to_end:
        w[start + n:] = 1.0
    return w


# ---------------------------------------------------------------- time warp / shifts
def time_warp_map(T: int, s: float) -> np.ndarray:
    """Fractional source index per output frame, tau(u) = u + s u (1 - u) (u = t / (T-1)).

    Keeps the first and last frame, is strictly monotone for |s| < 1, plays the motion at
    speed 1 + s at the start and 1 - s at the end; the peak lag is s (T-1) / 4 frames."""
    if not -1.0 < s < 1.0:
        raise ValueError(f"time warp strength must be in (-1, 1), got {s}")
    if T < 2:
        return np.zeros(T)
    u = np.linspace(0.0, 1.0, T)
    return (T - 1) * (u + s * u * (1.0 - u))


def resample_series(x: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``x`` (T, ...) at fractional indices ``tau``."""
    x = np.asarray(x)
    T = x.shape[0]
    tau = np.clip(np.asarray(tau, dtype=np.float64), 0.0, T - 1)
    i0 = np.floor(tau).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    a = (tau - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    return (1.0 - a) * x[i0] + a * x[i1]


def resample_qpos(qpos: np.ndarray, tau: np.ndarray, quat_slices: list[slice] = ()) -> np.ndarray:
    """Resample a qpos trajectory; free-joint quaternion slices are sign-aligned and renormalized."""
    q = np.asarray(qpos, dtype=np.float64).copy()
    for sl in quat_slices:
        for t in range(1, len(q)):
            if np.dot(q[t, sl], q[t - 1, sl]) < 0:
                q[t, sl] *= -1.0
    out = resample_series(q, tau)
    for sl in quat_slices:
        out[:, sl] /= np.linalg.norm(out[:, sl], axis=1, keepdims=True)
    return out


def shift_series(x: np.ndarray, k: int) -> np.ndarray:
    """y[t] = x[t - k] with edge hold: k > 0 delays events by k frames, k < 0 advances them."""
    x = np.asarray(x)
    idx = np.clip(np.arange(len(x)) - int(k), 0, len(x) - 1)
    return x[idx]


def change_points(b: np.ndarray) -> np.ndarray:
    """Frames t where b[t] != b[t-1]."""
    b = np.asarray(b).astype(bool)
    return np.flatnonzero(b[1:] != b[:-1]) + 1


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal [start, end) runs where ``mask`` is True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]


def first_true(mask: np.ndarray, default: int | None = None) -> int | None:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(idx[0]) if len(idx) else default


# ---------------------------------------------------------------- cameras
def intrinsics_from_fovy(fovy_deg: float, height: int, width: int) -> np.ndarray:
    """MuJoCo cameras: vertical fov, square pixels, principal point at the image center."""
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def mujoco_camera_T_C_W(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """MuJoCo camera frame (x right, y up, looks along -z) -> OpenCV world-to-camera 4x4."""
    R_wc = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ np.asarray(cam_xpos, dtype=np.float64)
    return T


def project(K: np.ndarray, T_C_W: np.ndarray, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, 2) pixel coordinates and (N,) camera depth z of world points."""
    p = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    pc = p @ T_C_W[:3, :3].T + T_C_W[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def image_plane_direction(T_C_W: np.ndarray, horizontal: bool = True) -> np.ndarray:
    """Unit world direction of the camera's +x (image right) axis, optionally flattened to the
    world horizontal plane so that an offset along it keeps height and moves across the image."""
    d = T_C_W[:3, :3].T @ np.array([1.0, 0.0, 0.0])
    if horizontal:
        d = d.copy()
        d[2] = 0.0
    n = np.linalg.norm(d)
    if n < 1e-9:
        raise ValueError("camera x axis is vertical; no horizontal image-plane direction")
    return d / n


# ---------------------------------------------------------------- end-effector / object
def offset_poses(poses: np.ndarray, offset: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Translate (T, 4, 4) world poses by ``weights[t] * offset``; orientation is kept."""
    out = np.array(poses, dtype=np.float64, copy=True)
    out[:, :3, 3] += np.asarray(weights, dtype=np.float64)[:, None] * np.asarray(offset, dtype=np.float64)[None]
    return out


def offset_points(points: np.ndarray, offset: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) + np.asarray(weights)[:, None] * np.asarray(offset)[None]


def scale_schedule(T: int, amount: float) -> np.ndarray:
    """Uniform object scale per frame: 1 at the first frame, 1 + amount at the last."""
    return 1.0 + float(amount) * linear_ramp(T)


def hold_after(x: np.ndarray, t0: int) -> np.ndarray:
    """x[t] for t < t0, x[t0] afterwards (object left behind at t0)."""
    y = np.array(x, copy=True)
    y[t0:] = y[t0]
    return y


def choose_rest_interval(at_rest: np.ndarray, contact: np.ndarray, min_len: int = 12) -> tuple[int, int, bool] | None:
    """Longest run where the object rests without contact; prefers the tail (after release).
    Returns (start, end, is_tail) or None."""
    free = np.asarray(at_rest, dtype=bool) & ~np.asarray(contact, dtype=bool)
    rs = [r for r in runs(free) if r[1] - r[0] >= min_len]
    if not rs:
        return None
    T = len(free)
    tail = [r for r in rs if r[1] == T and r[0] > 0]
    if tail:
        s, e = tail[0]
        return s, e, True
    s, e = max(rs, key=lambda r: r[1] - r[0])
    return s, e, e == T


# ---------------------------------------------------------------- background warp
def warp_field(height: int, width: int, amp_px: float, weight: float, phase_t: float, seed: int = 0,
               n_waves: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Smooth displacement field (dx, dy) in pixels whose max magnitude is ``amp_px * weight``.
    Low spatial frequency (<= 2 cycles per image); ``phase_t`` in [0, 1] drifts the phases."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    xn, yn = xx / width, yy / height
    dx = np.zeros((height, width))
    dy = np.zeros((height, width))
    for _ in range(n_waves):
        kx, ky = rng.uniform(0.5, 2.0, size=2) * rng.choice([-1, 1], size=2)
        ph = rng.uniform(0, 2 * np.pi, size=2)
        drift = rng.uniform(0.5, 1.5) * 2 * np.pi * phase_t
        dx += np.sin(2 * np.pi * (kx * xn + ky * yn) + ph[0] + drift)
        dy += np.cos(2 * np.pi * (ky * xn - kx * yn) + ph[1] + drift)
    mag = np.sqrt(dx * dx + dy * dy).max()
    s = amp_px * weight / mag if mag > 0 else 0.0
    return (dx * s).astype(np.float32), (dy * s).astype(np.float32)


def remap_bilinear(img: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """out[y, x] = img[y + dy, x + dx] (bilinear, edge clamp)."""
    try:
        import cv2

        H, W = dx.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    except ImportError:
        pass
    H, W = dx.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    x = np.clip(xx + dx, 0, W - 1)
    y = np.clip(yy + dy, 0, H - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    ax, ay = (x - x0)[..., None], (y - y0)[..., None]
    im = img.astype(np.float64).reshape(H, W, -1)
    out = (im[y0, x0] * (1 - ax) * (1 - ay) + im[y0, x1] * ax * (1 - ay)
           + im[y1, x0] * (1 - ax) * ay + im[y1, x1] * ax * ay)
    return out.reshape(img.shape).round().astype(img.dtype) if img.dtype == np.uint8 else out.reshape(img.shape)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return m.copy()
    try:
        import cv2

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(m.astype(np.uint8), k) > 0
    except ImportError:
        out = m.copy()
        H, W = m.shape
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                sh = np.zeros_like(m)
                sh[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
                    m[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
                out |= sh
        return out


def warp_background(frame: np.ndarray, fg_mask: np.ndarray, plate: np.ndarray | None,
                    dx: np.ndarray, dy: np.ndarray, fg_dilate: int = 3) -> np.ndarray:
    """Warp only the background. Foreground pixels (dilated ``fg_mask``) are copied unchanged;
    before warping they are filled from ``plate`` (a render with the foreground hidden) so that
    foreground colors never smear into the warped background."""
    fg = dilate(fg_mask, fg_dilate)
    src = frame.copy()
    if plate is not None:
        src[fg] = plate[fg]
    out = remap_bilinear(src, dx, dy)
    out[fg] = frame[fg]
    return out
