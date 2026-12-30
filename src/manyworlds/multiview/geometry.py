"""GT-geometry correspondences between synchronized views (backward warping with a depth test)."""
from __future__ import annotations

import numpy as np


def backproject(depth: np.ndarray, K: np.ndarray, E: np.ndarray) -> np.ndarray:
    """(H,W) depth -> (H,W,3) world points. E is world->camera."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    pc = rays * depth[..., None]
    Einv = np.linalg.inv(E)
    return pc @ Einv[:3, :3].T + Einv[:3, 3]


def correspond(tgt: dict, src: dict, t: int, rel_tol: float = 0.03, abs_tol: float = 0.01):
    """Pixel map target(t) -> source(t) for static, co-visible surfaces.

    Returns (map_x, map_y, valid) in source pixel coordinates (cv2.remap convention, pixel centres at
    integer + 0.5 handled by subtracting 0.5).
    """
    d_t = tgt["depth"][t]
    H, W = d_t.shape
    pw = backproject(d_t, tgt["K"][t], tgt["E"][t])
    Es, Ks = src["E"][t], src["K"][t]
    pc = pw @ Es[:3, :3].T + Es[:3, 3]
    z = pc[..., 2]
    zs = np.where(z > 1e-4, z, 1.0)
    us = Ks[0, 0] * pc[..., 0] / zs + Ks[0, 2]
    vs = Ks[1, 1] * pc[..., 1] / zs + Ks[1, 2]
    Hs, Ws = src["depth"][t].shape
    ui, vi = np.floor(us).astype(int), np.floor(vs).astype(int)
    inb = (z > 1e-4) & (ui >= 0) & (ui < Ws) & (vi >= 0) & (vi < Hs) & (d_t > 0)
    uc, vc = np.clip(ui, 0, Ws - 1), np.clip(vi, 0, Hs - 1)
    d_s = src["depth"][t][vc, uc]
    vis = np.abs(d_s - z) < (abs_tol + rel_tol * z)
    static = ~tgt["dyn"][t] & ~src["dyn"][t][vc, uc]
    valid = inb & vis & static & (d_s > 0)
    return (us - 0.5).astype(np.float32), (vs - 0.5).astype(np.float32), valid


def warp(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, valid: np.ndarray, fill=0) -> np.ndarray:
    import cv2

    out = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[~valid] = fill
    return out


def latent_frame_ranges(n_frames: int, n_latent: int) -> list[tuple[int, int]]:
    """H3 VAE is causal f16t4 over 17-frame clips (5 latents) plus a 5-frame head (2 latents);
    approximate every latent frame by a contiguous, equal share of the clip."""
    edges = np.round(np.linspace(0, n_frames, n_latent + 1)).astype(int)
    return [(int(a), max(int(b), int(a) + 1)) for a, b in zip(edges[:-1], edges[1:])]


def token_mask(valid: np.ndarray, n_latent: int, cell: int = 32, thresh: float = 0.9) -> np.ndarray:
    """(T,H,W) pixel validity -> (n_latent, H/cell, W/cell) {0,1}: a token is known when at least
    ``thresh`` of its pixels are valid in every frame it covers."""
    T, H, W = valid.shape
    frac = valid.reshape(T, H // cell, cell, W // cell, cell).mean((2, 4))
    out = np.zeros((n_latent, H // cell, W // cell), np.float32)
    for l, (a, b) in enumerate(latent_frame_ranges(T, n_latent)):
        out[l] = (frac[a:b].min(0) >= thresh).astype(np.float32)
    return out


def latent_t(n_frames: int) -> int:
    return ((n_frames - 5) // 17) * 5 + 2
