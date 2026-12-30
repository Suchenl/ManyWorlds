"""Point-tracker wrappers with one interface: RGB frames + first-frame query points -> tracks + visibility.

    tracker = make_tracker("cowtracker")            # or "tapnextpp"
    res = tracker.track(frames, queries)            # frames (T, H, W, 3) uint8 RGB, queries (N, 2) xy
    res.tracks  (T, N, 2) float32 xy pixels in the input frame resolution
    res.visible (T, N) bool

Code packages are imported lazily. Set ``COWTRACKER_REPO`` / ``TAPNET_REPO`` to a source checkout if the
package is not pip-installed. Weights come from configs/model_paths.yaml via ``paths.resolve``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackResult:
    tracks: np.ndarray
    visible: np.ndarray


def _add_repo(env: str) -> None:
    repo = os.environ.get(env)
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)


def bilinear_sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample (H, W, C) ``field`` at (N, 2) xy points with edge clamping -> (N, C)."""
    h, w = field.shape[:2]
    x = np.clip(pts[:, 0], 0, w - 1)
    y = np.clip(pts[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    f = field.reshape(h, w, -1)
    top = f[y0, x0] * (1 - ax) + f[y0, x1] * ax
    bot = f[y1, x0] * (1 - ax) + f[y1, x1] * ax
    return top * (1 - ay) + bot * ay


def patch_aligned_size(height: int, width: int, max_side: int, patch: int = 112) -> tuple[int, int]:
    """(h, w) with both sides multiples of ``patch`` and the long side <= max_side. 112 = lcm of the ViT patch
    (14) and the stride-16 ResNet decoder, which otherwise fails on odd feature sizes."""
    s = min(1.0, max_side / max(height, width))
    return (max(patch, int(round(height * s / patch)) * patch), max(patch, int(round(width * s / patch)) * patch))


class CoWTrackerWrapper:
    """CoWTracker is dense: it predicts a track for every first-frame pixel; queries are read out by
    bilinear sampling of the dense (T, h, w, 2) field at the query locations. Frames are resized so both
    sides are multiples of 112 (official demo: 336 x 560); visibility = vis * conf > 0.1 as in the demo."""

    name = "cowtracker"

    def __init__(self, checkpoint: str | None = None, windowed: bool = True, device: str = "cuda",
                 half: bool = True, max_side: int = 560, vis_thresh: float = 0.1):
        import torch

        _add_repo("COWTRACKER_REPO")
        from cowtracker import CoWTracker, CoWTrackerWindowed

        if checkpoint is None:
            from ..paths import resolve

            p = resolve("metrics", "cowtracker")
            if p.is_dir():
                p = sorted(p.glob("*.pth"))[0]
            checkpoint = str(p)
        cls = CoWTrackerWindowed if windowed else CoWTracker
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if half else torch.float32
        self.model = cls.from_checkpoint(checkpoint, device=device, dtype=self.dtype)
        if device != "cpu" and torch.cuda.get_device_capability()[0] >= 10:
            # CoWTracker pins xformers flash-attn 3 on sm>=90, which rejects Blackwell (sm100); let xformers
            # pick a supported kernel instead.
            for m in self.model.modules():
                if hasattr(m, "flash_ops"):
                    m.flash_ops = None
        self.max_side = max_side
        self.vis_thresh = vis_thresh

    def track(self, frames: np.ndarray, queries: np.ndarray) -> TrackResult:
        import cv2

        torch = self.torch
        H, W = frames.shape[1:3]
        h, w = patch_aligned_size(H, W, self.max_side)
        small = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])
        sx, sy = w / W, h / H
        video = torch.from_numpy(small).permute(0, 3, 1, 2).float().to(self.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device != "cpu"):
            pred = self.model(video=video)
        tr = pred["track"][0].float().cpu().numpy()                                   # (T, h, w, 2) xy resized
        vis = (pred["vis"][0].float() * pred["conf"][0].float()).cpu().numpy()        # (T, h, w)
        q = (queries.astype(np.float64) + 0.5) * (sx, sy) - 0.5
        tracks = (np.stack([bilinear_sample(tr[t], q) for t in range(len(tr))]) + 0.5) / (sx, sy) - 0.5
        visible = np.stack([bilinear_sample(vis[t][..., None], q)[:, 0] for t in range(len(vis))])
        return TrackResult(tracks.astype(np.float32), visible > self.vis_thresh)


class TAPNextPPWrapper:
    """TAPNext++ online tracker (``tapnet.tapnextpp.votsp2026.model.TAPNextPP``), frame by frame."""

    name = "tapnextpp"

    def __init__(self, checkpoint: str | None = None, device: str = "cuda", input_resolution: int = 256,
                 half: bool = False):
        _add_repo("TAPNET_REPO")
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP

        if checkpoint is None:
            from ..paths import resolve

            p = resolve("metrics", "tapnextpp")
            if p.is_dir():
                name = "tapnextpp_512.ckpt" if input_resolution == 512 else "tapnextpp_ckpt.pt"
                p = p / name
            checkpoint = str(p)
        self.model = TAPNextPP.from_checkpoint(checkpoint, device=device, half_precision=half,
                                               input_resolution=input_resolution)

    def track(self, frames: np.ndarray, queries: np.ndarray) -> TrackResult:
        tracks, visible, state = [], [], None
        for t, rgb in enumerate(frames):
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            if t == 0:
                pos, vis, state = self.model.track_frame(bgr, queries.astype(np.float32))
            else:
                pos, vis, state = self.model.track_frame(bgr, state=state)
            tracks.append(np.asarray(pos, dtype=np.float32).reshape(-1, 2))
            visible.append(np.asarray(vis).reshape(-1).astype(bool))
        return TrackResult(np.stack(tracks), np.stack(visible))


class ReplayTracker:
    """Test double: returns a precomputed track, ignoring the frames."""

    name = "replay"

    def __init__(self, tracks: np.ndarray, visible: np.ndarray | None = None):
        self.tracks = tracks
        self.visible = np.ones(tracks.shape[:2], bool) if visible is None else visible

    def track(self, frames: np.ndarray, queries: np.ndarray) -> TrackResult:
        return TrackResult(self.tracks, self.visible)


def make_tracker(name: str, **kw):
    if name == "cowtracker":
        return CoWTrackerWrapper(**kw)
    if name == "tapnextpp":
        return TAPNextPPWrapper(**kw)
    raise ValueError(f"unknown tracker {name!r}")
