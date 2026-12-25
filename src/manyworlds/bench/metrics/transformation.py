"""Transformation (edit) metrics: Q_fid from VLM yes-probabilities, Q_str as region-restricted DreamSim.

Region R_f per edit family (evaluation_protocol.md section 3):
  lighting                  -> whole frame
  scene / material / clutter -> outside the dilated robot + object masks
  robot_appearance          -> inside the robot mask
  object                    -> inside the dilated union of the source and generated object masks
Pixels outside R_f are set to mid-gray in both videos before the perceptual distance, so copying the
source gives exactly 0.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import Q_FID, Q_STR
from .preservation import diagonal, dilate

MID_GRAY = 128
REGION_DILATE_FRAC = 0.02


def region_mask(family: str, robot_mask: np.ndarray, object_mask: np.ndarray | None,
                dilate_frac: float = REGION_DILATE_FRAC, gen_object_mask: np.ndarray | None = None) -> np.ndarray:
    """(T, H, W) bool region where the edit is expected to change pixels.

    object: union of the source and generated object masks (``gen_object_mask``), dilated.
    compositional ("scene+lighting"): union of the parts' regions."""
    if "+" in family:
        out = np.zeros(robot_mask.shape, bool)
        for f in family.split("+"):
            out |= region_mask(f, robot_mask, object_mask, dilate_frac, gen_object_mask)
        return out
    robot_mask = robot_mask.astype(bool)
    if family == "lighting":
        return np.ones_like(robot_mask)
    if family == "robot_appearance":
        return robot_mask
    if family in ("scene", "material", "clutter"):
        fg = robot_mask | (object_mask.astype(bool) if object_mask is not None else False)
        t, h, w = robot_mask.shape
        return ~dilate(fg, int(round(dilate_frac * diagonal(h, w))))
    if family == "object":
        obj = np.zeros_like(robot_mask)
        for m in (object_mask, gen_object_mask):
            if m is not None:
                obj = obj | m.astype(bool)[: len(obj)]
        t, h, w = robot_mask.shape
        return dilate(obj, int(round(dilate_frac * diagonal(h, w)))) if obj.any() else obj
    raise ValueError(f"unknown edit family {family!r}")


def apply_region(frames: np.ndarray, region: np.ndarray, fill: int = MID_GRAY) -> np.ndarray:
    """frames (T, H, W, 3) uint8; pixels outside region become ``fill``."""
    out = frames.copy()
    out[~region.astype(bool)] = fill
    return out


def sample_indices(num_frames: int, n: int) -> np.ndarray:
    """``n`` evenly spaced frame indices (segment centers), all frames if the video is shorter."""
    if num_frames <= n:
        return np.arange(num_frames)
    return np.floor((np.arange(n) + 0.5) * num_frames / n).astype(int)


def q_str(gen_frames: np.ndarray, src_frames: np.ndarray, region: np.ndarray,
          distance_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], max_frames: int | None = None,
          batch: int = 16) -> dict[str, float | None]:
    """Mean per-frame perceptual distance inside R_f. ``distance_fn`` maps two (B, H, W, 3) uint8 batches
    to (B,) distances (DreamSim in production, any callable in tests)."""
    t = min(len(gen_frames), len(src_frames), len(region))
    if t == 0 or not region[:t].any():
        return {Q_STR: None}
    idx = np.arange(t) if max_frames is None else sample_indices(t, max_frames)
    g = apply_region(gen_frames[idx], region[idx])
    s = apply_region(src_frames[idx], region[idx])
    ds = [np.asarray(distance_fn(g[i:i + batch], s[i:i + batch]), dtype=np.float64).reshape(-1)
          for i in range(0, len(idx), batch)]
    return {Q_STR: float(np.concatenate(ds).mean())}


def p_yes_from_top_logprobs(top_logprobs: dict[str, float]) -> float | None:
    """P(yes) renormalized over yes/no answer tokens of the first generated position."""
    yes = no = 0.0
    for tok, lp in top_logprobs.items():
        w = tok.strip().lower().strip(".,!")
        if w == "yes":
            yes += math.exp(lp)
        elif w == "no":
            no += math.exp(lp)
    if yes + no == 0:
        return None
    return yes / (yes + no)


def q_fid(p_yes_gen: float | None, p_yes_src: float | None) -> dict[str, float | None]:
    if p_yes_gen is None or p_yes_src is None:
        return {Q_FID: None}
    return {Q_FID: float(p_yes_gen - p_yes_src)}


class DreamSimDistance:
    """Callable (B, H, W, 3) uint8 x2 -> (B,) DreamSim distances. Needs ``pip install dreamsim`` and the
    extracted checkpoint directory (``metrics.dreamsim`` in configs/model_paths.yaml) as ``cache_dir``.

    ``cache_dir`` doubles as the torch.hub dir: offline nodes also need ``facebookresearch_dino_main/`` and
    ``checkpoints/dino_vitbase16_pretrain.pth`` there, so ``$UBENCH_DREAMSIM_CACHE`` can point to such a copy."""

    def __init__(self, cache_dir: str | None = None, device: str = "cuda"):
        import os

        import torch
        from dreamsim import dreamsim

        cache_dir = cache_dir or os.environ.get("UBENCH_DREAMSIM_CACHE")
        if cache_dir is None:
            from ..paths import resolve

            cache_dir = str(resolve("metrics", "dreamsim"))
        self.torch = torch
        self.device = device
        self.model, self.preprocess = dreamsim(pretrained=True, cache_dir=cache_dir, device=device)
        self.model.eval()

    def _prep(self, frames: np.ndarray):
        from PIL import Image

        return self.torch.cat([self.preprocess(Image.fromarray(f)) for f in frames]).to(self.device)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            d = self.model(self._prep(a), self._prep(b))
        return d.float().cpu().numpy().reshape(-1)
