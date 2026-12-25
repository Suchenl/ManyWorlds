"""Appearance-invariant task-geometry preservation score.

Relative monocular depth (Depth-Anything-V2) is predicted for source and
generated frames and compared in a ring around the robot (the ground-truth
robot mask dilated, minus the robot itself), where the fixtures and objects the
robot interacts with are. Pearson correlation is invariant to the affine
ambiguity of relative depth, so lighting/material/robot-paint edits keep it
high while replacing the surrounding scene lowers it. The same score is applied
to every route and backbone.
"""
from __future__ import annotations
import os

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

DEPTH_DEFAULT = os.path.expandvars("${MANYWORLDS_MODELS}/Depth-Anything-V2-Base-hf")


@dataclass
class GeometryConfig:
    num_frames: int = 8
    ring_fraction: float = 0.15
    min_ring_pixels: int = 500


def workspace_ring(robot_mask: np.ndarray, fraction: float) -> np.ndarray:
    radius = max(1.0, fraction * max(robot_mask.shape))
    if not robot_mask.any():
        return np.zeros_like(robot_mask, dtype=bool)
    return (distance_transform_edt(~robot_mask) <= radius) & ~robot_mask


class DepthGeometryScorer:
    def __init__(self, cfg: GeometryConfig | None = None, *, model: str = DEPTH_DEFAULT, device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.cfg = cfg or GeometryConfig()
        self.device = device
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForDepthEstimation.from_pretrained(model).to(device).eval()

    @torch.inference_mode()
    def depth(self, frames: list[np.ndarray]) -> np.ndarray:
        ims = [Image.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB") for f in frames]
        inputs = self.proc(images=ims, return_tensors="pt").to(self.device)
        pred = self.model(**inputs).predicted_depth
        h, w = frames[0].shape[:2]
        pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bilinear", align_corners=False)
        return pred[:, 0].float().cpu().numpy()

    def score(self, source: list[np.ndarray], generated: list[np.ndarray], robot_masks: np.ndarray) -> dict:
        n = len(source)
        idx = np.linspace(0, n - 1, self.cfg.num_frames).round().astype(int)
        d_src = self.depth([source[i] for i in idx])
        d_gen = self.depth([generated[i] for i in idx])
        corrs = []
        for k, i in enumerate(idx):
            ring = workspace_ring(robot_masks[i], self.cfg.ring_fraction)
            if ring.sum() < self.cfg.min_ring_pixels:
                continue
            a, b = d_src[k][ring], d_gen[k][ring]
            if a.std() < 1e-6 or b.std() < 1e-6:
                corrs.append(0.0)
                continue
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
        return {
            "depth_ring_corr_per_frame": [round(c, 4) for c in corrs],
            "depth_ring_corr": float(np.mean(corrs)) if corrs else None,
            "frames_used": len(corrs),
        }
