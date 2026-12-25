"""Frozen feature extractors on canonical videos (GPU, remote only).

DINOv3 ViT-L/16: CLS (pooler_output) of 16 uniformly sampled frames -> (16, 1024) per video.
V-JEPA 2.1 ViT-L (distilled from ViT-G, 384 ckpt; RoPE so 224 input is fine): the central 16-frame
window at CANON.fps, mean over output tokens -> (1024,) per video. JEDi's official code uses the
same mean-pool path when no SSv2 probe is attached (``finetuned=False``).
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import torch

from ..paths import resolve
from .preprocess import central_window, decode, uniform_indices

VJEPA_REPO = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/vjepa2"))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_FRAMES = 16


def _normalize(frames: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class DinoV3CLS:
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoModel

        self.device, self.dtype = device, dtype
        self.model = AutoModel.from_pretrained(str(resolve("metrics", "dinov3_vitl16")), torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """frames: (k, 224, 224, 3) uint8 -> (k, 1024) float32 CLS."""
        x = _normalize(frames, self.device).to(self.dtype)
        out = self.model(pixel_values=x)
        return out.pooler_output.float().cpu().numpy()

    def video(self, path: str | Path, k: int = N_FRAMES) -> np.ndarray:
        v = decode(path)
        return self(v[uniform_indices(len(v), k)])


class VJEPA21:
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        if str(VJEPA_REPO) not in sys.path:
            sys.path.insert(0, str(VJEPA_REPO))
        from app.vjepa_2_1.models import vision_transformer as vit

        enc = vit.vit_large(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True,
                            use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
                            img_temporal_dim_size=1, interpolate_rope=True)
        ckpt = torch.load(str(resolve("metrics", "vjepa2_1_vitl")), map_location="cpu", weights_only=False)
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ckpt["ema_encoder"].items()}
        enc.load_state_dict(sd, strict=True)
        self.device, self.dtype = device, dtype
        self.model = enc.to(device).eval()

    @torch.no_grad()
    def __call__(self, clips: np.ndarray) -> np.ndarray:
        """clips: (B, 16, 224, 224, 3) uint8 -> (B, 1024)."""
        b, t = clips.shape[:2]
        x = _normalize(clips.reshape(b * t, *clips.shape[2:]), self.device)
        x = x.view(b, t, 3, x.shape[-2], x.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
        with torch.autocast("cuda", dtype=self.dtype):
            tok = self.model(x)
        return tok.float().mean(dim=1).cpu().numpy()

    def video(self, path: str | Path, k: int = N_FRAMES) -> np.ndarray:
        v = decode(path)
        return self(v[central_window(len(v), k)][None])[0]
