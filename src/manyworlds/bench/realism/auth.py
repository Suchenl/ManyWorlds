"""p_auth v2: frozen-backbone features on forensic-canonical videos + a light trained head.

Input spec (preprocess.FORENSIC): native frame rate, first <=4 s, centre square crop, lanczos to 256 px,
libx264 CRF 18, identical for real and generated videos. Per video:
  clip  : CLIP ViT-L/14 CLS of layers CLIP_LAYERS on 8 uniform frames (centre crop 224)  -> (8, L, 1024)
  dino  : DINOv3 ViT-L/16 CLS of layers DINO_LAYERS on the same 8 frames (256 px)         -> (8, L, 1024)
  vjepa : V-JEPA 2.1 ViT-L on the first 16 consecutive frames (256 px), spatial mean per tubelet -> (8, 1024)
The head sees per-layer frame-mean and frame-std statistics (see video_stats) and is trained by
scripts/bench_realism_auth_train.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..paths import resolve
from .detectors import CLIP_L14, CLIP_MEAN, CLIP_STD, FrameDetector, _to_tensor
from .features import VJEPA21, _normalize
from .preprocess import decode, uniform_indices

N_FRAMES = 8
CLIP_LAYERS = (8, 12, 16, 20, 24)
DINO_LAYERS = (6, 12, 18, 24)
VJ_FRAMES = 16


def sample(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = v[uniform_indices(len(v), N_FRAMES)]
    clip = v[np.minimum(np.arange(VJ_FRAMES), len(v) - 1)]
    return frames, clip


class AuthBackbones:
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, which=("clip", "dino", "vjepa")):
        from transformers import AutoModel, CLIPVisionModel

        self.device, self.dtype, self.which = device, dtype, tuple(which)
        if "clip" in which:
            self.clip = CLIPVisionModel.from_pretrained(CLIP_L14, torch_dtype=dtype).to(device).eval()
        if "dino" in which:
            self.dino = AutoModel.from_pretrained(str(resolve("metrics", "dinov3_vitl16")), torch_dtype=dtype).to(device).eval()
        if "vjepa" in which:
            self.vj = VJEPA21(device=device, dtype=dtype)

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, clip16: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        if "clip" in self.which:
            x = _to_tensor(frames, CLIP_MEAN, CLIP_STD, 224, self.device, crop=True).to(self.dtype)
            hs = self.clip(pixel_values=x, output_hidden_states=True).hidden_states
            out["clip"] = torch.stack([hs[i][:, 0] for i in CLIP_LAYERS], 1).float().cpu().numpy()
        if "dino" in self.which:
            x = _normalize(frames, self.device).to(self.dtype)
            hs = self.dino(pixel_values=x, output_hidden_states=True).hidden_states
            out["dino"] = torch.stack([hs[i][:, 0] for i in DINO_LAYERS], 1).float().cpu().numpy()
        if "vjepa" in self.which:
            t = clip16.shape[0]
            x = _normalize(clip16, self.device).view(1, t, 3, *clip16.shape[1:3]).permute(0, 2, 1, 3, 4).contiguous()
            with torch.autocast("cuda", dtype=self.dtype):
                tok = self.vj.model(x)
            out["vjepa"] = tok.float().view(1, t // 2, -1, tok.shape[-1]).mean(2)[0].cpu().numpy()
        return out


def video_stats(feat: np.ndarray) -> np.ndarray:
    """(N, T, [L,] D) -> (N, F): per layer frame-mean and frame-std, concatenated."""
    f = feat.astype(np.float32)
    if f.ndim == 3:
        f = f[:, :, None]
    return np.concatenate([f.mean(1), f.std(1)], axis=-1).reshape(len(f), -1)


def design(feats: dict[str, np.ndarray], backbones: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([video_stats(feats[b]) for b in backbones], axis=1)


@dataclass
class AuthHead:
    backbones: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    temperature: float = 1.0

    def decision(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.coef + self.intercept

    def p_fake(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.decision(x) / self.temperature))

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).write_text(json.dumps({"backbones": list(self.backbones), "mean": self.mean.tolist(),
                                          "scale": self.scale.tolist(), "coef": self.coef.tolist(),
                                          "intercept": float(self.intercept), "temperature": self.temperature,
                                          "meta": meta or {}}))

    @classmethod
    def load(cls, path: str | Path) -> "AuthHead":
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["backbones"]), np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]),
                   d["intercept"], d.get("temperature", 1.0))


def fit_head(x: np.ndarray, y: np.ndarray, w: np.ndarray, C: float, backbones: tuple[str, ...]) -> AuthHead:
    from sklearn.linear_model import LogisticRegression

    mean, scale = x.mean(0), x.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=3000).fit((x - mean) / scale, y, sample_weight=w)
    return AuthHead(backbones, mean, scale, lr.coef_[0], float(lr.intercept_[0]))


class AuthDetector(FrameDetector):
    """Frozen p_auth v2 detector (head JSON + backbones); input must be a FORENSIC-canonical video."""

    name = "auth_v2"

    def __init__(self, head: str | Path, device: str = "cuda"):
        self.head = AuthHead.load(head)
        self.bb = AuthBackbones(device=device, which=self.head.backbones)

    def video(self, path: str | Path, k: int = N_FRAMES) -> dict:
        frames, clip16 = sample(decode(path, 0))
        f = self.bb(frames, clip16)
        x = design({b: f[b][None] for b in self.head.backbones}, self.head.backbones)
        p = float(self.head.p_fake(x)[0])
        return {"p_fake": p, "p_auth": 1.0 - p}
