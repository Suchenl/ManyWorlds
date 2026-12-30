"""Generated-video detectors for p_auth (= 1 - mean per-frame fake probability on the canonical video).

Candidates (all frame-level, none trained on robot data):
  effort  Effort (ICML 2025), CLIP ViT-L/14 + SVD-residual attention, checkpoint via paths 'effort_detector'
  univfd  UniversalFakeDetect (CVPR 2023), CLIP ViT-L/14 image embedding + linear head (fc_weights.pth in repo)
  npr     NPR (CVPR 2024), ResNet-50 on neighbouring-pixel residuals (NPR.pth in repo)
scripts/bench_realism_select_detector.py picks one by AUROC on held-out real robot videos vs out-of-comparison
generated robot videos; the choice is frozen in outputs/bench/realism_models/p_auth_detector.json.
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..paths import resolve
from .preprocess import decode, uniform_indices

TP = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark"))
CLIP_L14 = os.path.expandvars("${MANYWORLDS_MODELS}/openai/clip-vit-large-patch14")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
N_FRAMES = 16


def _to_tensor(frames: np.ndarray, mean, std, size: int | None, device: str, crop: bool = False) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255.0
    if crop and size is not None and x.shape[-1] > size:
        o = (x.shape[-1] - size) // 2
        x = x[..., o:o + size, o:o + size]
    elif size is not None and x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    return (x - m) / s


class FrameDetector:
    name = "base"
    decode_size = 224  # 0 = keep the stored resolution (forensic spec, 256 px)

    def fake_prob(self, frames: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def video(self, path: str | Path, k: int = N_FRAMES) -> dict:
        v = decode(path, self.decode_size)
        p = self.fake_prob(v[uniform_indices(len(v), k)])
        return {"p_fake_frames": p.tolist(), "p_fake": float(p.mean()), "p_auth": float(1.0 - p.mean())}


class _SVDResidualLinear(nn.Module):
    """Mirror of Effort's SVDResidualLinear, enough to load its checkpoint for inference."""

    def __init__(self, lin: nn.Linear, r: int):
        super().__init__()
        w = lin.weight.data
        U, S, Vh = torch.linalg.svd(w.float(), full_matrices=False)
        r = min(r, len(S))
        self.weight_main = nn.Parameter((U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]).to(w.dtype), requires_grad=False)
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        self.S_residual = nn.Parameter(S[r:].clone())
        self.U_residual = nn.Parameter(U[:, r:].clone())
        self.V_residual = nn.Parameter(Vh[r:].clone())
        self.S_r = nn.Parameter(S[:r].clone(), requires_grad=False)
        self.U_r = nn.Parameter(U[:, :r].clone(), requires_grad=False)
        self.V_r = nn.Parameter(Vh[:r].clone(), requires_grad=False)

    def forward(self, x):
        w = self.weight_main + self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
        return F.linear(x, w, self.bias)


def _apply_svd_residual(module: nn.Module, r: int) -> None:
    for name, child in module.named_children():
        if "self_attn" in name:
            for sub_name, sub in list(child.named_modules()):
                if isinstance(sub, nn.Linear):
                    parent = child
                    parts = sub_name.split(".")
                    for p in parts[:-1]:
                        parent = getattr(parent, p)
                    setattr(parent, parts[-1], _SVDResidualLinear(sub, r))
        else:
            _apply_svd_residual(child, r)


class Effort(FrameDetector):
    name = "effort"

    def __init__(self, ckpt: str | Path | None = None, device: str = "cuda"):
        from transformers import CLIPModel

        ckpt = Path(ckpt) if ckpt else resolve("metrics", "effort_detector")
        if ckpt.is_dir():
            cands = sorted(ckpt.glob("**/*.pth")) + sorted(ckpt.glob("**/*.pt"))
            if not cands:
                raise FileNotFoundError(f"no .pth under {ckpt}")
            ckpt = cands[0]
        vm = CLIPModel.from_pretrained(CLIP_L14).vision_model
        _apply_svd_residual(vm, r=1024 - 1)
        self.backbone, self.head = vm, nn.Linear(1024, 2)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd.get("model", sd))
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        hd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
        missing, unexpected = self.backbone.load_state_dict(bb, strict=False)
        # S_r/U_r/V_r only feed Effort's training-time orthogonality loss and are not in released checkpoints.
        missing = [m for m in missing if not m.endswith((".S_r", ".U_r", ".V_r"))]
        if len(hd) != 2 or missing or unexpected:
            raise RuntimeError(f"Effort checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]} head={list(hd)}")
        self.head.load_state_dict(hd)
        self.device = device
        self.backbone.to(device).eval()
        self.head.to(device).eval()
        self.ckpt = str(ckpt)

    @torch.no_grad()
    def fake_prob(self, frames):
        x = _to_tensor(frames, CLIP_MEAN, CLIP_STD, 224, self.device)
        feat = self.backbone(pixel_values=x).pooler_output
        return torch.softmax(self.head(feat), dim=1)[:, 1].float().cpu().numpy()


class UnivFD(FrameDetector):
    name = "univfd"

    def __init__(self, device: str = "cuda"):
        from transformers import CLIPModel

        self.model = CLIPModel.from_pretrained(CLIP_L14).to(device).eval()
        self.fc = nn.Linear(768, 1)
        self.fc.load_state_dict(torch.load(str(TP / "UniversalFakeDetect/pretrained_weights/fc_weights.pth"), map_location="cpu"))
        self.fc.to(device).eval()
        self.device = device

    @torch.no_grad()
    def fake_prob(self, frames):
        x = _to_tensor(frames, CLIP_MEAN, CLIP_STD, 224, self.device, crop=True)  # official UnivFD: CenterCrop(224)
        return torch.sigmoid(self.fc(self.model.get_image_features(pixel_values=x))).squeeze(1).float().cpu().numpy()


class NPR(FrameDetector):
    name = "npr"

    def __init__(self, device: str = "cuda", weights: str = "NPR.pth"):
        repo = TP / "NPR-DeepfakeDetection"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from networks.resnet import resnet50

        self.model = resnet50(num_classes=1)
        sd = torch.load(str(repo / weights), map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        self.model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def fake_prob(self, frames):
        x = _to_tensor(frames, IMNET_MEAN, IMNET_STD, None, self.device)
        return torch.sigmoid(self.model(x)).squeeze(1).float().cpu().numpy()


DETECTORS = {"effort": Effort, "univfd": UnivFD, "npr": NPR}


def build(name: str, device: str = "cuda", **kw) -> FrameDetector:
    return DETECTORS[name](device=device, **kw)
