"""Multi-view consistency metrics with GT geometry, plus per-view edit strength / robot preservation.

Cross-view reprojection (static, co-visible surfaces only, both directions of every view pair):
  dE     CIELAB colour distance between view i and view j warped into i (both Gaussian-blurred, sigma 1.5 px)
  dino   1 - cosine of DINOv3 patch features of view i vs warped view j (patches >= 90 % valid)
Both are also computed on the unedited source clips; the method's excess over that floor is what the
edit added (``*_excess``). Per view:
  bg_dE      colour change vs source on static pixels (edit strength; ~0 means "did not edit")
  robot_ncc  normalized cross-correlation of Sobel gradient magnitude inside the dilated robot mask vs source
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from manyworlds.multiview import geometry as G

FRAME_STEP = 4


def lab(img: np.ndarray, blur: float = 1.5) -> np.ndarray:
    x = cv2.GaussianBlur(img, (0, 0), blur) if blur else img
    return cv2.cvtColor(x.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


class Dino:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16).to(device).eval()   # fp16 overflows
        self.device = device
        self.patch = 16
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, imgs: np.ndarray) -> np.ndarray:
        """(N,H,W,3) u8 -> (N, H/16, W/16, C) L2-normalized patch features."""
        t = self.torch
        with t.no_grad():
            x = t.as_tensor(imgs, device=self.device).permute(0, 3, 1, 2).float() / 255.0
            x = ((x - self.mean) / self.std).to(t.bfloat16)
            h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
            out = self.model(pixel_values=x).last_hidden_state[:, 1 + self.n_reg:]
            f = t.nn.functional.normalize(out.float(), dim=-1)
            return f.reshape(len(imgs), h, w, -1).cpu().numpy()


_CORR: dict = {}


def correspond(tgt: dict, src: dict, t: int):
    """Memoized G.correspond (geometry is shared by every run of an episode; keep view dicts alive)."""
    k = (id(tgt), id(src), t)
    if k not in _CORR:
        _CORR[k] = G.correspond(tgt, src, t)
    return _CORR[k]


def known_pixels(tgt: dict, anc: dict, T: int, thresh: float = 0.9) -> np.ndarray:
    """(T,H,W) pixels of ``tgt`` that fall in tokens the warp-inpaint methods copy from the anchor."""
    valid = np.stack([correspond(tgt, anc, t)[2] for t in range(T)])
    tok = G.token_mask(valid, G.latent_t(T), thresh=thresh)
    out = np.zeros_like(valid)
    for l, (a, b) in enumerate(G.latent_frame_ranges(T, tok.shape[0])):
        out[a:b] = np.kron(tok[l], np.ones((32, 32)))[None] > 0
    return out


def pair_stats(views: dict, clips: dict[str, np.ndarray], dino: Dino | None = None, step: int = FRAME_STEP,
               free: dict[str, np.ndarray] | None = None) -> dict:
    """Pooled reprojection errors over all ordered view pairs.

    ``free``: {view: (T,H,W) bool known-token pixels}; if given, only pairs whose target view is a key are
    scored and those pixels are excluded (consistency where nothing was copied from the anchor)."""
    names = list(clips)
    T = min(len(c) for c in clips.values())
    acc = {"dE_sum": 0.0, "px": 0, "dino_sum": 0.0, "patches": 0}
    per_pair = {}
    for i, j in itertools.permutations(names, 2):
        if free is not None and i not in free:
            continue
        s_de = s_px = s_d = s_p = 0.0
        for t in range(0, T, step):
            mx, my, ok = correspond(views[i], views[j], t)
            if free is not None:
                ok = ok & ~free[i][t]
            if ok.sum() < 64:
                continue
            a = clips[i][t]
            b = G.warp(clips[j][t], mx, my, ok, fill=128)
            de = np.linalg.norm(lab(a) - lab(b), axis=-1)
            s_de += float(de[ok].sum())
            s_px += int(ok.sum())
            if dino is not None:
                fa, fb = dino(np.stack([a, b]))
                H, W = ok.shape
                pv = ok.reshape(H // 16, 16, W // 16, 16).mean((1, 3)) >= 0.9
                if pv.any():
                    cos = (fa * fb).sum(-1)
                    s_d += float((1 - cos)[pv].sum())
                    s_p += int(pv.sum())
        per_pair[f"{i}<-{j}"] = {"dE": s_de / s_px if s_px else None, "px": s_px,
                                 "dino": s_d / s_p if s_p else None, "patches": s_p}
        acc["dE_sum"] += s_de
        acc["px"] += s_px
        acc["dino_sum"] += s_d
        acc["patches"] += s_p
    return {"dE": acc["dE_sum"] / acc["px"] if acc["px"] else None,
            "dino": acc["dino_sum"] / acc["patches"] if acc["patches"] else None,
            "px": acc["px"], "patches": acc["patches"], "pairs": per_pair}


def sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def per_view(view: dict, clip: np.ndarray, step: int = FRAME_STEP) -> dict:
    src = view["rgb"]
    T = min(len(src), len(clip))
    bg, ncc = [], []
    k = np.ones((15, 15), np.uint8)
    for t in range(0, T, step):
        static = ~view["dyn"][t]
        de = np.linalg.norm(lab(clip[t]) - lab(src[t]), axis=-1)
        if static.any():
            bg.append(float(de[static].mean()))
        rob = cv2.dilate(view["robot"][t].astype(np.uint8), k) > 0
        if rob.sum() > 200:
            ga = sobel_mag(cv2.cvtColor(clip[t], cv2.COLOR_RGB2GRAY).astype(np.float32))[rob]
            gb = sobel_mag(cv2.cvtColor(src[t], cv2.COLOR_RGB2GRAY).astype(np.float32))[rob]
            ga, gb = ga - ga.mean(), gb - gb.mean()
            ncc.append(float((ga * gb).sum() / (np.sqrt((ga * ga).sum() * (gb * gb).sum()) + 1e-6)))
    return {"bg_dE": float(np.mean(bg)) if bg else None, "robot_ncc": float(np.mean(ncc)) if ncc else None}
