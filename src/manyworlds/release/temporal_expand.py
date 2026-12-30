"""Expand a subsampled generated video back to the source frame count.

H3 keeps at most 243 source frames (``frame_indices``). A release that pairs every source frame with
its recorded action needs one video frame per source frame. Keyframes are copied unchanged; frames
between two keyframes are synthesized:

* ``rife``  (default): Practical-RIFE 4.26 flow interpolation at the exact source-time fraction.
* ``nn``    : nearest keyframe (repeats frames; the v1 real-robot behavior).
* ``none``  : do not expand; the release keeps the generator clip and maps actions by ``frame_indices``
  (the v1 81K release).

Verification must run on the generator's own frames. Expand only after the gate.
On the real-robot oracle (source subsampled to 243, then expanded) RIFE beat ``nn`` by ~8 dB PSNR on
moving, non-key frames; linear blending ghosts on fast motion and is not offered.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np

METHODS = ("rife", "nn", "none")
DEFAULT_METHOD = "rife"
RIFE_VERSION = "rife4.26"
RIFE_FALLBACK_DIR = Path(os.path.expandvars("${MANYWORLDS_MODELS}/Practical-RIFE/rife426/RIFEv4.26_0921"))

_NET = {}


def needs_expand(rule: str, n_gen: int, n_src: int, method: str) -> bool:
    return method != "none" and rule == "generator_frame_indices" and n_gen < n_src


def brackets(frame_indices, n_src: int):
    """For each source frame t: left/right keyframe positions and the time fraction between them."""
    fi = np.asarray(frame_indices, np.int64)
    if len(fi) == 0 or np.any(np.diff(fi) <= 0) or fi[0] < 0 or fi[-1] >= n_src:
        raise ValueError("frame_indices must be strictly increasing and inside the source")
    t = np.arange(n_src)
    right = np.clip(np.searchsorted(fi, t, side="left"), 0, len(fi) - 1)
    left = np.maximum(right - 1, 0)
    exact = fi[right] == t
    # before the first or after the last keyframe: hold the end keyframe
    hold = ~exact & ((t < fi[0]) | (t > fi[-1]))
    right = np.where(t > fi[-1], len(fi) - 1, right)
    left = np.where(t < fi[0], 0, left)
    span = np.maximum(fi[right] - fi[left], 1)
    alpha = np.clip((t - fi[left]) / span, 0.0, 1.0).astype(np.float32)
    return left, right, alpha, exact | hold


def _rife_dir() -> Path:
    try:
        from manyworlds.bench.paths import resolve
        return resolve("postprocess", "rife426")
    except (KeyError, FileNotFoundError):
        return RIFE_FALLBACK_DIR


def _warp(inp, flow):
    import torch
    import torch.nn.functional as F

    h, w = flow.shape[2:]
    gx = torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=flow.dtype).view(1, 1, 1, w).expand(flow.shape[0], -1, h, -1)
    gy = torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=flow.dtype).view(1, 1, h, 1).expand(flow.shape[0], -1, -1, w)
    flow = torch.cat([flow[:, 0:1] / ((inp.shape[3] - 1.0) / 2.0), flow[:, 1:2] / ((inp.shape[2] - 1.0) / 2.0)], 1)
    g = (torch.cat([gx, gy], 1) + flow).permute(0, 2, 3, 1)
    return F.grid_sample(inp, g, mode="bilinear", padding_mode="border", align_corners=True)


def load_rife(device):
    import torch

    key = str(device)
    if key in _NET:
        return _NET[key]
    d = _rife_dir()
    # IFNet_HDv3.py imports `model.warplayer`; provide it without installing the RIFE repo.
    pkg = types.ModuleType("model")
    pkg.__path__ = []
    warp_mod = types.ModuleType("model.warplayer")
    warp_mod.warp = _warp
    sys.modules.setdefault("model", pkg)
    sys.modules["model.warplayer"] = warp_mod
    spec = importlib.util.spec_from_file_location("rife_ifnet_426", d / "IFNet_HDv3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.IFNet()
    sd = torch.load(d / "flownet.pkl", map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    own = set(net.state_dict())
    missing, _ = net.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)
    if missing:
        raise RuntimeError(f"RIFE checkpoint missing {missing[:8]}")
    _NET[key] = net.to(device).eval()
    return _NET[key]


def _rife_pairs(net, a_u8: np.ndarray, b_u8: np.ndarray, alpha: np.ndarray, device, fp16: bool) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    def to_t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255.0)

    img0, img1 = to_t(a_u8), to_t(b_u8)
    h, w = img0.shape[-2:]
    ph, pw = (64 - h % 64) % 64, (64 - w % 64) % 64
    img0, img1 = F.pad(img0, (0, pw, 0, ph)), F.pad(img1, (0, pw, 0, ph))
    av = torch.from_numpy(alpha).to(device, torch.float32).view(-1, 1, 1, 1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        merged = net(torch.cat((img0, img1), 1), av, [16, 8, 4, 2, 1])[2][-1]
    out = (merged.float().clamp(0, 1)[..., :h, :w] * 255.0).round().to(torch.uint8)
    return out.permute(0, 2, 3, 1).cpu().numpy()


def expand_frames(keys: np.ndarray, frame_indices, n_src: int, method: str = DEFAULT_METHOD,
                  device=None, batch: int = 8, fp16: bool = True) -> np.ndarray:
    """keys: (n_gen, H, W, 3) uint8 RGB, one per ``frame_indices`` entry. Returns (n_src, H, W, 3)."""
    if method not in ("rife", "nn"):
        raise ValueError(f"expand method {method!r}")
    if len(keys) != len(frame_indices):
        raise ValueError(f"{len(keys)} keyframes for {len(frame_indices)} indices")
    left, right, alpha, fixed = brackets(frame_indices, n_src)
    fi = np.asarray(frame_indices)
    t = np.arange(n_src)
    out = np.empty((n_src, *keys.shape[1:]), np.uint8)
    near = np.where(np.abs(fi[left] - t) <= np.abs(fi[right] - t), left, right)
    if method == "nn":
        out[:] = keys[near]
        return out
    out[fixed] = keys[right[fixed]]
    gap = np.flatnonzero(~fixed)
    if len(gap):
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = load_rife(device)
        fp16 = fp16 and str(device).startswith("cuda")
        a = np.clip(alpha, 1e-3, 1 - 1e-3)
        for s in range(0, len(gap), batch):
            g = gap[s:s + batch]
            out[g] = _rife_pairs(net, keys[left[g]], keys[right[g]], a[g], device, fp16)
    return out


def read_rgb(path: str | Path) -> tuple[np.ndarray, float]:
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 0.0
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return frames, fps


def write_rgb(frames: np.ndarray, path: str | Path, fps: float, crf: int = 18) -> None:
    import av
    from fractions import Fraction

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.partial{path.suffix}")
    with av.open(str(tmp), "w") as c:
        s = c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        s.options = {"crf": str(crf), "preset": "medium"}
        for fr in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    tmp.replace(path)


def expand_video(in_mp4: str | Path, frame_indices, n_src: int, out_mp4: str | Path, fps: float,
                 method: str = DEFAULT_METHOD, device=None) -> dict:
    """Write ``out_mp4`` with exactly ``n_src`` frames at the source ``fps``. Reuses a complete output."""
    out_mp4 = Path(out_mp4)
    if out_mp4.exists():
        from manyworlds.release.lerobot_v21 import probe_video
        if probe_video(out_mp4)["frames"] == n_src:
            return {"method": method, "n_out": n_src, "reused": True}
    keys, _ = read_rgb(in_mp4)
    full = expand_frames(keys, frame_indices, n_src, method, device=device)
    write_rgb(full, out_mp4, fps)
    fixed = brackets(frame_indices, n_src)[3]
    fi = np.asarray(frame_indices)
    return {"method": RIFE_VERSION if method == "rife" else method, "n_gen": len(keys), "n_out": n_src,
            "n_synthesized": int((~fixed).sum()), "max_gap": int(np.max(np.diff(fi))) if len(fi) > 1 else 0,
            "fps": fps, "reused": False}


def self_check() -> None:
    fi = [0, 3, 7, 9]
    left, right, alpha, fixed = brackets(fi, 12)
    assert fixed.tolist() == [True, False, False, True, False, False, False, True, False, True, True, True]
    assert abs(alpha[1] - 1 / 3) < 1e-6 and abs(alpha[5] - 0.5) < 1e-6
    keys = np.arange(4, dtype=np.uint8)[:, None, None, None].repeat(2, 1).repeat(2, 2).repeat(3, 3) * 50
    nn = expand_frames(keys, fi, 12, "nn")
    assert nn.shape == (12, 2, 2, 3) and nn[1, 0, 0, 0] == 0 and nn[2, 0, 0, 0] == 50 and nn[11, 0, 0, 0] == 150


if __name__ == "__main__":
    self_check()
    print("temporal_expand self_check ok")
