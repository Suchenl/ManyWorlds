"""Replace GT depth / intrinsics / poses of multi-view episodes with MapAnything estimates (image-only input).

Each frame t is reconstructed jointly from its V synchronized views, so depth, K and world->camera E are
mutually consistent within a frame (which is all `geometry.correspond` needs). dyn / robot masks are copied
from the source episode when present (sim), otherwise left empty.

  python experiments/multiview/estimate_geometry.py --src outputs/multiview/data --dst outputs/multiview/data_ma \
      --episodes rc-OpenDrawer-ep000034,...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
# The mapanything env's torch (2.5 cu124) has no sm_120 kernels: run under another env's torch and append the
# mapanything env's pure-python deps (hydra, uniception, ...) *after* its site-packages.
sys.path += [p for p in os.environ.get("EXTRA_SITE", "").split(":") if p]
from manyworlds.multiview.data import list_episodes, load_meta, load_view  # noqa: E402

MA_WEIGHTS = os.path.expandvars("${MANYWORLDS_MODELS}/facebook/map-anything")
DINO_MEAN, DINO_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def net_size(H: int, W: int, long_side: int = 518, patch: int = 14) -> tuple[int, int]:
    s = long_side / max(H, W)
    return max(patch, round(H * s / patch) * patch), max(patch, round(W * s / patch) * patch)


def to_view(img: np.ndarray, h: int, w: int, i: int) -> dict:
    import cv2

    x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - DINO_MEAN) / DINO_STD
    return dict(img=torch.from_numpy(x.transpose(2, 0, 1)).float()[None], true_shape=np.int32([[h, w]]),
                idx=i, instance=str(i), data_norm_type=["dinov2"])


@torch.no_grad()
def estimate(model, rgbs: dict[str, np.ndarray]) -> dict[str, dict]:
    """rgbs: view -> (T,H,W,3) u8. Returns view -> {depth (T,H,W), K (T,3,3), E (T,4,4)} at input resolution."""
    import cv2

    names = list(rgbs)
    T, H, W = rgbs[names[0]].shape[:3]
    h, w = net_size(H, W)
    out = {v: dict(depth=np.zeros((T, H, W), np.float32), K=np.zeros((T, 3, 3)), E=np.zeros((T, 4, 4)))
           for v in names}
    for t in range(T):
        views = [to_view(rgbs[v][t], h, w, i) for i, v in enumerate(names)]
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                            apply_mask=True, mask_edges=True)
        for v, p in zip(names, preds):
            d = p["depth_z"][0, ..., 0].float().cpu().numpy()
            m = p["mask"][0, ..., 0].cpu().numpy().astype(bool)
            d = np.where(m, d, 0.0)
            out[v]["depth"][t] = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            K = p["intrinsics"][0].float().cpu().numpy().astype(np.float64)
            K[0] *= W / w
            K[1] *= H / h
            out[v]["K"][t] = K
            out[v]["E"][t] = np.linalg.inv(p["camera_poses"][0].float().cpu().numpy().astype(np.float64))
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True, help="may equal --src (overwrites geometry in place)")
    p.add_argument("--episodes", default="")
    a = p.parse_args()
    from mapanything.models import MapAnything

    model = MapAnything.from_pretrained(MA_WEIGHTS).to("cuda").eval()
    eps = [e for e in list_episodes(Path(a.src)) if not a.episodes or e.name in a.episodes.split(",")]
    for ep in eps:
        dst = Path(a.dst) / ep.name
        if (dst / "geometry.json").exists():
            continue
        meta = load_meta(ep)
        V = {v: load_view(ep, v) for v in meta["views"]}
        t0 = time.time()
        est = estimate(model, {v: V[v]["rgb"] for v in V})
        dst.mkdir(parents=True, exist_ok=True)
        for v, g in est.items():
            np.savez_compressed(
                dst / f"view_{v}.npz", rgb=V[v]["rgb"], depth=g["depth"].astype(np.float16),
                dyn=np.packbits(V[v]["dyn"], axis=-1), robot=np.packbits(V[v]["robot"], axis=-1),
                K=g["K"].astype(np.float32), E=g["E"].astype(np.float32))
        if dst.resolve() != ep.resolve():
            (dst / "meta.json").write_text(json.dumps(dict(meta, geometry="mapanything"), indent=1))
        (dst / "geometry.json").write_text(json.dumps({"source": "mapanything", "weights": MA_WEIGHTS,
                                                       "seconds": time.time() - t0}))
        print("EST", ep.name, round(time.time() - t0, 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
