"""RoboTransfer in its native multi-view mode on the multiview eval episodes (main-paper analysis, 09-30).

RoboTransfer (SVD) takes 3 views tiled horizontally (384x640 each, ALOHA order left-wrist | head | right-wrist),
per-view metric depth + surface normal, and one tiled reference image; no text. Its cross-view attention is what
makes it "natively" multi-view. Inputs here:
  * depth / normal: GT sim depth (normals from GT depth + K), clipped to 0.1-2.0 m as in the official loader;
  * reference: frame 0 of each view's H3 edit (``--ref``: runs_turbo/indep by default, or the geometry-consistent
    warp_fillindep_robotsrc run), tiled in the same slot order.
RoboCasa has 2 third-person views; the third slot repeats the left view and is discarded.

  PYTHONPATH=<RoboTransfer>:src ubench-robotransfer/bin/python experiments/multiview/run_robotransfer_mv.py \
      --episodes ... [--shard k/n]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from manyworlds.multiview.data import DATA, MV_OUT, list_episodes, load_meta, load_view  # noqa: E402

EDIT_KEYS = {"robocasa": ["scene", "wood", "lighting"], "robotwin": ["scene", "material", "lighting"]}
SLOTS = {"robotwin": ["left", "head", "right"], "robocasa": ["left", "right", "left"]}
VH, VW, CHUNK = 384, 640, 30


def normals_gl(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(H,W) metric z-depth -> (H,W,3) unit normals in OpenGL camera axes (x right, y up, z towards camera)."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    P = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    du = np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    flip = (n * P).sum(-1) > 0                      # face the camera
    n[flip] *= -1
    n[depth <= 0] = [0, 0, -1]
    return n * np.array([1.0, -1.0, -1.0])          # OpenCV -> OpenGL


def resize(a: np.ndarray, w: int, h: int, nearest: bool) -> np.ndarray:
    import cv2

    return cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def main() -> int:
    import torch
    from PIL import Image
    from robotransfer import RoboTransferPipeline

    from manyworlds.bench.models.media import read_frames, write_video
    from manyworlds.bench.paths import resolve

    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ref", default="indep", help="runs_turbo method whose frame 0 is the reference image")
    a = p.parse_args()
    method = "robotransfer_mv" if a.ref == "indep" else f"robotransfer_mv_ref_{a.ref}"
    k, n = (int(x) for x in a.shard.split("/"))
    pipe = RoboTransferPipeline.from_pretrained(str(resolve("generators", "robotransfer")), torch_dtype=torch.bfloat16,
                                                trust_remote_code=True).to("cuda")
    eps = [e for e in list_episodes(DATA) if (not a.episodes or e.name in a.episodes.split(","))
           and load_meta(e)["domain"] in SLOTS]
    cases = [(e, ed) for e in eps for ed in EDIT_KEYS[load_meta(e)["domain"]]][k::n]
    root = MV_OUT / "runs_turbo" / method
    for ep, edit in cases:
        od = root / f"{ep.name}__{edit}__seed{a.seed}"
        ref_dir = MV_OUT / "runs_turbo" / a.ref / od.name
        if (od / "done.json").exists() or not (ref_dir / "done.json").exists():
            continue
        od.mkdir(parents=True, exist_ok=True)
        try:                                            # one worker per case across GPUs
            os.close(os.open(od / "claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        meta = load_meta(ep)
        H, W, T = meta["height"], meta["width"], meta["num_frames"]
        slots = SLOTS[meta["domain"]]
        V = {v: load_view(ep, v) for v in dict.fromkeys(slots)}
        t0 = time.time()
        depth = np.concatenate([np.stack([resize(np.where(V[v]["depth"][t] > 0, V[v]["depth"][t], 2.0), VW, VH, True)
                                          for t in range(T)]) for v in slots], axis=2)
        normal = np.concatenate([np.stack([resize(normals_gl(V[v]["depth"][t], V[v]["K"][t]).astype(np.float32), VW, VH, True)
                                           for t in range(T)]) for v in slots], axis=2)
        ref = Image.new("RGB", (3 * VW, VH))
        for i, v in enumerate(slots):
            ref.paste(read_frames(ref_dir / f"{v}.mp4", indices=[0], size=(VW, VH))[0], (i * VW, 0))
        gen = torch.Generator(device="cuda").manual_seed(a.seed)
        frames = []
        for s in range(0, T, CHUNK):
            e = min(s + CHUNK, T)
            idx = list(range(s, e)) + [e - 1] * (CHUNK - (e - s))
            d_pt = torch.from_numpy(depth[idx]).unsqueeze(1).clip(min=0.1, max=2.0)
            n_pt = torch.from_numpy(normal[idx]).permute(0, 3, 1, 2)
            out = pipe(image=ref, depth_guider_images=d_pt, normal_guider_images=n_pt, min_guidance_scale=1.0,
                       max_guidance_scale=3.0, height=VH, width=3 * VW, num_frames=CHUNK,
                       num_inference_steps=a.steps, decode_chunk_size=1, generator=gen).frames[0]
            frames += out[: e - s]
        sec = time.time() - t0
        for i, v in enumerate(slots[:len(dict.fromkeys(slots))]):
            clip = [np.asarray(f.crop((i * VW, 0, (i + 1) * VW, VH)).resize((W, H), Image.Resampling.BICUBIC))
                    for f in frames]
            write_video(clip, od / f"{v}.mp4", meta.get("fps", 24))
        info = dict(episode=ep.name, edit=edit, seed=a.seed, method=method, slots=slots,
                    reference=f"frame0 of {ref_dir}", geometry="GT depth + normals from GT depth",
                    host=socket.gethostname(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    seconds={"all": round(sec, 1)}, gpu_seconds=round(sec, 1), wall_seconds=round(sec, 1))
        (od / "done.json").write_text(json.dumps(info, indent=1))
        print("DONE", method, od.name, round(sec, 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
