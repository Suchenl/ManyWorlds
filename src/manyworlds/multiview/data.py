"""Synchronized multi-camera episodes with GT depth / intrinsics / world->camera poses.

Layout under ``outputs/multiview/data/<episode_id>/``:
  meta.json                    {episode_id, domain, task, instruction, views, fps, num_frames, width, height, ...}
  view_<name>.npz              rgb (T,H,W,3) u8, depth (T,H,W) f16 metres (0 = invalid),
                               dyn (T,H,W/8) packed bool (robot + moving objects), robot (T,H,W/8) packed,
                               K (T,3,3) f32, E (T,4,4) f32 world->camera (OpenCV: +x right, +y down, +z fwd)
  source_<name>.mp4            same rgb as H.264 (H3 input / montages)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
MV_OUT = REPO / "outputs" / "multiview"
DATA = MV_OUT / "data"
CLIP_FRAMES = 56          # 17 * 3 + 5, H3 frame grid


def clip_indices(n_total: int, n: int = CLIP_FRAMES) -> np.ndarray:
    return np.round(np.linspace(0, n_total - 1, n)).astype(int)


def save_episode(ep_dir: Path, meta: dict, views: dict[str, dict]) -> None:
    from manyworlds.bench.sources.common import write_video

    ep_dir.mkdir(parents=True, exist_ok=True)
    for name, v in views.items():
        np.savez_compressed(
            ep_dir / f"view_{name}.npz",
            rgb=v["rgb"].astype(np.uint8), depth=v["depth"].astype(np.float16),
            dyn=np.packbits(v["dyn"].astype(bool), axis=-1), robot=np.packbits(v["robot"].astype(bool), axis=-1),
            K=v["K"].astype(np.float32), E=v["E"].astype(np.float32),
        )
        try:
            write_video(v["rgb"], ep_dir / f"source_{name}.mp4", meta.get("fps", 24))
        except Exception as exc:   # envs without the imageio ffmpeg plugin; re-run conversion elsewhere
            print("mp4 skipped:", exc, flush=True)
    T, H, W = next(iter(views.values()))["rgb"].shape[:3]
    meta = dict(meta, views=list(views), num_frames=int(T), height=int(H), width=int(W))
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1))


def load_view(ep_dir: Path, name: str) -> dict:
    z = np.load(Path(ep_dir) / f"view_{name}.npz")
    W = z["rgb"].shape[2]
    return {
        "rgb": z["rgb"], "depth": z["depth"].astype(np.float32),
        "dyn": np.unpackbits(z["dyn"], axis=-1)[..., :W].astype(bool),
        "robot": np.unpackbits(z["robot"], axis=-1)[..., :W].astype(bool),
        "K": z["K"].astype(np.float64), "E": z["E"].astype(np.float64),
    }


def load_meta(ep_dir: Path) -> dict:
    return json.loads((Path(ep_dir) / "meta.json").read_text())


def list_episodes(root: Path = DATA) -> list[Path]:
    return sorted(p for p in Path(root).iterdir() if (p / "meta.json").exists())
