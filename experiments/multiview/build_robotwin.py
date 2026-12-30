#!/usr/bin/env python
"""Re-collect RoboTwin 2.0 aloha-agilex episodes with head + left/right wrist RGB, depth, actor segmentation.

Remote only (robotwin-collection env + GPU):
  tgpu -c gpu-cluster -node 3 bash -lc 'source outputs/bench/_run/rt_env.sh; CUDA_VISIBLE_DEVICES=2 \
      $PYRT experiments/multiview/build_robotwin.py --shard 0 --num-shards 2'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.sources import robotwin as rt  # noqa: E402
from manyworlds.multiview.data import DATA, MV_OUT, clip_indices, save_episode  # noqa: E402

RAW = MV_OUT / "_raw_robotwin"
CAMS = ["head", "left", "right"]
# (task, scene): 6 clean + 4 randomized (clutter + random table textures)
EPISODES = [
    ("place_empty_cup", "clean"), ("move_can_pot", "clean"), ("stack_blocks_two", "clean"),
    ("click_bell", "clean"), ("press_stapler", "clean"), ("beat_block_hammer", "clean"),
    ("place_object_scale", "randomized"), ("grab_roller", "randomized"),
    ("handover_block", "randomized"), ("open_laptop", "randomized"),
]


def convert(job: dict, raw_dir: Path) -> str | None:
    meta = json.loads((raw_dir / "w4_frames.json").read_text())
    if not meta.get("ok"):
        return None
    z = np.load(raw_dir / "w4_frames.npz")
    T = len(z["kp_world"])
    idx = clip_indices(T)
    ent = z["entity_pos"]                                   # (T, n_ent, 3)
    disp = np.nan_to_num(np.linalg.norm(ent - ent[:1], axis=-1), nan=0.0).max(0)
    moving_ids = [int(i) for i, d, n in zip(meta["entity_ids"], disp, meta["entity_names"])
                  if d > 5e-3 and not rt._is_scene(n)]
    views = {}
    for cam in CAMS:
        seg = z[f"{cam}_seg"][idx].astype(np.int32)
        robot = np.isin(seg, z["robot_ids"])
        dyn = robot | np.isin(seg, moving_ids)
        E = np.tile(np.eye(4), (len(idx), 1, 1))
        E[:, :3, :] = z[f"{cam}_E"][idx][:, :3, :4]
        depth = z[f"{cam}_depth"][idx].astype(np.float32)
        depth[~np.isfinite(depth) | (depth <= 0) | (depth > 20)] = 0
        views[cam] = {"rgb": z[f"{cam}_rgb"][idx], "depth": depth, "dyn": dyn, "robot": robot,
                      "K": z[f"{cam}_K"][idx], "E": E}
    eid = f"rt-{job['task']}-{job['scene']}"
    save_episode(DATA / eid, {
        "episode_id": eid, "domain": "robotwin", "task": job["task"], "scene": job["scene"],
        "instruction": meta.get("instruction") or job["task"].replace("_", " "),
        "embodiment": "aloha-agilex", "robot_description": rt.DESCRIPTIONS["aloha"],
        "fps": 24, "source_fps": rt.FPS, "source_frames": int(T), "clip_indices": idx.tolist(),
        "seed": meta.get("seed"), "published_episode": job.get("published_episode"),
        "moving_entities": [n for n, d in zip(meta["entity_names"], disp) if d > 5e-3 and not rt._is_scene(n)],
        "anchor_view": "head",
    }, views)
    return eid


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--convert-only", action="store_true", help="re-export collected raw episodes (any env with imageio-ffmpeg)")
    a = p.parse_args()
    if a.convert_only:
        for task, scene in EPISODES:
            job = rt._job("aloha", task, scene, "head", "calibration", rank=0, cameras=CAMS)
            job["job_id"] = f"mv-{task}-{scene}"
            raw = RAW / job["job_id"]
            if (raw / "w4_frames.json").exists():
                print("CONVERTED", convert(job, raw), flush=True)
        return 0
    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    for k, (task, scene) in enumerate(EPISODES):
        if k % a.num_shards != a.shard:
            continue
        job = rt._job("aloha", task, scene, "head", "calibration", rank=0, cameras=CAMS)
        job["job_id"] = f"mv-{task}-{scene}"
        try:
            res = rt.run_job(job, RAW)
            eid = convert(job, RAW / job["job_id"]) if res.get("ok", True) else None
            print("DONE", job["job_id"], eid, flush=True)
        except Exception:
            traceback.print_exc()
            print("FAIL", job["job_id"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
