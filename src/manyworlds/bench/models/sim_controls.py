"""Sim-GT control videos and robot-only renders for W4 RoboCasa sources (run remotely, EGL/osmesa).

Re-replays the recorded simulator states of ``outputs/bench/sources/<id>`` and writes, full length,
into ``generations/_shared/sim_controls/<id>/``:
  robot_only.mp4 (robot geoms only, black background),
  controls/depth.mp4 (inverse depth, near = bright), controls/depth_m.npz (metres),
  controls/normal.mp4 (OpenGL camera-frame normals, (n+1)/2), controls/seg.mp4 (colour per body root),
  meta.json (written last; its presence marks the source as done).
``find_control`` / ``find_robot_only`` fall back to this directory when the W4 source has no controls.

    python -m manyworlds.bench.models.sim_controls --tier dense --shard 0/16
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from manyworlds.bench.paths import BENCH_OUT
from manyworlds.bench.schema import SourceRecord

from .base import SIM_CONTROLS
from .media import write_video

DEPTH_VIS = "inverse depth, 1-99 percentile per video, near=bright"
NORMAL_FRAME = "OpenGL camera frame (x right, y up, z to camera), rgb=(n+1)/2"


def normals_from_depth(depth: np.ndarray, fy: float) -> np.ndarray:
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    pts = np.stack([u * depth / fy, v * depth / fy, depth], -1)
    dx = np.gradient(pts, axis=1)
    dy = np.gradient(pts, axis=0)
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    n[n[..., 2] > 0] *= -1                                  # face the camera (-z in OpenCV frame)
    return n * np.array([1.0, -1.0, -1.0])                 # OpenGL camera frame (y up, z to camera), as RoboTransfer


def render_episode(src: SourceRecord, max_frames: int | None = None) -> dict[str, Any]:
    """Replay ``src`` and return rgb/robot/depth_m/seg/normal frame lists (T frames)."""
    import mujoco
    import robocasa  # noqa: F401
    import robosuite
    from robosuite.utils.camera_utils import get_real_depth_map

    from manyworlds.bench.sources.robocasa import ROBOT_PREFIXES, _apply_cam_configs, _body_roots, _reset_to

    ep_dir = Path(src.extra["states_file"]).parent
    states = np.load(ep_dir / "states.npz")["states"]
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    T = min(len(states), src.num_frames, max_frames or src.num_frames)
    size = src.width
    cam = "robot0_" + src.camera

    env = robosuite.make(**dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False,
                                renderer="mjviewer", has_offscreen_renderer=True, use_camera_obs=False))
    _reset_to(env, model_xml, ep_meta, states[0])
    _apply_cam_configs(env.sim, ep_meta.get("cam_configs", {}))
    sim = env.sim
    m = sim.model._model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, size)
    m.vis.global_.offheight = max(m.vis.global_.offheight, size)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    fy = 0.5 * size / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    names = _body_roots(m)
    geom_is_robot = np.array([n.startswith(ROBOT_PREFIXES) for n in names])[m.geom_bodyid]
    root = np.zeros(m.nbody, int)
    for b in range(m.nbody):
        a = b
        while a > 0 and m.body_parentid[a] != 0:
            a = m.body_parentid[a]
        root[b] = a
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 255, size=(m.nbody, 3), dtype=np.uint8)
    palette[0] = 0
    GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
    saved_rgba = m.geom_rgba.copy()

    out: dict[str, list] = {"rgb": [], "robot": [], "depth_m": [], "seg": [], "normal": []}
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        rgb, depth = sim.render(width=size, height=size, camera_name=cam, depth=True)
        seg = sim.render(width=size, height=size, camera_name=cam, segmentation=True)[::-1]
        rgb, depth = rgb[::-1], get_real_depth_map(sim, depth[::-1]).squeeze().astype(np.float32)
        gid = np.where(seg[..., 0] == GEOM, seg[..., 1], -1)
        body = np.where(gid >= 0, m.geom_bodyid[np.clip(gid, 0, None)], 0)
        out["seg"].append(palette[root[body]])
        m.geom_rgba[~geom_is_robot, 3] = 0.0
        r_rgb = sim.render(width=size, height=size, camera_name=cam)[::-1]
        r_seg = sim.render(width=size, height=size, camera_name=cam, segmentation=True)[::-1]
        m.geom_rgba[:] = saved_rgba
        r_gid = np.where(r_seg[..., 0] == GEOM, r_seg[..., 1], -1)
        r_mask = (r_gid >= 0) & geom_is_robot[np.clip(r_gid, 0, None)]
        out["robot"].append(np.where(r_mask[..., None], r_rgb, 0).astype(np.uint8))
        out["rgb"].append(rgb)
        out["depth_m"].append(depth)
        out["normal"].append(((normals_from_depth(depth, fy) + 1) * 127.5).clip(0, 255).astype(np.uint8))
    env.close()
    return out


def write_controls(frames: dict[str, Any], sd: Path, fps: float) -> dict[str, str]:
    """Write robot_only.mp4 + controls/*; returns the controls dict for SourceRecord.extra."""
    depth_m = np.stack(frames["depth_m"])
    inv = 1.0 / np.clip(depth_m, 0.05, None)
    lo, hi = np.percentile(inv, 1), np.percentile(inv, 99)
    depth_vis = (((inv - lo) / (hi - lo + 1e-8)).clip(0, 1) * 255).astype(np.uint8)
    (sd / "controls").mkdir(parents=True, exist_ok=True)
    write_video(frames["robot"], sd / "robot_only.mp4", fps)
    write_video([np.repeat(d[..., None], 3, -1) for d in depth_vis], sd / "controls" / "depth.mp4", fps)
    write_video(frames["normal"], sd / "controls" / "normal.mp4", fps)
    write_video(frames["seg"], sd / "controls" / "seg.mp4", fps)
    np.savez_compressed(sd / "controls" / "depth_m.npz", depth_m=depth_m.astype(np.float16))
    return {k: str((sd / "controls" / f).resolve()) for k, f in
            (("depth", "depth.mp4"), ("depth_m", "depth_m.npz"), ("normal", "normal.mp4"), ("seg", "seg.mp4"))}


def export_source(src: SourceRecord, root: Path = SIM_CONTROLS) -> dict[str, Any]:
    sd = root / src.source_id
    meta_path = sd / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    t0 = time.time()
    frames = render_episode(src)
    controls = write_controls(frames, sd, src.fps)
    meta = {"source_id": src.source_id, "frames": len(frames["rgb"]), "fps": src.fps, "size": [src.width, src.height],
            "controls": controls, "controls_provenance": "sim_gt", "robot_only_video": str((sd / "robot_only.mp4").resolve()),
            "depth_vis": DEPTH_VIS, "normal_frame": NORMAL_FRAME,
            "depth_range_m": [float(np.min(frames["depth_m"])), float(np.max(frames["depth_m"]))],
            "seconds": round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    p.add_argument("--sources-root", default=str(BENCH_OUT / "sources"))
    p.add_argument("--domain", default="robocasa")
    p.add_argument("--tier", default=None)
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th source starting at i")
    p.add_argument("--out-root", default=str(SIM_CONTROLS))
    args = p.parse_args()

    i, n = (int(x) for x in args.shard.split("/"))
    ids: list[str] = []
    for line in open(args.assignments, encoding="utf-8"):
        a = json.loads(line)
        if a.get("domain") == args.domain and (args.tier is None or a.get("tier") == args.tier) and a["source_id"] not in ids:
            ids.append(a["source_id"])
    root = Path(args.out_root)
    for k, sid in enumerate(ids):
        if k % n != i:
            continue
        src = SourceRecord(**json.loads((Path(args.sources_root) / sid / "source.json").read_text(encoding="utf-8")))
        try:
            meta = export_source(src, root)
            print(json.dumps({"ok": sid, "frames": meta["frames"], "seconds": meta.get("seconds")}), flush=True)
        except Exception as exc:  # keep the shard going; the source stays without controls
            print(json.dumps({"failed": sid, "error": f"{type(exc).__name__}: {exc}"[:500]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
