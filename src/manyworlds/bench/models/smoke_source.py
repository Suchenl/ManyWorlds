"""Build a W5 smoke input from one W4 RoboCasa source: sim-GT controls + robot-only render.

Re-replays the recorded simulator states of ``outputs/bench/sources/<id>`` (robocasa
env, EGL; run remotely) and writes, for the first ``--max-frames`` frames:
  source.mp4, robot_only.mp4 (robot geoms only, black background),
  controls/depth.mp4 (inverse depth, near = bright), controls/depth_m.npz (metres),
  controls/normal.mp4 (camera-frame normals, (n+1)/2), controls/seg.mp4 (colour per body root),
plus source.json (controls in extra), requests.jsonl and assignments.jsonl.
This is also the layout W4 sources should provide under sources/<id>/controls/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import EditRequest, SourceRecord

from .media import write_video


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


def main() -> int:
    import mujoco
    import robocasa  # noqa: F401
    import robosuite
    from robosuite.utils.camera_utils import get_real_depth_map

    from manyworlds.bench.sources.robocasa import ROBOT_PREFIXES, _apply_cam_configs, _body_roots, _reset_to

    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="outputs/bench/sources/<id>")
    p.add_argument("--out", required=True, help="smoke inputs root")
    p.add_argument("--max-frames", type=int, default=81)
    p.add_argument("--request", required=True, help="EditRequest JSON file")
    args = p.parse_args()

    src = SourceRecord(**json.loads((Path(args.source) / "source.json").read_text()))
    ep_dir = Path(src.extra["states_file"]).parent
    states = np.load(ep_dir / "states.npz")["states"]
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    T = min(len(states), src.num_frames, args.max_frames)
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

    rgb_f, robot_f, depth_m, seg_f, normal_f = [], [], [], [], []
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        rgb, depth = sim.render(width=size, height=size, camera_name=cam, depth=True)
        seg = sim.render(width=size, height=size, camera_name=cam, segmentation=True)[::-1]
        rgb, depth = rgb[::-1], get_real_depth_map(sim, depth[::-1]).squeeze().astype(np.float32)
        gid = np.where(seg[..., 0] == GEOM, seg[..., 1], -1)
        body = np.where(gid >= 0, m.geom_bodyid[np.clip(gid, 0, None)], 0)
        seg_f.append(palette[root[body]])
        m.geom_rgba[~geom_is_robot, 3] = 0.0
        r_rgb = sim.render(width=size, height=size, camera_name=cam)[::-1]
        r_seg = sim.render(width=size, height=size, camera_name=cam, segmentation=True)[::-1]
        m.geom_rgba[:] = saved_rgba
        r_gid = np.where(r_seg[..., 0] == GEOM, r_seg[..., 1], -1)
        r_mask = (r_gid >= 0) & geom_is_robot[np.clip(r_gid, 0, None)]
        robot_f.append(np.where(r_mask[..., None], r_rgb, 0).astype(np.uint8))
        rgb_f.append(rgb)
        depth_m.append(depth)
        normal_f.append(((normals_from_depth(depth, fy) + 1) * 127.5).clip(0, 255).astype(np.uint8))
    env.close()

    depth_m = np.stack(depth_m)
    inv = 1.0 / np.clip(depth_m, 0.05, None)
    lo, hi = np.percentile(inv, 1), np.percentile(inv, 99)
    depth_vis = (((inv - lo) / (hi - lo + 1e-8)).clip(0, 1) * 255).astype(np.uint8)
    out = Path(args.out)
    sd = out / "sources" / src.source_id
    (sd / "controls").mkdir(parents=True, exist_ok=True)
    fps = src.fps
    write_video(rgb_f, sd / "source.mp4", fps)
    write_video(robot_f, sd / "robot_only.mp4", fps)
    write_video([np.repeat(d[..., None], 3, -1) for d in depth_vis], sd / "controls" / "depth.mp4", fps)
    write_video(normal_f, sd / "controls" / "normal.mp4", fps)
    write_video(seg_f, sd / "controls" / "seg.mp4", fps)
    np.savez_compressed(sd / "controls" / "depth_m.npz", depth_m=depth_m.astype(np.float16))
    controls = {k: str((sd / "controls" / f).resolve()) for k, f in
                (("depth", "depth.mp4"), ("depth_m", "depth_m.npz"), ("normal", "normal.mp4"), ("seg", "seg.mp4"))}
    rec = SourceRecord(**{**asdict(src), "video_path": str((sd / "source.mp4").resolve()), "num_frames": T,
                          "extra": {**src.extra, "controls": controls, "controls_provenance": "sim_gt",
                                    "robot_only_video": str((sd / "robot_only.mp4").resolve()),
                                    "smoke_of": str(Path(args.source).resolve()), "frame_indices": list(range(T)),
                                    "depth_vis": "inverse depth, 1-99 percentile per video, near=bright",
                                    "normal_frame": "OpenGL camera frame (x right, y up, z to camera), rgb=(n+1)/2"}})
    (sd / "source.json").write_text(json.dumps(asdict(rec), indent=2, ensure_ascii=False))
    req = EditRequest(**json.loads(Path(args.request).read_text()))
    refs = []
    for i, r in enumerate(req.reference_images):
        dst = out / "reference" / f"{req.request_id}_{i}{Path(r).suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(r, dst)
        refs.append(str(dst.resolve()))
    req.reference_images = refs
    (out / "requests.jsonl").write_text(json.dumps(asdict(req), ensure_ascii=False) + "\n")
    (out / "assignments.jsonl").write_text(json.dumps({"source_id": src.source_id, "request_id": req.request_id,
                                                       "tier": src.tier}) + "\n")
    print(json.dumps({"source": str(sd), "frames": T, "depth_range_m": [float(depth_m.min()), float(depth_m.max())]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
