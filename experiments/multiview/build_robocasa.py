#!/usr/bin/env python
"""Replay cached RoboCasa365 episodes and dump synchronized agentview_left/right (+ wrist) RGB, depth, masks, K, E.

Remote only (robocasa env + EGL):
  tgpu -c gpu-cluster -node 3 bash -lc 'source outputs/bench/_run/rc_env.sh; $PY experiments/multiview/build_robocasa.py'
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.sources import robocasa as rc  # noqa: E402
from manyworlds.multiview.data import DATA, clip_indices, save_episode  # noqa: E402

CACHE = REPO / "outputs" / "bench" / "_cache" / "robocasa365"
EPISODES = [("OpenDrawer", 34, True), ("PickPlaceCounterToSink", 47, True), ("TurnOnStove", 53, True),
            ("OpenCabinet", 11, False), ("TurnOnMicrowave", 74, False)]
# main-paper analysis (09-30): left/right third-person only, one cached episode per remaining task
EXTRA = [("AdjustToasterOvenTemperature", 11, False), ("CloseFridge", 2, False), ("OpenMicrowave", 13, False),
         ("PickPlaceCounterToCabinet", 1, False), ("PickPlaceCounterToMicrowave", 10, False),
         ("PickPlaceStoveToCounter", 6, False), ("StartCoffeeMachine", 1, False)]
SIZE = 480


def export(task: str, ep: int, wrist: bool) -> str:
    import mujoco
    import robocasa  # noqa: F401
    import robosuite
    from robosuite.utils.camera_utils import get_real_depth_map

    ep_dir = CACHE / task / f"episode_{ep:06d}"
    states = np.load(ep_dir / "states.npz")["states"]
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    kw = dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False, renderer="mjviewer",
              has_offscreen_renderer=True, use_camera_obs=False)
    env = robosuite.make(**kw)
    rc._reset_to(env, model_xml, ep_meta, states[0])
    rc._apply_cam_configs(env.sim, ep_meta.get("cam_configs", {}))
    sim = env.sim
    m, d = sim.model._model, sim.data._data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, SIZE)
    m.vis.global_.offheight = max(m.vis.global_.offheight, SIZE)
    names = rc._body_roots(m)
    geom_is_robot = np.array([n.startswith(rc.ROBOT_PREFIXES) for n in names])[m.geom_bodyid]
    idx = clip_indices(len(states))
    # bodies that move during the clip (drawers, doors, knobs, objects) are dynamic, like the robot
    xpos = []
    for t in idx:
        sim.set_state_from_flattened(states[t])
        sim.forward()
        xpos.append(d.xpos.copy())
    xpos = np.stack(xpos)
    body_moving = np.linalg.norm(xpos - xpos[:1], axis=-1).max(0) > 1e-3
    geom_dyn = body_moving[m.geom_bodyid] | geom_is_robot
    cams = dict(rc.THIRD_PERSON, **(rc.WRIST if wrist else {}))
    cids = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for c, n in cams.items()}
    GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
    buf = {c: {k: [] for k in ("rgb", "depth", "dyn", "robot", "K", "E")} for c in cams}
    for t in idx:
        sim.set_state_from_flattened(states[t])
        sim.forward()
        for c, name in cams.items():
            rgb, depth = sim.render(width=SIZE, height=SIZE, camera_name=name, depth=True)
            seg = sim.render(width=SIZE, height=SIZE, camera_name=name, segmentation=True)
            rgb, depth, seg = rgb[::-1], get_real_depth_map(sim, depth[::-1]), seg[::-1]
            is_geom = seg[..., 0] == GEOM
            gid = np.where(is_geom, seg[..., 1], 0)
            K, Tcw = rc._camera_cv(m, d, cids[c], SIZE, SIZE)
            b = buf[c]
            b["rgb"].append(rgb)
            b["depth"].append(depth.astype(np.float32))
            b["dyn"].append(is_geom & geom_dyn[gid])
            b["robot"].append(is_geom & geom_is_robot[gid])
            b["K"].append(K)
            b["E"].append(Tcw)
    env.close()
    views = {c: {k: np.stack(v) for k, v in b.items()} for c, b in buf.items()}
    for v in views.values():
        v["depth"][(v["depth"] <= 0) | (v["depth"] > 20)] = 0
    eid = f"rc-{task}-ep{ep:06d}"
    save_episode(DATA / eid, {
        "episode_id": eid, "domain": "robocasa", "task": task, "instruction": ep_meta.get("lang", ""),
        "embodiment": rc.EMBODIMENT, "robot_description": rc.ROBOT_DESCRIPTION, "fps": 24,
        "source_fps": rc.FPS, "source_frames": int(len(states)), "clip_indices": idx.tolist(),
        "layout_id": ep_meta.get("layout_id"), "style_id": ep_meta.get("style_id"), "anchor_view": "left",
    }, views)
    return eid


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None)
    p.add_argument("--extra", action="store_true", help="build EXTRA instead of EPISODES")
    a = p.parse_args()
    rc.ensure_headless_gl() if hasattr(rc, "ensure_headless_gl") else None
    for task, ep, wrist in (EXTRA if a.extra else EPISODES):
        if a.only and a.only != task:
            continue
        try:
            print("DONE", export(task, ep, wrist), flush=True)
        except Exception:
            traceback.print_exc()
            print("FAIL", task, ep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
