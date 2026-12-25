#!/usr/bin/env python
"""Robot-only FK renders for DROID sources (W9), W5 input contract: sources/<sid>/robot_only.mp4 + marker entry.

The robosuite Panda + Robotiq85 MuJoCo model is posed from the recorded ``observation.state.joint_position`` /
``gripper_position`` (frames 1:1 with source.mp4, see sources/droid.py) and rendered from the source camera:
calibrated DROID extrinsics (camera.npz T_world_to_cam, robot base = world) with the nominal ZED 2 intrinsic.
Robot pixels come from MuJoCo's segmentation render; everything else is black.

Run in the robocasa env with rc_env.sh (MUJOCO_GL=egl, software llvmpipe; CPU only).
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench import w9_inputs as W  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402

DROID_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/droid_1000"))
GRIPPER_CLOSED_RAD = 0.8   # Robotiq85 finger_joint range 0..0.8 in the robosuite model
PROVENANCE = "fk_render_approx:droid_joint_state+calibrated_extrinsics+nominal_K"
# Spot checks: the render coincides with the W2 gt keypoints, but DROID's per-episode extrinsics + nominal K can put
# it off the imaged robot by up to ~10% of the frame width (e.g. ep000251-exterior2), hence "approx".
ALIGNMENT_NOTE = ("matches the W2 gt keypoint projection exactly; offset from the imaged robot depends on DROID's "
                  "per-episode calibration and the nominal K (0 to ~10% of frame width in spot checks)")


def build_model():
    import xml.etree.ElementTree as ET

    import mujoco
    from robosuite.models import MujocoWorldBase
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots import Panda

    world = MujocoWorldBase()
    robot = Panda()
    robot.add_gripper(gripper_factory("Robotiq85Gripper"))
    world.merge(robot)
    world.worldbody.append(ET.Element("camera", name="w9cam", pos="0 0 0", quat="1 0 0 0", fovy="45"))
    world.worldbody.append(ET.Element("light", pos="0 0 3", dir="0 0 -1", directional="true", diffuse="0.7 0.7 0.7"))
    model = world.get_model(mode="mujoco")
    model.opt.gravity[:] = 0
    return model, mujoco.MjData(model)


def joint_addr(model, suffixes: list[str]) -> list[int]:
    import mujoco

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(model.njnt)]
    gp = next(n for n in names if n.endswith("left_inner_finger_joint"))[:-len("left_inner_finger_joint")]
    out = []
    for suf in suffixes:
        hit = [j for j, n in enumerate(names) if n == gp + suf] or \
              [j for j, n in enumerate(names) if n.endswith(suf) and not n.startswith(gp)]
        if len(hit) != 1:
            raise RuntimeError(f"joint *{suf}: {len(hit)} matches in {names}")
        out.append(int(model.jnt_qposadr[hit[0]]))
    return out


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(-1))
    return q


def process(src: dict, model, data, renderer_cache: dict, overwrite: bool) -> dict:
    import mujoco
    import pandas as pd

    sid = src["source_id"]
    sd = W.SOURCES / sid
    out = sd / "robot_only.mp4"
    meta_p = sd / "inputs_meta.json"
    if not overwrite and out.exists() and meta_p.exists() and "robot_only" in json.loads(meta_p.read_text()):
        return {"skipped": True}
    t0 = time.time()
    T, H, Wd = int(src["num_frames"]), int(src["height"]), int(src["width"])
    ep, cam = src["extra"]["episode_key"], src["camera"]
    df = pd.read_parquet(DROID_ROOT / "data" / "chunk-000" / f"{ep}.parquet",
                         columns=["observation.state.joint_position", "observation.state.gripper_position"])
    q = np.stack(df["observation.state.joint_position"].to_numpy()).astype(np.float64)[:T]
    g = np.stack(df["observation.state.gripper_position"].to_numpy()).reshape(-1).astype(np.float64)[:T]
    camz = np.load(sd / "camera.npz")
    K, Tcw = camz["K"], camz["T_world_to_cam"]
    if len(q) != T or len(Tcw) != T:
        raise RuntimeError(f"length mismatch: joints {len(q)}, camera {len(Tcw)}, frames {T}")

    arm = joint_addr(model, [f"joint{i}" for i in range(1, 8)])
    pos_j = joint_addr(model, ["finger_joint", "left_inner_knuckle_joint", "right_outer_knuckle_joint",
                               "right_inner_knuckle_joint"])
    neg_j = joint_addr(model, ["left_inner_finger_joint", "right_inner_finger_joint"])
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "w9cam")
    key = (H, Wd)
    if key not in renderer_cache:
        renderer_cache[key] = mujoco.Renderer(model, H, Wd)
    r = renderer_cache[key]

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1                        # robosuite visual meshes; group 0 holds the collision proxies
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    frames, frac = [], []
    for t in range(T):
        fy, cy = K[t][1, 1], K[t][1, 2]
        model.cam_fovy[cid] = np.degrees(2 * np.arctan(H / 2 / fy))
        T_wc = np.linalg.inv(Tcw[t])
        model.cam_pos[cid] = T_wc[:3, 3]
        model.cam_quat[cid] = mat_to_quat(T_wc[:3, :3] @ np.diag([1.0, -1.0, -1.0]))   # OpenCV -> MuJoCo camera
        data.qpos[:] = 0
        data.qpos[arm] = q[t]
        th = float(np.clip(g[t], 0, 1)) * GRIPPER_CLOSED_RAD
        data.qpos[pos_j] = th
        data.qpos[neg_j] = -th
        mujoco.mj_forward(model, data)
        r.update_scene(data, camera=cid, scene_option=opt)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=cid, scene_option=opt)
        seg = r.render()
        r.disable_segmentation_rendering()
        m = seg[..., 0] >= 0
        rgb[~m] = 0
        frames.append(rgb)
        frac.append(float(m.mean()))
    W.write_mp4_ffmpeg(frames, out, float(src["fps"]))
    W.update_marker(sid, src, robot_only={"path": "robot_only.mp4", "provenance": PROVENANCE},
                    extra={"robot_only": "robosuite Panda + Robotiq85 MuJoCo model posed from DROID joint_position / "
                                         "gripper_position (0 open..1 closed -> finger 0..0.8 rad), rendered from the "
                                         "calibrated exterior extrinsics with nominal ZED 2 K; black background",
                           "robot_only_alignment": ALIGNMENT_NOTE,
                           "robot_only_mean_fraction": float(np.mean(frac)),
                           "robot_only_script": "scripts/bench_w9_robot_droid.py"})
    return {"frames": T, "robot_frac": round(float(np.mean(frac)), 4), "s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ids = W.source_ids(Path(args.assignments), {"droid"})
    if args.ids:
        keep = set(args.ids.split(","))
        ids = [s for s in ids if s in keep]
    i, n = (int(x) for x in args.shard.split("/"))
    mine = [s for k, s in enumerate(sorted(ids)) if k % n == i]
    model, data = build_model()
    cache: dict = {}
    for sid in mine:
        try:
            print(json.dumps({"ok": sid, **process(W.load_source(sid), model, data, cache, args.overwrite)}), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"failed": sid, "error": f"{type(exc).__name__}: {exc}"[:500]}), flush=True)
    print(json.dumps({"shard_done": args.shard, "n": len(mine)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
