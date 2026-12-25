#!/usr/bin/env python
"""Trajectory-derived expansion on RoboCasa: rigid task-frame shift of one demo.

Contract: source arm q -> source FK (grip site, simulator's own model) -> explicit
task-frame SE(3) (task object + every EE waypoint, robot base fixed) -> sequential
DLS IK -> gates (IK residual, joint limits, joint velocity, action limit, object
support, source-relative collision) -> execution in the RoboCasa simulator.
Failures are rejected, never clipped.

Execution uses the env's own OSC_POSE controller. The recording drove it with
deltas relative to the achieved EE pose ("achieved" goal update, base frame), so
the setpoint the controller received at step t is reconstructible from the stored
state and action. Those source setpoints are mapped through the same task-frame
SE(3) and sent as absolute setpoints from the transformed initial state (IK q[0]
+ moved object); gripper/base commands are kept. Open-loop replay of the deltas
would integrate tracking error, absolute setpoints do not.

Outputs per transform in --out-dir/transforms/<name>/, video inputs for --primary in
--out-dir/video_inputs/. Run on a CPU/GPU node, never on the dev machine:
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=<osmesa>/lib PYTHONPATH=src \
    <anchordream-robocasa python> scripts/robocasa_trajectory_shift.py --hdf5 ... --demo demo_1 \
    --transform identity:0,0,0 --transform dx_p4:0.04,0,0 --primary dx_p4 --out-dir ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import mujoco
import numpy as np
import robosuite
from PIL import Image, ImageDraw

import robocasa  # noqa: F401  (registers kitchen envs)
import robosuite.utils.transform_utils as TU
from robocasa.scripts.playback_dataset import reset_to
from scipy.spatial.transform import Rotation
from robocasa_export_sources import frame_indices, up
from robocasa_replay_render_probe import apply_ep_meta_cameras, remap_asset_paths, robot_body_ids
from manyworlds.rendering.robocasa_replay import VISUAL_GEOM_GROUP, RobotOnlyRenderer
from manyworlds.retarget.mujoco_kinematics import (
    SiteKinematics,
    contacts_at,
    new_penetrations,
    site_pose,
    support_below,
)
from manyworlds.retarget.task_frame import (
    GateResult,
    IKConfig,
    RejectCode,
    TaskFrameTransform,
    action_limit_gate,
    joint_velocity_gate,
    pose_error,
    sequential_ik,
    transform_delta_actions,
)

CAMERA = "robot0_agentview_left"
CONTROL_HZ = 20
ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
GRIP_SITE = "gripper0_right_grip_site"
TASK_OBJECT = "obj"
# Franka Panda datasheet joint velocity limits (rad/s).
PANDA_MAX_VEL = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
ARM_ACTION = slice(0, 6)
COLLISION_DEPTH_M = 1e-3
SUPPORT_HEIGHT_TOL_M = 5e-3
MAX_BASE_DRIFT = 1e-2  # base/torso qpos may settle slightly; FK/IK use the recorded value per step


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def parse_transform(spec: str) -> tuple[str, float, float, float]:
    name, vals = spec.split(":", 1)
    dx, dy, yaw_deg = (float(v) for v in vals.split(","))
    return name, dx, dy, np.deg2rad(yaw_deg)


class Episode:
    def __init__(self, hdf5: str, demo: str, camera: str):
        with h5py.File(hdf5, "r") as f:
            self.env_meta = json.loads(f["data"].attrs["env_args"])
            g = f[f"data/{demo}"]
            self.states = g["states"][()]
            self.actions = g["actions"][()]
            self.eef_obs = g["obs/robot0_eef_pos"][()]
            self.stored_rgb = g[f"obs/{camera}_image"][()]
            self.model_file_raw = g.attrs["model_file"]
            self.ep_meta_raw = g.attrs["ep_meta"]
        self.model_file = remap_asset_paths(self.model_file_raw)
        self.ep_meta = remap_asset_paths(self.ep_meta_raw)
        self.meta = json.loads(self.ep_meta)
        self.T = len(self.actions)


class Sim:
    """RoboCasa env restored to one episode; exposes its compiled model."""

    def __init__(self, ep: Episode, camera: str):
        kw = dict(ep.env_meta["env_kwargs"])
        kw.update(env_name=ep.env_meta["env_name"], has_renderer=False, renderer="mjviewer",
                  has_offscreen_renderer=True, use_camera_obs=False)
        self.ep = ep
        self.camera = camera
        self.env = robosuite.make(**kw)
        self.reset(ep.states[0])
        self.model = self.env.sim.model._model
        robot, arm, ctrl = self.controller()
        if (getattr(ctrl, "input_ref_frame", None) != "base" or getattr(ctrl, "_goal_update_mode", None) != "achieved"
                or ctrl.input_type != "delta"):
            raise RuntimeError("expected OSC delta control in base frame with achieved-goal updates")
        self.eef_site = robot.eef_site_id[arm]
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.env.objects[TASK_OBJECT].joints[0])
        self.obj_qadr = int(self.model.jnt_qposadr[jid])
        self.obj_dadr = int(self.model.jnt_dofadr[jid])
        self.obj_body = int(self.env.obj_body_id[TASK_OBJECT])
        self.nq, self.nv = self.model.nq, self.model.nv
        self.base_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")

    def reset(self, state: np.ndarray) -> dict:
        reset_to(self.env, {"states": state, "model": self.ep.model_file, "ep_meta": self.ep.ep_meta})
        return apply_ep_meta_cameras(self.env.sim, self.ep.ep_meta)

    def controller(self):
        robot = self.env.robots[0]
        arm = robot.arms[0]
        return robot, arm, robot.part_controllers[arm]

    def controller_origin(self) -> tuple[np.ndarray, np.ndarray]:
        robot, arm, _ = self.controller()
        pos, ori = robot.composite_controller.get_controller_base_pose(controller_name=arm)
        return np.asarray(pos, dtype=np.float64), np.asarray(ori, dtype=np.float64).reshape(3, 3)

    def source_setpoints(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """World-frame OSC setpoint of every recorded step: achieved EE pose composed with
        the scaled delta, exactly as the "achieved"/base-frame controller computed it."""
        _, _, ctrl = self.controller()
        out = []
        for s, a in zip(states, actions):
            self.env.sim.set_state_from_flattened(s)
            self.env.sim.forward()
            o_pos, o_ori = self.controller_origin()
            ee = site_pose(self.env.sim.data._data, self.eef_site)
            d = ctrl.scale_action(np.asarray(a[ARM_ACTION], dtype=np.float64))
            S = np.eye(4)
            S[:3, 3] = ee[:3, 3] + o_ori @ d[:3]
            S[:3, :3] = o_ori @ TU.quat2mat(TU.axisangle2quat(d[3:6])) @ o_ori.T @ ee[:3, :3]
            out.append(S)
        return np.stack(out)

    def absolute_command(self, setpoint: np.ndarray) -> np.ndarray:
        o_pos, o_ori = self.controller_origin()
        pos = o_ori.T @ (setpoint[:3, 3] - o_pos)
        rotvec = Rotation.from_matrix(o_ori.T @ setpoint[:3, :3]).as_rotvec()
        return np.concatenate([pos, rotvec])

    def render(self, h: int = 128, w: int = 128) -> np.ndarray:
        return self.env.sim.render(camera_name=self.camera, height=h, width=w)[::-1].copy()

    def qpos(self, state: np.ndarray) -> np.ndarray:
        return state[1 : 1 + self.nq]


def transformed_state(sim: Sim, state: np.ndarray, arm_qadr: np.ndarray, q_arm: np.ndarray | None,
                      tf: TaskFrameTransform, zero_arm_vel: bool = False, arm_dadr: np.ndarray | None = None) -> np.ndarray:
    s = state.copy()
    qpos = s[1 : 1 + sim.nq]
    if q_arm is not None:
        qpos[arm_qadr] = q_arm
    W = tf.world_delta
    a = sim.obj_qadr
    qpos[a : a + 3] = W[:3, :3] @ qpos[a : a + 3] + W[:3, 3]
    qpos[a + 3 : a + 7] = quat_mul(mat_to_quat(W[:3, :3]), qpos[a + 3 : a + 7])
    qvel = s[1 + sim.nq :]
    d = sim.obj_dadr
    qvel[d : d + 3] = W[:3, :3] @ qvel[d : d + 3]
    qvel[d + 3 : d + 6] = W[:3, :3] @ qvel[d + 3 : d + 6]
    if zero_arm_vel and arm_dadr is not None:
        qvel[arm_dadr] = 0.0
    return s


def collision_gate(sim: Sim, ep: Episode, target_states: np.ndarray, robot_bodies: set[str],
                   name: str = "collision") -> tuple[GateResult, list[dict]]:
    data = mujoco.MjData(sim.model)
    involving = robot_bodies | {mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, sim.obj_body)}
    trace, first = [], None
    for t in range(ep.T):
        src = contacts_at(sim.model, data, sim.qpos(ep.states[t]), COLLISION_DEPTH_M)
        tgt = contacts_at(sim.model, data, sim.qpos(target_states[t]), COLLISION_DEPTH_M)
        new = new_penetrations(src, tgt, involving)
        worst = max(new.values()) if new else 0.0
        trace.append({"t": t, "n_new": len(new), "max_new_depth_m": worst})
        if new and first is None:
            first = (t, {f"{a}|{b}": v for (a, b), v in sorted(new.items(), key=lambda kv: -kv[1])[:5]})
    detail = {
        "rule": f"reject any robot/task-object body pair penetrating > {COLLISION_DEPTH_M} m that the source "
                "demonstration does not also make at the same step",
        "steps_checked": ep.T,
        "steps_with_new_penetration": int(sum(r["n_new"] > 0 for r in trace)),
        "max_new_depth_m": float(max(r["max_new_depth_m"] for r in trace)),
    }
    if first is None:
        return GateResult(name, True, detail=detail), trace
    return GateResult(name, False, RejectCode.COLLISION, first[0], {**detail, "first_new_pairs": first[1]}), trace


def support_gate(sim: Sim, ep: Episode, tf: TaskFrameTransform) -> GateResult:
    """The moved object must rest on the same support body at the same height."""
    data = mujoco.MjData(sim.model)

    def probe(state):
        qpos = sim.qpos(state).copy()
        data.qpos[:] = qpos
        mujoco.mj_forward(sim.model, data)
        p = data.xpos[sim.obj_body].copy()
        a = sim.obj_qadr
        data.qpos[a : a + 3] += np.array([0.0, 0.0, -50.0])  # park the object out of the ray
        mujoco.mj_forward(sim.model, data)
        body, dist = support_below(sim.model, data, p + np.array([0.0, 0.0, 0.05]), -1)
        return p, body, dist

    p0, body0, d0 = probe(ep.states[0])
    p1, body1, d1 = probe(transformed_state(sim, ep.states[0], np.array([], dtype=int), None, tf))
    detail = {
        "source_object_pos": p0.tolist(), "moved_object_pos": p1.tolist(),
        "source_support_body": body0, "moved_support_body": body1,
        "source_support_dist_m": d0, "moved_support_dist_m": d1, "height_tol_m": SUPPORT_HEIGHT_TOL_M,
    }
    ok = body0 is not None and body1 == body0 and abs(d1 - d0) <= SUPPORT_HEIGHT_TOL_M
    return GateResult("object_support", ok, None if ok else RejectCode.WORKSPACE, None if ok else 0, detail)


def execute(sim: Sim, ep: Episode, s0: np.ndarray, actions: np.ndarray, targets: np.ndarray | None,
            render: bool, setpoints: np.ndarray | None = None) -> dict:
    """Step the env from ``s0``. With ``setpoints`` the arm part of every action is replaced
    by the absolute base-frame OSC setpoint; gripper/base parts come from ``actions``."""
    cams = sim.reset(s0)
    env = sim.env
    if setpoints is not None:
        sim.controller()[2].input_type = "absolute"
    frames, states, ee, success, sent = [], [], [], [], []
    states.append(env.sim.get_state().flatten())
    ee.append(site_pose(env.sim.data._data, sim.eef_site))
    if render:
        frames.append(sim.render())
    for t, a in enumerate(actions):
        a = np.asarray(a, dtype=np.float64).copy()
        if setpoints is not None:
            a[ARM_ACTION] = sim.absolute_command(setpoints[t])
        sent.append(a)
        env.step(a)
        states.append(env.sim.get_state().flatten())
        ee.append(site_pose(env.sim.data._data, sim.eef_site))
        success.append(bool(env._check_success()))
        if render:
            frames.append(sim.render())
    ee = np.stack(ee)
    if setpoints is not None:
        sim.controller()[2].input_type = "delta"
    out = {
        "ep_meta_cameras": cams,
        "sent_actions": np.stack(sent),
        "states": np.stack(states),
        "ee": ee,
        "frames": np.stack(frames) if render else None,
        "success_final": success[-1],
        "success_any": any(success),
        "first_success_step": success.index(True) + 1 if any(success) else None,
        "object_final_pos": env.sim.data.body_xpos[sim.obj_body].copy(),
        "object_final_quat": env.sim.data.body_xquat[sim.obj_body].copy(),
    }
    if targets is not None:
        n = min(len(targets), len(ee))
        pe = [np.linalg.norm(pose_error(targets[t], ee[t])[0]) for t in range(n)]
        re = [np.linalg.norm(pose_error(targets[t], ee[t])[1]) for t in range(n)]
        out["ee_tracking"] = {"mean_pos_err_m": float(np.mean(pe)), "max_pos_err_m": float(np.max(pe)),
                              "mean_rot_err_rad": float(np.mean(re)), "max_rot_err_rad": float(np.max(re))}
    return out


def write_video(frames: np.ndarray, path: Path, h: int, w: int, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wr = imageio.get_writer(str(path), fps=fps, quality=9, macro_block_size=1)
    for im in up(frames, h, w, Image.Resampling.BICUBIC):
        wr.append_data(np.asarray(im))
    wr.close()


def label(im: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(im)
    ImageDraw.Draw(pil).text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(pil)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--demo", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--transform", action="append", required=True, help="name:dx_m,dy_m,yaw_deg (world, about object)")
    p.add_argument("--primary", required=True)
    p.add_argument("--execute-rejected", action="store_true", help="also execute rejected transforms (diagnostic only)")
    p.add_argument("--camera", default=CAMERA)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    ep = Episode(args.hdf5, args.demo, args.camera)
    sim = Sim(ep, args.camera)
    model = sim.model
    kin = SiteKinematics(model, GRIP_SITE, ARM_JOINTS)
    kin.set_reference(sim.qpos(ep.states[0]))
    if kin.site_id != sim.eef_site:
        raise RuntimeError("grip site differs from the controller eef site")
    fixed = np.setdiff1d(np.arange(kin.qadr.min()), kin.qadr)  # base + torso slots precede the arm
    base_drift = float(np.abs(ep.states[:, 1 + fixed] - ep.states[0, 1 + fixed]).max())
    if base_drift > MAX_BASE_DRIFT:
        raise RuntimeError(f"mobile base/torso moves {base_drift} in this demo; not a fixed-base trajectory")

    def use_recorded_base(t: int) -> None:
        kin.set_reference(sim.qpos(ep.states[t]))

    arm_dadr = kin.dadr
    keep, _ = robot_body_ids(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
    robot_bodies = {names[i] for i in np.flatnonzero(keep)}

    q_src = ep.states[:, 1 + kin.qadr]
    source_ee = []
    for t, q in enumerate(q_src):
        use_recorded_base(t)
        source_ee.append(kin.fk(q))
    source_ee = np.stack(source_ee)
    fk_vs_obs = np.linalg.norm(source_ee[:, :3, 3] - ep.eef_obs, axis=1)
    R_base = sim.env.sim.data.body_xmat[sim.base_body].reshape(3, 3).copy()
    obj_p0 = sim.env.sim.data.body_xpos[sim.obj_body].copy()

    # MuJoCo joint limits are soft: the demonstration itself may overshoot a range slightly.
    # The gate uses the model range widened only to what the source actually reached.
    limits = kin.limits.copy()
    limits[:, 0] = np.minimum(limits[:, 0], q_src.min(0))
    limits[:, 1] = np.maximum(limits[:, 1], q_src.max(0))

    # untransformed reference: camera sanity + source replay (recorded deltas, open loop)
    frame0 = sim.render()
    src_cam_diff = float(np.abs(frame0.astype(np.float32) - ep.stored_rgb[0].astype(np.float32)).mean())
    ref_exec = execute(sim, ep, ep.states[0], ep.actions, source_ee, False)
    src_obj_final = ep.states[-1, 1 + sim.obj_qadr : 1 + sim.obj_qadr + 3]
    setpoints_src = sim.source_setpoints(ep.states[: ep.T], ep.actions)

    np.save(out / "source_actions.npy", ep.actions)
    np.save(out / "source_arm_q.npy", q_src)
    np.save(out / "source_ee_poses.npy", source_ee)
    np.save(out / "source_osc_setpoints_world.npy", setpoints_src)
    source_summary = {
        "hdf5": args.hdf5, "task": args.task, "demo": args.demo, "lang": ep.meta.get("lang"),
        "steps": ep.T, "control_hz": CONTROL_HZ, "camera": args.camera,
        "grip_site": GRIP_SITE, "arm_joints": list(ARM_JOINTS),
        "recorded_base_torso_qpos_drift_max": base_drift,
        "source_fk_vs_stored_eef_pos_m": {"mean": float(fk_vs_obs.mean()), "max": float(fk_vs_obs.max())},
        "render_frame0_vs_stored_obs_mean_abs_uint8": src_cam_diff,
        "source_object_initial_pos": obj_p0.tolist(),
        "source_object_final_pos_stored": src_obj_final.tolist(),
        "robot_base_world_rotation": R_base.tolist(),
        "controller": "OSC_POSE delta, input_ref_frame=base, goal_update_mode=achieved, input clip [-1,1]",
        "joint_limits_model": kin.limits.tolist(),
        "joint_limits_gate": limits.tolist(),
        "joint_limit_note": "gate range = model range widened to the source's own soft-limit overshoot",
        "untransformed_open_loop_replay": {
            "success_final": ref_exec["success_final"], "first_success_step": ref_exec["first_success_step"],
            "object_final_pos": ref_exec["object_final_pos"].tolist(),
            "object_final_err_vs_stored_m": float(np.linalg.norm(ref_exec["object_final_pos"] - src_obj_final)),
            "ee_tracking_vs_source": ref_exec["ee_tracking"],
        },
        "files": {"source_actions": "source_actions.npy", "source_arm_q": "source_arm_q.npy",
                  "source_ee_poses": "source_ee_poses.npy", "source_osc_setpoints": "source_osc_setpoints_world.npy"},
    }
    print(json.dumps({"source": source_summary}, default=float), flush=True)

    specs = [parse_transform(s) for s in args.transform]
    ik_cfg = IKConfig()
    results = {}
    exec_primary = None
    for name, dx, dy, yaw in specs:
        tf = TaskFrameTransform.planar(
            dx, dy, yaw, obj_p0,
            f"world-frame planar task-frame motion about the task object's initial position; "
            f"applied to task object pose and every grip-site waypoint of {args.task}/{args.demo}; robot base fixed")
        tdir = out / "transforms" / name
        tdir.mkdir(parents=True, exist_ok=True)
        targets = np.stack([tf.apply_pose(x) for x in source_ee])
        setpoints = np.stack([tf.apply_pose(x) for x in setpoints_src])
        ik = sequential_ik(targets, q_src[0], kin.fk_jac, limits, ik_cfg, q_posture=q_src,
                           before_step=use_recorded_base)
        ik_states = np.stack([transformed_state(sim, ep.states[t], kin.qadr, ik.q[t], tf) for t in range(ep.T)])
        cgate, ctrace = collision_gate(sim, ep, ik_states, robot_bodies)
        gates = [ik.gate, joint_velocity_gate(ik.q, 1.0 / CONTROL_HZ, PANDA_MAX_VEL), support_gate(sim, ep, tf), cgate]
        accepted = all(g.passed for g in gates)
        # informational: could the transform be expressed in the recorded delta action space?
        dpos, drot = transform_delta_actions(ep.actions[:, 0:3], ep.actions[:, 3:6], tf.world_delta[:3, :3], R_base)
        delta_t = ep.actions.copy()
        delta_t[:, 0:3], delta_t[:, 3:6] = dpos, drot
        delta_info = action_limit_gate(delta_t[:, ARM_ACTION]).as_dict()
        np.save(tdir / "transformed_delta_actions.npy", delta_t)
        np.save(tdir / "transformed_osc_setpoints_world.npy", setpoints)
        np.save(tdir / "ik_joint_trajectory.npy", ik.q)
        np.save(tdir / "target_ee_poses.npy", targets)
        (tdir / "ik_residuals.json").write_text(json.dumps({
            "pos_residual_m": ik.pos_residual_m.tolist(), "rot_residual_rad": ik.rot_residual_rad.tolist(),
            "iterations": ik.iterations.tolist(), "config": ik_cfg.__dict__,
            "joint_deviation_from_source_rad_max": float(np.abs(ik.q - q_src).max()),
        }, indent=1))
        (tdir / "collision_trace.json").write_text(json.dumps(ctrace))
        rec = {
            "transform": tf.as_dict(), "accepted": accepted,
            "gates": [g.as_dict() for g in gates],
            "rejected_by": [g.name for g in gates if not g.passed],
            "ik_summary": {"max_pos_residual_m": float(ik.pos_residual_m.max()),
                           "max_rot_residual_rad": float(ik.rot_residual_rad.max()),
                           "mean_iterations": float(ik.iterations.mean())},
            "delta_action_representability_info": {**delta_info, "note": "not a gate: execution uses absolute setpoints"},
        }
        if accepted or args.execute_rejected:
            s0 = transformed_state(sim, ep.states[0], kin.qadr, ik.q[0], tf, zero_arm_vel=True, arm_dadr=arm_dadr)
            is_primary = name == args.primary
            ex = execute(sim, ep, s0, ep.actions, targets, render=is_primary, setpoints=setpoints)
            expected_final = tf.apply_point(src_obj_final)
            q_exec = ex["states"][:, 1 + kin.qadr]
            xgate, _ = collision_gate(sim, ep, ex["states"][: ep.T], robot_bodies, name="executed_collision")
            np.save(tdir / "executed_actions.npy", ex["sent_actions"])
            rec["execution"] = {
                "diagnostic_only": not accepted,
                "mode": "absolute OSC setpoints = task-frame SE(3) x source setpoints; gripper/base from source",
                "executed_state_collision_check": xgate.as_dict(),
                "executed_q_vs_ik_q_max_abs_rad_per_joint": np.abs(q_exec[: len(ik.q)] - ik.q).max(0).tolist(),
                "success_final": ex["success_final"], "success_any": ex["success_any"],
                "first_success_step": ex["first_success_step"],
                "object_initial_pos": s0[1 + sim.obj_qadr : 1 + sim.obj_qadr + 3].tolist(),
                "object_final_pos": ex["object_final_pos"].tolist(),
                "object_final_quat_wxyz": ex["object_final_quat"].tolist(),
                "expected_object_final_pos": expected_final.tolist(),
                "object_final_err_vs_expected_m": float(np.linalg.norm(ex["object_final_pos"] - expected_final)),
                "object_final_displacement_vs_source_m": (ex["object_final_pos"] - src_obj_final).tolist(),
                "ee_tracking_vs_target": ex["ee_tracking"],
                "executed_q_vs_ik_q_max_abs_rad": float(np.abs(q_exec[: len(ik.q)] - ik.q).max()),
                "ep_meta_cameras": ex["ep_meta_cameras"],
            }
            np.save(tdir / "executed_states.npy", ex["states"])
            if is_primary:
                exec_primary = (name, tf, ex, ik)
        (tdir / "result.json").write_text(json.dumps(rec, indent=1, default=float))
        results[name] = rec
        print(json.dumps({name: {k: rec[k] for k in ("accepted", "rejected_by", "ik_summary")},
                          "execution": rec.get("execution", {}).get("success_final")}, default=float), flush=True)

    video = None
    if exec_primary is not None:
        name, tf, ex, ik = exec_primary
        if not results[name]["accepted"]:
            raise RuntimeError("primary transform was rejected; refusing to build video inputs")
        vdir = out / "video_inputs"
        states = ex["states"][: ep.T]  # state before each action, like the stored obs
        rgb = ex["frames"][: ep.T]
        idx = frame_indices(ep.T, args.num_frames, False)
        renderer = RobotOnlyRenderer(ep.model_file_raw, cam_configs=ep.meta.get("cam_configs"), camera=args.camera,
                                     height=rgb.shape[1], width=rgb.shape[2])
        va, va_mask = [], []
        for i in idx:
            im, m = renderer.render(states[i])
            va.append(im), va_mask.append(m)
        renderer.close()
        va = np.stack(va)
        va_mask = np.stack(va_mask)
        # visible-robot pixels of the full-scene replay must fall inside the FK silhouette;
        # visual geoms only (collision geoms are not drawn in the RGB either)
        seg_r = mujoco.Renderer(model, rgb.shape[1], rgb.shape[2])
        seg_r.enable_segmentation_rendering()
        seg_opt = mujoco.MjvOption()
        seg_opt.geomgroup[:] = 0
        seg_opt.geomgroup[VISUAL_GEOM_GROUP] = 1
        data = mujoco.MjData(model)
        geom_robot = keep[model.geom_bodyid]
        prec, iou, visible = [], [], []
        for k, i in enumerate(idx):
            data.qpos[:] = states[i][1 : 1 + sim.nq]
            mujoco.mj_forward(model, data)
            seg_r.update_scene(data, camera=args.camera, scene_option=seg_opt)
            seg = seg_r.render()
            vis = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & geom_robot[np.clip(seg[..., 0], 0, None)] & (seg[..., 0] >= 0)
            visible.append(vis)
            prec.append(float((vis & va_mask[k]).sum() / max(vis.sum(), 1)))
            iou.append(float((vis & va_mask[k]).sum() / max((vis | va_mask[k]).sum(), 1)))
        seg_r.close()
        sid = f"robocasa_{args.task}_{args.demo}__{name}"
        gt_path = vdir / "gt_robot_masks" / f"{sid}.npz"
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt = np.stack([np.asarray(Image.fromarray(v).resize((args.width, args.height), Image.Resampling.NEAREST))
                       for v in visible])
        np.savez_compressed(gt_path, masks=gt, frame_indices=idx)
        write_video(rgb[idx], vdir / "source" / f"{sid}.mp4", args.height, args.width, args.fps)
        write_video(va, vdir / "visual_action" / f"{sid}.mp4", args.height, args.width, args.fps)
        write_video(ep.stored_rgb[idx], vdir / "untransformed_stored" / f"robocasa_{args.task}_{args.demo}.mp4",
                    args.height, args.width, args.fps)
        np.save(vdir / "frame_indices.npy", idx)
        # diagnostic montage: stored source | transformed replay | transformed FK Visual Action
        grasp = int(np.argmax(ep.actions[:, 6] > 0)) if (ep.actions[:, 6] > 0).any() else ep.T // 2
        picks = [0, grasp, (grasp + ep.T - 1) // 2, ep.T - 1]
        cols = []
        for t in picks:
            k = int(np.argmin(np.abs(idx - t)))
            col = [label(ep.stored_rgb[t], f"src t={t}"), label(rgb[t], f"{name}"), label(va[k], "FK VA")]
            cols.append(np.concatenate(col, 0))
        mont = np.concatenate(cols, 1)
        (out / "diagnostics").mkdir(exist_ok=True)
        Image.fromarray(mont).resize((mont.shape[1] * 3, mont.shape[0] * 3), Image.Resampling.NEAREST).save(
            out / "diagnostics" / f"montage_{name}.png")
        diff = [label(np.abs(rgb[t].astype(int) - ep.stored_rgb[t].astype(int)).clip(0, 255).astype(np.uint8) * 3, f"|diff| t={t}")
                for t in picks]
        Image.fromarray(np.concatenate(diff, 1)).resize((128 * 4 * 3, 128 * 3), Image.Resampling.NEAREST).save(
            out / "diagnostics" / f"absdiff_vs_source_{name}.png")
        video = {
            "source_action_id": sid,
            "lang": ep.meta.get("lang", ""),
            "transform": name,
            "direct_motion_reference": str((vdir / "source" / f"{sid}.mp4").resolve()),
            "visual_action_motion_reference": str((vdir / "visual_action" / f"{sid}.mp4").resolve()),
            "untransformed_stored_video": str((vdir / "untransformed_stored" / f"robocasa_{args.task}_{args.demo}.mp4").resolve()),
            "frame_indices": idx.tolist(), "num_frames": int(len(idx)), "export_resolution": [args.height, args.width],
            "fps": args.fps, "render_resolution": list(rgb.shape[1:3]), "grasp_step": grasp,
            "fk_silhouette_vs_visible_robot": {"mean_precision": float(np.mean(prec)), "min_precision": float(np.min(prec)),
                                               "mean_iou": float(np.mean(iou))},
            "gt_robot_masks": str(gt_path.resolve()),
        }
        (vdir / "video_inputs.json").write_text(json.dumps(video, indent=1))

    summary = {"source": source_summary, "transforms": results, "primary": args.primary, "video_inputs": video,
               "timing_s": time.time() - t_start,
               "versions": {"robosuite": robosuite.__version__, "mujoco": mujoco.__version__}}
    (out / "sim_results.json").write_text(json.dumps(summary, indent=1, default=float))
    sim.env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
