"""RoboTwin 2.0 kinematic replay for answer-known reference videos (evaluation_protocol.md §6.1).

One physics pass re-plays a W4 calibration episode (known seed + stored planner joint path, no
planning) and records the full kinematic state on every saved frame: active-joint qpos of every
robot articulation, pose of every dynamic actor, qpos + root pose of other articulations. The
scene stays loaded; every variant is then rendered by writing states (``set_qpos`` /
``set_pose``) and taking pictures, never stepping physics, so a negative differs from its
positive only in the perturbed state channel.

Must run inside the RoboTwin env with cwd = ROBOTWIN_ROOT (see scripts/bench_render_reference_robotwin.py).
"""
from __future__ import annotations

import importlib
import json
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import perturb as P
from ..sources import robotwin as rt

KP_DEPTH_TOL_M = 0.01
REST_SPEED_M = 1e-3
FAR = np.array([50.0, 50.0, -20.0])     # parking spot for removed entities (below the ground plane)
CONTACT_SOURCE = "recorded physics contacts of the positive (kinematic variants copy them)"


class NotApplicable(Exception):
    pass


# ---------------------------------------------------------------- physics pass + recorder
class StateRecorder:
    """Replaces RoboTwin's ``_take_picture``: records state only (rendering happens later)."""

    def __init__(self, env):
        import sapien

        self.env = env
        self.fr = rt.FrameRecorder(env, [])          # W4 keypoint links / finger specs / robot ids
        robot = env.robot
        self.robot_entities = [robot.left_entity] + ([robot.right_entity] if rt.CONFIGS_IS_SEPARATE(env) else [])
        rid = set(self.fr.robot_ids.tolist())
        rigid = (sapien.physx.PhysxRigidDynamicComponent, sapien.physx.PhysxRigidStaticComponent)
        self.actors = [e for e in env.scene.get_entities()
                       if e.per_scene_id not in rid and not rt._is_scene(e.name)
                       and any(e.find_component_by_type(c) is not None for c in rigid)]
        robot_art = {id(e) for e in self.robot_entities}
        self.arts = [a for a in env.scene.get_all_articulations() if id(a) not in robot_art]
        self.frames: list[dict] = []

    def __call__(self) -> None:
        env = self.env
        rec = {
            "robot_q": [np.asarray(e.get_qpos(), np.float64) for e in self.robot_entities],
            "actor_pose": np.array([np.r_[e.get_pose().p, e.get_pose().q] for e in self.actors], np.float64).reshape(-1, 7),
            "art_q": [np.asarray(a.get_qpos(), np.float64) for a in self.arts],
            "art_root": np.array([np.r_[a.get_root_pose().p, a.get_root_pose().q] for a in self.arts], np.float64).reshape(-1, 7),
            "grip_cmd": np.array([env.robot.left_gripper_val, env.robot.right_gripper_val], np.float64),
            "kp_world": np.array([ln.get_entity_pose().p for ln in self.fr.kp_links], np.float64),
        }
        contacts = set()
        for c in env.scene.get_contacts():
            n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
            if n0 in self.fr.gripper_link_names and n1 not in self.fr.robot_link_names:
                contacts.add(n1)
            elif n1 in self.fr.gripper_link_names and n0 not in self.fr.robot_link_names:
                contacts.add(n0)
        rec["contacts"] = sorted(contacts)
        self.frames.append(rec)


def job_args(job: dict, save_path: Path) -> dict:
    """RoboTwin run args of a W4 job (same as sources.robotwin.run_job)."""
    cs = importlib.import_module("script.collect_data")
    args = rt.task_args(job, save_path)
    emb_cfg = __import__("yaml").safe_load((rt.ROBOTWIN_ROOT / "task_config" / "_embodiment_config.yml").read_text())
    files = [emb_cfg[e]["file_path"] for e in args["embodiment"][:2]] if len(args["embodiment"]) == 3 else \
        [emb_cfg[args["embodiment"][0]]["file_path"]] * 2
    args["left_robot_file"], args["right_robot_file"] = files
    args["dual_arm_embodied"] = len(args["embodiment"]) == 1
    if len(args["embodiment"]) == 3:
        args["embodiment_dis"] = args["embodiment"][2]
    args["left_embodiment_config"] = cs.get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = cs.get_embodiment_config(args["right_robot_file"])
    args["embodiment_name"] = "+".join(str(e) for e in args["embodiment"][:2]) if len(args["embodiment"]) == 3 \
        else str(args["embodiment"][0])
    return args


def replay(job: dict, raw_root: Path = rt.RAW):
    """Re-play the W4 episode (its seed + stored joint path) with the state recorder attached.
    Returns (env, recorder, w4_meta); the scene stays loaded for kinematic rendering."""
    raw = raw_root / job["job_id"]
    meta = json.loads((raw / "w4_frames.json").read_text())
    if not meta.get("ok"):
        raise RuntimeError(f"W4 replay of {job['job_id']} was not successful")
    args = job_args(job, raw)
    cs = importlib.import_module("script.collect_data")
    env = cs.class_decorator(job["task"])
    args.update(need_plan=False, save_data=True, render_freq=0)
    env.setup_demo(now_ep_num=0, seed=int(meta["seed"]), **args)
    traj = env.load_tran_data(0)
    args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
    env.set_path_lst(args)
    rec = StateRecorder(env)
    env._take_picture = rec
    env.play_once()
    meta["replay_success"] = bool(env.check_success())
    return env, rec, meta


# ---------------------------------------------------------------- scene state
@dataclass
class States:
    robot_q: list[np.ndarray]           # per robot articulation (T, dof)
    actor_pose: np.ndarray              # (T, nA, 7) p + q (wxyz)
    art_q: list[np.ndarray]
    art_root: np.ndarray                # (T, nArt, 7)
    grip_cmd: np.ndarray                # (T, 2)
    hidden_robot: bool = False          # background plate: robot parked away

    def copy(self) -> "States":
        return States([q.copy() for q in self.robot_q], self.actor_pose.copy(), [q.copy() for q in self.art_q],
                      self.art_root.copy(), self.grip_cmd.copy())

    @property
    def T(self) -> int:
        return len(self.grip_cmd)


@dataclass
class Variant:
    states: States
    object_absent: np.ndarray | None = None
    contact: np.ndarray | None = None
    post: Callable[[int, dict, dict], np.ndarray] | None = None
    needs_plate: bool = False
    info: dict = field(default_factory=dict)
    setup: Callable[[], Callable[[], None]] | None = None   # scene change for this pass; returns its undo
    follow: Callable[[int, "States"], None] | None = None   # per-frame update after set_state (proxies)
    mask_ids: list[int] = field(default_factory=list)        # extra render ids counted as the object


class Scene:
    """The loaded RoboTwin scene + recorded states + the task object."""

    def __init__(self, env, rec: StateRecorder, meta: dict, job: dict):
        import sapien

        self.sapien = sapien
        self.env, self.rec, self.meta, self.job = env, rec, meta, job
        fr = rec.frames
        T = self.T = len(fr)
        self.base = States(
            [np.stack([f["robot_q"][i] for f in fr]) for i in range(len(rec.robot_entities))],
            np.stack([f["actor_pose"] for f in fr]), [np.stack([f["art_q"][i] for f in fr]) for i in range(len(rec.arts))],
            np.stack([f["art_root"] for f in fr]), np.stack([f["grip_cmd"] for f in fr]))
        self.kp_world_rec = np.stack([f["kp_world"] for f in fr])
        self.kp_names = list(rec.fr.kp_names)
        self.robot_ids = rec.fr.robot_ids
        self.robot_root = [e.get_root_pose() for e in rec.robot_entities]
        # task object: most gripper-contacted non-scene actor, else most displaced (W4 pick_object)
        names = [a.name for a in rec.actors]
        counts = np.zeros(len(names))
        for f in fr:
            for n in f["contacts"]:
                if n in names and not rt._is_scene(n):
                    counts[names.index(n)] += 1
        if counts.max() > 0:
            oi = int(counts.argmax())
        else:
            disp = np.linalg.norm(self.base.actor_pose[:, :, :3] - self.base.actor_pose[:1, :, :3], axis=-1).max(0) \
                if len(names) else np.zeros(0)
            disp[[i for i, n in enumerate(names) if rt._is_scene(n)]] = 0
            oi = int(disp.argmax()) if len(disp) and disp.max() > 5e-3 else -1
        if oi < 0:
            raise RuntimeError(f"no task object among {names}")
        self.obj_index = oi
        self.obj = rec.actors[oi]
        self.obj_name = names[oi]
        self.obj_id = int(self.obj.per_scene_id)
        self.contact = np.array([self.obj_name in f["contacts"] for f in fr], bool)
        pos = self.base.actor_pose[:, oi, :3]
        sp = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        self.at_rest = np.maximum(np.r_[sp, sp[-1:]], np.r_[sp[:1], sp]) < REST_SPEED_M
        # arms: active-joint indices of arm and gripper joints per robot articulation
        robot = env.robot
        self.arms = {}
        for arm, ent, joints, grip in (("left", robot.left_entity, robot.left_arm_joints, robot.left_gripper),
                                       ("right", robot.right_entity, robot.right_arm_joints, robot.right_gripper)):
            active = ent.get_active_joints()
            aname = [j.get_name() for j in active]
            ei = next(i for i, e in enumerate(rec.robot_entities) if e is ent)
            ee_joint = robot.left_ee if arm == "left" else robot.right_ee
            ee_link = ee_joint.get_child_link()
            self.arms[arm] = {
                "entity": ei, "arm_idx": np.array([aname.index(j.get_name()) for j in joints]),
                "grip_idx": np.array(sorted({aname.index(g[0].get_name()) for g in grip if g[0].get_name() in aname})),
                "ee_link_index": [ln.get_name() for ln in ent.get_links()].index(ee_link.get_name()),
                "ee_link": ee_link,
            }
        ee_path = {a: self._ee_path(a) for a in self.arms}
        travel = {a: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for a, p in ee_path.items()}
        self.active_arm = max(travel, key=travel.get)
        self.ee_travel = travel

    # -- state I/O
    def set_state(self, s: States, t: int) -> None:
        Pose = self.sapien.Pose
        for i, e in enumerate(self.rec.robot_entities):
            e.set_qpos(s.robot_q[i][t])
            if s.hidden_robot:
                e.set_root_pose(Pose(FAR + [0, 3.0 * i, 0]))
            else:
                e.set_root_pose(self.robot_root[i])
        for a, pq in zip(self.rec.actors, s.actor_pose[t]):
            a.set_pose(Pose(pq[:3], pq[3:]))
        for a, q, pq in zip(self.rec.arts, [q[t] for q in s.art_q], s.art_root[t]):
            a.set_root_pose(Pose(pq[:3], pq[3:]))
            a.set_qpos(q)

    def _ee_path(self, arm: str) -> np.ndarray:
        a = self.arms[arm]
        pts = []
        for t in range(self.T):
            self.set_state(self.base, t)
            pts.append(np.asarray(a["ee_link"].get_entity_pose().p, np.float64))
        return np.stack(pts)

    def camera(self, cam: str):
        return self.rec.fr.camera_obj(cam)

    def render(self, cams: list[str], seg: bool = True) -> dict:
        self.env._update_render()
        out = {}
        for cam in cams:
            c = self.camera(cam)
            c.take_picture()
            rgba = c.get_picture("Color")
            d = {"rgb": (np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8),
                 "K": np.asarray(c.get_intrinsic_matrix(), np.float64)}
            E = np.eye(4)
            E[:3, :4] = np.asarray(c.get_extrinsic_matrix(), np.float64)[:3, :4]
            d["T_C_W"] = E
            if seg:
                d["seg"] = c.get_picture("Segmentation")[..., 1].astype(np.int32)
                d["depth"] = (-c.get_picture("Position")[..., 2]).astype(np.float32)
            out[cam] = d
        return out

    def kp_world(self) -> np.ndarray:
        return np.array([ln.get_entity_pose().p for ln in self.rec.fr.kp_links], np.float64)

    def aperture(self) -> np.ndarray:
        ap = []
        for arm in ("left", "right"):
            entity, spec = self.rec.fr.finger_q[arm]
            q = entity.get_qpos()
            ap.append(sum(abs(float(q[i]) - closed) for i, closed, _ in spec) if all(p for _, _, p in spec) else np.nan)
        return np.array(ap, np.float32)

    def ee_world(self) -> np.ndarray:
        return np.asarray(self.arms[self.active_arm]["ee_link"].get_entity_pose().p, np.float32)

    def restore(self) -> None:
        self.set_state(self.base, 0)

    def close(self) -> None:
        try:
            self.env.close_env(clear_cache=True)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- ground truth
def frame_gt(scene: Scene, fr: dict, s: States, t: int, absent: bool, contact: bool, mask_ids=()) -> dict:
    uv, z = P.project(fr["K"], fr["T_C_W"], scene.kp_world())
    H, W = fr["rgb"].shape[:2]
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inb = np.isfinite(uv).all(1) & (z > 1e-3) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    vis = np.zeros(len(uv), bool)
    for k in np.flatnonzero(inb):
        vis[k] = fr["depth"][vi[k], ui[k]] >= z[k] - KP_DEPTH_TOL_M
    robot_mask = np.isin(fr["seg"], scene.robot_ids)
    obj_mask = np.isin(fr["seg"], [scene.obj_id, *mask_ids]) if not absent else np.zeros_like(robot_mask)
    if obj_mask.any():
        ys, xs = np.nonzero(obj_mask)
        cen = np.array([xs.mean(), ys.mean()], np.float32)
    else:
        cen = np.array([np.nan, np.nan], np.float32)
    return {
        "keypoints": uv.astype(np.float32), "keypoint_visible": vis, "robot_mask": robot_mask,
        "gripper_closed": s.grip_cmd[t] < 0.5, "gripper_aperture_m": scene.aperture(),
        "object_mask": obj_mask, "object_centroid": cen, "contact": bool(contact) and not absent,
        "object_present": not absent,
        "object_pos_world": s.actor_pose[t, scene.obj_index, :3].astype(np.float32),
        "passive_pos_world": np.delete(s.actor_pose[t, :, :3], scene.obj_index, axis=0).astype(np.float32),
        "ee_pos_world": scene.ee_world(), "camera_T_C_W": fr["T_C_W"].astype(np.float32),
        "camera_K": fr["K"].astype(np.float32),
    }


def stack_gt(frames: list[dict], scene: Scene, fps: float) -> dict:
    gt = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    p = gt["object_pos_world"].astype(np.float64)
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    fwd = np.concatenate([sp, sp[-1:]]) if len(sp) else np.zeros(len(p))
    bwd = np.concatenate([sp[:1], sp]) if len(sp) else np.zeros(len(p))
    gt["object_at_rest"] = np.maximum(fwd, bwd) < REST_SPEED_M
    gt["keypoint_names"] = np.array(scene.kp_names)
    gt["camera_K"] = gt["camera_K"][0]
    gt["fps"] = np.float32(fps)
    H, W = frames[0]["robot_mask"].shape
    gt["image_diag_px"] = np.float32(np.hypot(H, W))
    return gt


def render_variant(scene: Scene, cams: list[str], v: Variant, fps: float,
                   frames: list[int] | None = None) -> dict[str, tuple[np.ndarray, dict]]:
    """Render every camera of one variant in a single pass over time (``frames``: a subset, for probes)."""
    s = v.states
    rgbs = {c: [] for c in cams}
    gts = {c: [] for c in cams}
    contact = v.contact if v.contact is not None else scene.contact
    undo = v.setup() if v.setup else None
    try:
        for t in (range(s.T) if frames is None else frames):
            scene.set_state(s, t)
            if v.follow:
                v.follow(t, s)
            frs = scene.render(cams)
            absent = bool(v.object_absent[t]) if v.object_absent is not None else False
            plates = {}
            if v.needs_plate:
                ps = s.copy()
                ps.hidden_robot = True
                ps.actor_pose[t, scene.obj_index, :3] = FAR
                scene.set_state(ps, t)
                plates = {c: d["rgb"] for c, d in scene.render(cams, seg=False).items()}
                scene.set_state(s, t)
            for c in cams:
                g = frame_gt(scene, frs[c], s, t, absent, bool(contact[t]), v.mask_ids)
                if v.needs_plate:
                    frs[c]["plate"] = plates[c]
                rgbs[c].append(v.post(t, frs[c], g) if v.post else frs[c]["rgb"])
                gts[c].append(g)
    finally:
        if undo:
            undo()
        scene.restore()
    return {c: (np.stack(rgbs[c]), stack_gt(gts[c], scene, fps)) for c in cams}


# ---------------------------------------------------------------- variants
def base_variant(scene: Scene) -> Variant:
    return Variant(scene.base.copy())


def _flat(s: States) -> tuple[np.ndarray, list[slice], list[tuple[int, int]]]:
    parts, quat, layout, off = [], [], [], 0
    for q in s.robot_q + s.art_q:
        parts.append(q)
        layout.append((off, q.shape[1]))
        off += q.shape[1]
    for arr in (s.actor_pose, s.art_root):
        for i in range(arr.shape[1]):
            parts.append(arr[:, i])
            quat.append(slice(off + 3, off + 7))
            layout.append((off, 7))
            off += 7
    parts.append(s.grip_cmd)
    layout.append((off, 2))
    return np.concatenate(parts, 1), quat, layout


def _unflat(s: States, x: np.ndarray, layout: list[tuple[int, int]]) -> States:
    out = s.copy()
    it = iter(layout)
    for i in range(len(out.robot_q)):
        o, n = next(it)
        out.robot_q[i] = x[:, o:o + n]
    for i in range(len(out.art_q)):
        o, n = next(it)
        out.art_q[i] = x[:, o:o + n]
    for arr in (out.actor_pose, out.art_root):
        for i in range(arr.shape[1]):
            o, n = next(it)
            arr[:, i] = x[:, o:o + n]
    o, n = next(it)
    out.grip_cmd = x[:, o:o + n]
    return out


def _ee_offset(scene: Scene, v: Variant, offset_world: np.ndarray, ramp: np.ndarray) -> None:
    """Sequential damped IK (SAPIEN pinocchio) of the active arm's end link to its recorded pose
    translated by ``ramp[t] * offset_world``; orientation is kept, other joints untouched."""
    arm = scene.arms[scene.active_arm]
    ei = arm["entity"]
    ent = scene.rec.robot_entities[ei]
    pm = ent.create_pinocchio_model()
    root = scene.robot_root[ei]
    root_inv = root.inv()
    mask = np.zeros(ent.dof, bool)
    mask[arm["arm_idx"]] = True
    q = v.states.robot_q[ei]
    q_prev = q[0].copy()
    res_pos = []
    for t in range(len(q)):
        pm.compute_forward_kinematics(q[t])
        pose_root = pm.get_link_pose(arm["ee_link_index"])
        target_world = root * pose_root
        target_world = scene.sapien.Pose(target_world.p + ramp[t] * offset_world, target_world.q)
        target = root_inv * target_world
        init = q[t].copy()
        init[arm["arm_idx"]] = q_prev[arm["arm_idx"]] if ramp[t] > 0 else q[t][arm["arm_idx"]]
        sol, ok, err = pm.compute_inverse_kinematics(arm["ee_link_index"], target, initial_qpos=init,
                                                     active_qmask=mask, eps=1e-5, max_iterations=400, dt=0.1, damp=1e-6)
        sol = np.asarray(sol, np.float64)
        new = q[t].copy()
        new[arm["arm_idx"]] = sol[arm["arm_idx"]]
        pm.compute_forward_kinematics(new)
        got = root * pm.get_link_pose(arm["ee_link_index"])
        res_pos.append(float(np.linalg.norm(np.asarray(got.p) - np.asarray(target_world.p))))
        q[t] = new
        q_prev = new
    v.info.update(arm=scene.active_arm, ik_max_pos_residual_m=float(max(res_pos)),
                  ik_mean_pos_residual_m=float(np.mean(res_pos)))


PRIMITIVE_EXTENT = {
    "RenderShapeBox": lambda s: np.asarray(s.half_size, np.float64),
    "RenderShapeSphere": lambda s: np.full(3, s.radius),
    "RenderShapeCylinder": lambda s: np.array([s.half_length, s.radius, s.radius]),
    "RenderShapeCapsule": lambda s: np.array([s.half_length + s.radius, s.radius, s.radius]),
}


def _object_geometry(scene: Scene) -> list[tuple]:
    """Render geometry of the task object in its entity frame: (vertices, triangles, normals, uvs, material)."""
    import sapien
    import transforms3d as t3d

    rb = scene.obj.find_component_by_type(sapien.render.RenderBodyComponent)
    if rb is None:
        raise NotApplicable("task object has no render body")
    out = []
    for sh in rb.render_shapes:
        lp = sh.get_local_pose()
        R, p = t3d.quaternions.quat2mat(lp.q), np.asarray(lp.p, np.float64)
        if isinstance(sh, sapien.render.RenderShapeTriangleMesh):
            sc = np.asarray(sh.scale, np.float64)
            pieces = [(np.asarray(pt.get_vertices(), np.float64) * sc, pt.get_triangles(), pt.get_vertex_normal(),
                       pt.get_vertex_uv(), pt.material) for pt in sh.parts]
        else:
            v = np.asarray(sh.get_vertices(), np.float64)
            want = PRIMITIVE_EXTENT.get(type(sh).__name__, lambda s: None)(sh)
            ext = np.abs(v).max(0) if len(v) else None
            if want is not None and ext is not None and np.all(ext > 1e-9) and not np.allclose(ext, want, rtol=1e-3):
                v = v / ext * want       # primitives may store unit geometry scaled by their size
            pieces = [(v, sh.get_triangles(), sh.get_vertex_normal(), sh.get_vertex_uv(), sh.material)]
        for v, tri, n, uv, m in pieces:
            n = np.asarray(n, np.float64).reshape(-1, 3) if len(n) else np.zeros_like(v)
            uv = np.asarray(uv, np.float32).reshape(-1, 2) if len(uv) else np.zeros((len(v), 2), np.float32)
            out.append((v @ R.T + p, np.asarray(tri, np.uint32).reshape(-1, 3), n @ R.T, uv, m))
    if not out:
        raise NotApplicable("task object has no render shapes")
    return out


def _proxy(scene: Scene, shapes: list, name: str):
    import sapien

    ent = sapien.Entity()
    ent.set_name(name)
    rb = sapien.render.RenderBodyComponent()
    for sh in shapes:
        rb.attach(sh)
    ent.add_component(rb)
    ent.set_pose(sapien.Pose(FAR))
    scene.env.scene.add_entity(ent)
    return ent


def _pose(pq: np.ndarray):
    import sapien

    return sapien.Pose(pq[:3], pq[3:])


def _hide_original(scene: Scene) -> None:
    """The recorded object pose stays in the state (and GT); only the rendered original is parked."""
    import sapien

    scene.obj.set_pose(sapien.Pose(FAR))


def _scale_proxy(scene: Scene, v: Variant, scale: np.ndarray) -> None:
    """Uniform scale s_t about the object's entity origin (RoboCasa: about the root-body origin): the
    original is parked and a proxy built from its own geometry and materials, rebuilt per frame."""
    import sapien

    geo = _object_geometry(scene)
    oi = scene.obj_index
    live = {}

    def build(st: float):
        shapes = [sapien.render.RenderShapeTriangleMesh((vv * st).astype(np.float32), tri, n.astype(np.float32), uv, m)
                  for vv, tri, n, uv, m in geo]
        return _proxy(scene, shapes, f"{scene.obj_name}_scaled")

    def drop():
        if "ent" in live:
            scene.env.scene.remove_entity(live.pop("ent"))

    def setup():
        return drop

    def follow(t: int, s: States):
        st = float(scale[t])
        if live.get("scale") != st:
            drop()
            live["ent"], live["scale"] = build(st), st
            v.mask_ids[:] = [int(live["ent"].per_scene_id)]
        live["ent"].set_pose(_pose(s.actor_pose[t, oi]))
        _hide_original(scene)

    v.setup, v.follow = setup, follow
    v.info.update(scale_first=float(scale[0]), scale_last=float(scale[-1]), pieces=len(geo),
                  method="original parked; per-frame proxy of its own render geometry")


def _replace_object_geometry(geo: list[tuple]) -> tuple[str, np.ndarray, np.ndarray, int]:
    pts = np.concatenate([g[0] for g in geo])
    lo, hi = pts.min(0), pts.max(0)
    center, half = (lo + hi) / 2, (hi - lo) / 2
    xy_aspect = max(half[0], half[1]) / max(min(half[0], half[1]), 1e-4)
    return ("box" if xy_aspect < 1.3 else "cylinder"), center, half, int(np.argmax(half))


def _replace_proxy(scene: Scene, v: Variant) -> None:
    """RoboCasa's replacement: a magenta primitive of the object's bounding box (box for a roughly
    round footprint, else a cylinder along the long axis) following the recorded object pose."""
    import sapien
    import transforms3d as t3d

    geo = _object_geometry(scene)
    kind, center, half, ax = _replace_object_geometry(geo)
    mat = sapien.render.RenderMaterial(base_color=[0.85, 0.12, 0.55, 1.0], roughness=0.5)
    if kind == "box":
        sh = sapien.render.RenderShapeBox((half * np.array([0.9, 0.9, 1.0])).tolist(), mat)
        q = [1.0, 0, 0, 0]
    else:   # SAPIEN cylinders run along local x
        r = float(np.sort(half)[1])
        sh = sapien.render.RenderShapeCylinder(r, float(half[ax]), mat)
        q = {0: [1.0, 0, 0, 0], 1: t3d.euler.euler2quat(0, 0, np.pi / 2).tolist(),
             2: t3d.euler.euler2quat(0, -np.pi / 2, 0).tolist()}[ax]
    sh.set_local_pose(sapien.Pose(center.tolist(), q))
    oi = scene.obj_index
    live = {}

    def setup():
        live["ent"] = _proxy(scene, [sh], f"{scene.obj_name}_replacement")
        v.mask_ids[:] = [int(live["ent"].per_scene_id)]
        return lambda: scene.env.scene.remove_entity(live.pop("ent"))

    def follow(t: int, s: States):
        live["ent"].set_pose(_pose(s.actor_pose[t, oi]))
        _hide_original(scene)

    v.setup, v.follow = setup, follow
    v.info.update(replacement=kind, half_extent_m=half.tolist(), rgba=[0.85, 0.12, 0.55, 1.0])


def make_variant(scene: Scene, kind: str, mag: float, params: dict, direction: np.ndarray, cam_diag: float) -> Variant:
    v = base_variant(scene)
    s = v.states
    T = s.T
    oi = scene.obj_index
    if kind == "ee_offset":
        _ee_offset(scene, v, direction * mag, P.ramp(T, 0, int(params.get("ramp_frames", 10))))
        v.info.update(direction_world=direction.tolist())
        if v.info["ik_max_pos_residual_m"] > max(0.25 * mag, 0.004):
            raise NotApplicable(f"IK residual {v.info['ik_max_pos_residual_m']:.4f} m for a {mag} m offset")
    elif kind == "time_warp":
        tau = P.time_warp_map(T, mag)
        x, quat, layout = _flat(s)
        v.states = _unflat(s, P.resample_qpos(x, tau, quat), layout)
        v.contact = P.resample_series(scene.contact.astype(float), tau) > 0.5
        v.info.update(scope="whole recorded state", peak_lag_frames=float(np.max(np.abs(tau - np.arange(T)))))
    elif kind == "gripper_mistime":
        k = int(mag)
        for arm in scene.arms.values():
            q = s.robot_q[arm["entity"]]
            q[:, arm["grip_idx"]] = P.shift_series(q[:, arm["grip_idx"]], k)
        s.grip_cmd = P.shift_series(s.grip_cmd, k)
        v.info.update(both_arms=True)
    elif kind == "object_delete":
        t0 = int(round(params.get("onset_frac", 0.25) * T))
        v.object_absent = np.arange(T) >= t0
        s.actor_pose[t0:, oi, :3] = FAR
        v.info.update(onset_frame=t0, method="object parked below the ground plane")
    elif kind == "object_move":
        t0 = int(round(params.get("onset_frac", 0.25) * T))
        w = P.ramp(T, t0, int(params.get("ramp_frames", 5)))
        s.actor_pose[:, oi, :3] += w[:, None] * direction[None] * mag
        v.info.update(onset_frame=t0, direction_world=direction.tolist())
    elif kind == "object_left_behind":
        t0 = P.first_true(scene.contact)
        if t0 is None:
            t0 = P.first_true(s.grip_cmd[:, 0] < 0.5, T // 2)
        frozen = P.hold_after(s.actor_pose[:, oi], t0)
        if np.abs(frozen[:, :3] - s.actor_pose[:, oi, :3]).max() < 1e-3:
            raise NotApplicable(f"object does not move after the freeze frame {int(t0)}")
        s.actor_pose[:, oi] = frozen
        v.info.update(freeze_frame=int(t0))
    elif kind == "object_slide":
        pick = P.choose_rest_interval(scene.at_rest, scene.contact)
        if pick is None:
            raise NotApplicable("no contact-free rest interval")
        a, b, tail = pick
        w = P.interval_profile(T, a, b, hold_to_end=tail)
        s.actor_pose[:, oi, :3] += w[:, None] * direction[None] * mag
        v.info.update(interval=[a, b], hold_to_end=tail)
    elif kind == "object_scale":
        _scale_proxy(scene, v, P.scale_schedule(T, mag))
    elif kind == "object_replace":
        _replace_proxy(scene, v)
    elif kind == "background_warp":
        amp = mag * cam_diag
        seed = zlib.crc32(scene.job["job_id"].encode())
        ramp_w = P.linear_ramp(T)

        def post(t: int, frame: dict, gt: dict, amp=amp, seed=seed):
            H, W = frame["rgb"].shape[:2]
            dx, dy = P.warp_field(H, W, amp, ramp_w[t], t / max(T - 1, 1), seed=seed)
            return P.warp_background(frame["rgb"], gt["robot_mask"] | gt["object_mask"], frame.get("plate"), dx, dy)

        v.post, v.needs_plate = post, True
        v.info.update(max_displacement_px=amp)
    else:
        raise KeyError(kind)
    return v


# ---------------------------------------------------------------- appearance edits (reverted by the returned undo)
def apply_lighting(scene: Scene, p: dict) -> Callable[[], None]:
    env = scene.env
    tint = np.asarray(p["tint"], np.float64)
    undo = []
    amb = np.asarray(env.scene.ambient_light, np.float64)
    env.scene.set_ambient_light(np.clip(amb * p["ambient"] * tint, 0, 1).tolist())
    undo.append(lambda amb=amb: env.scene.set_ambient_light(amb.tolist()))
    for L in list(env.direction_light_lst) + list(env.point_light_lst):
        col = np.asarray(L.get_color(), np.float64)
        L.set_color(np.clip(col * p["diffuse"] * tint, 0, 10).tolist())
        undo.append(lambda L=L, col=col: L.set_color(col.tolist()))
    shift = np.asarray(p.get("shift", (0, 0, 0)), np.float64)
    if np.any(shift):
        for L in env.point_light_lst:
            pose = L.entity.get_pose()
            L.entity.set_pose(scene.sapien.Pose(pose.p + shift, pose.q))
            undo.append(lambda L=L, pose=pose: L.entity.set_pose(pose))

    def revert():
        for u in reversed(undo):
            u()

    return revert


def _materials(entities) -> list:
    """Unique render materials of the entities' render bodies. pybind returns a fresh wrapper per
    access, so identity (``id``) does not dedupe; RenderMaterial.__eq__ compares the material."""
    import sapien

    mats = []
    for ent in entities:
        rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is None:
            continue
        for shape in rb.render_shapes:
            for part in (shape.parts if hasattr(shape, "parts") and shape.parts else [shape]):
                m = part.material
                if not any(m == u for u in mats):
                    mats.append(m)
    return mats


def _robot_materials(scene: Scene) -> list:
    return _materials([ln.entity for e in scene.rec.robot_entities for ln in e.get_links()])


def _snapshot(mats: list) -> Callable[[], None]:
    """Record every material's editable fields *before* any edit; the returned revert restores them."""
    snap = [(m, list(m.base_color), m.base_color_texture, m.roughness, m.metallic, m.specular) for m in mats]

    def revert():
        for m, col, tex, rough, metal, spec in reversed(snap):
            m.base_color = col
            m.base_color_texture = tex
            m.roughness, m.metallic, m.specular = rough, metal, spec

    return revert


def apply_robot_appearance(scene: Scene, p: dict) -> tuple[Callable[[], None], dict]:
    rgb = np.asarray(p["rgb"], np.float64)
    mode = p["mode"]
    mats = _robot_materials(scene)
    revert = _snapshot(mats)
    changed = 0
    for m in mats:
        col = np.asarray(m.base_color, np.float64)
        luma = float(col[:3] @ [0.299, 0.587, 0.114])
        new = col.copy()
        if mode == "tint":
            new[:3] = np.clip(col[:3] * rgb, 0, 1)
        elif mode == "paint_all" or (mode == "paint_light" and luma > 0.45):
            new[:3] = rgb
        else:
            continue
        if mode != "tint":
            m.base_color_texture = None
        m.base_color = new.tolist()
        if mode == "paint_all":
            m.roughness = max(0.05, 1.0 - float(p.get("shininess", 0.5)))
        changed += 1
    return revert, {"materials_changed": changed, "materials_total": len(mats)}


# ---------------------------------------------------------------- scene / material edits (texture swaps)
TEXTURE_DIR = rt.ROBOTWIN_ROOT / "assets" / "background_texture" / "seen"
TEXTURE_SUBSET_STEP = 20        # a fixed 500-texture subset of RoboTwin's 10k "seen" DR textures
SLOT_ENTITIES = {"wall": "wall", "floor": "ground", "counter": "table", "cab": "table"}


def _lab(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float64).reshape(-1, 3)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def _texture_mean(path: Path) -> list[float]:
    from PIL import Image

    im = Image.open(path).convert("RGB").resize((32, 32), Image.BILINEAR)
    return (np.asarray(im, np.float64) / 255.0).reshape(-1, 3).mean(0).tolist()


def texture_stats(cache: Path) -> dict[str, list[float]]:
    """Mean sRGB colour of the texture subset, cached as JSON (built once per node)."""
    if cache.exists():
        return json.loads(cache.read_text())
    names = sorted((p.name for p in TEXTURE_DIR.glob("*.png")), key=lambda n: int(Path(n).stem))[::TEXTURE_SUBSET_STEP]
    stats = {n: _texture_mean(TEXTURE_DIR / n) for n in names}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(stats))
    tmp.replace(cache)
    return stats


def _slot_shapes(scene: Scene, slot: str) -> list:
    """Render shapes of a scene slot: wall box, ground plane, table top (counter) or table legs (cab)."""
    import sapien

    want = SLOT_ENTITIES[slot]
    ents = [e for e in scene.env.scene.get_entities() if e.name.lower() == want]
    shapes = []
    for e in ents:
        rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is not None:
            shapes += list(rb.render_shapes)
    if slot in ("counter", "cab") and shapes:
        area = [float(np.prod(np.asarray(s.half_size)[:2])) if hasattr(s, "half_size") else 0.0 for s in shapes]
        top = int(np.argmax(area))
        shapes = [shapes[top]] if slot == "counter" else [s for i, s in enumerate(shapes) if i != top]
    return shapes


def _slot_colour(scene: Scene, slot: str, mat) -> np.ndarray:
    """Current mean colour of a slot: its DR texture (wall / table top) times base colour, else the base colour."""
    tex_id = {"wall": getattr(scene.env, "wall_texture", None), "counter": getattr(scene.env, "table_texture", None)}.get(slot)
    base = np.asarray(mat.base_color, np.float64)[:3]
    if tex_id:
        p = rt.ROBOTWIN_ROOT / "assets" / "background_texture" / f"{tex_id}.png"
        if p.exists():
            return base * np.asarray(_texture_mean(p))
    return base


def _same_shape(a, b) -> bool:
    pa, pb = a.get_local_pose(), b.get_local_pose()
    return bool(np.allclose(pa.p, pb.p) and np.allclose(pa.q, pb.q) and np.allclose(a.half_size, b.half_size))


def _copy_material(m, texture_path: Path | None = None):
    import sapien

    n = sapien.render.RenderMaterial(base_color=list(m.base_color), roughness=m.roughness, metallic=m.metallic,
                                     specular=m.specular)
    if texture_path is not None:
        n.set_base_color_texture(sapien.render.RenderTexture2D(str(texture_path)))
        n.base_color, n.metallic, n.roughness = [1.0, 1.0, 1.0, 1.0], 0.1, 0.3   # as RoboTwin's create_box
    elif m.base_color_texture is not None:
        n.set_base_color_texture(m.base_color_texture)
    return n


def apply_surfaces(scene: Scene, slots: dict[str, float], stats: dict[str, list[float]]) -> tuple[Callable[[], None], dict]:
    """RoboCasa-style texture swap per slot: pick the subset texture at colour-distance percentile
    ``q`` (CIELAB, 0 = most similar other texture, 1 = most different) from the slot's current look.
    Textures cannot be (re)bound on a live material, so the wall / table entities are rebuilt as
    visual-only copies whose materials get their textures before insertion, and the originals are
    parked; the ground plane (no tiling UVs) takes the texture's mean colour in place."""
    import sapien

    names = list(stats)
    lab = _lab(np.array([stats[n] for n in names]))
    choice, info = {}, {}
    for slot, q in slots.items():
        shapes = _slot_shapes(scene, slot)
        if not shapes:
            info[slot] = {"skipped": "no such entity"}
            continue
        cur = _lab(_slot_colour(scene, slot, shapes[0].material))[0]
        d = np.linalg.norm(lab - cur, axis=1)
        order = [i for i in np.argsort(d) if d[i] > 1.0]
        k = order[min(len(order) - 1, int(round(float(q) * (len(order) - 1))))]
        choice[slot] = names[k]
        info[slot] = {"texture": f"seen/{Path(names[k]).stem}", "percentile": float(q), "delta_e": float(d[k]),
                      "method": "mean colour" if slot == "floor" else "texture (rebuilt entity)"}
    undo = []

    def revert():
        for u in reversed(undo):
            u()
        undo.clear()

    try:
        if "floor" in choice:
            mats = _materials([e for e in scene.env.scene.get_entities() if e.name.lower() == SLOT_ENTITIES["floor"]])
            undo.append(_snapshot(mats))
            for m in mats:
                m.base_color_texture = None
                m.base_color = [*stats[choice["floor"]], 1.0]
        for ent_name in ("wall", "table"):
            mine = {s: choice[s] for s in choice if s != "floor" and SLOT_ENTITIES[s] == ent_name}
            if not mine:
                continue
            tex_shapes = {s: _slot_shapes(scene, s) for s in mine}
            for e in [e for e in scene.env.scene.get_entities() if e.name.lower() == ent_name]:
                rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
                if rb is None:
                    continue
                shapes = []
                for sh in rb.render_shapes:
                    if not hasattr(sh, "half_size"):
                        raise NotApplicable(f"{ent_name} has a non-box render shape {type(sh).__name__}")
                    slot = next((s for s, ss in tex_shapes.items() if any(_same_shape(sh, x) for x in ss)), None)
                    new = sapien.render.RenderShapeBox(list(sh.half_size), _copy_material(
                        sh.material, TEXTURE_DIR / mine[slot] if slot else None))
                    new.set_local_pose(sh.get_local_pose())
                    shapes.append(new)
                copy = _proxy(scene, shapes, f"{ent_name}_edited")
                pose = e.get_pose()
                copy.set_pose(pose)
                e.set_pose(sapien.Pose(FAR + [0, -6.0, 0]))
                undo.append(lambda e=e, pose=pose, copy=copy: (scene.env.scene.remove_entity(copy), e.set_pose(pose)))
    except Exception:
        revert()
        raise
    return revert, info


# ---------------------------------------------------------------- clutter edit (static props on the table)
CLUTTER_CLEARANCE_M = 0.06
CLUTTER_MIN_PX = 40
CLUTTER_MAX_RADIUS_M = 0.12


def _robot_link_points(scene: Scene) -> np.ndarray:
    """World positions of every robot link over all frames (keep-out for props)."""
    if getattr(scene, "_link_pts", None) is None:
        links = [ln.entity for e in scene.rec.robot_entities for ln in e.get_links()]
        pts = []
        for t in range(scene.T):
            scene.set_state(scene.base, t)
            pts.append([np.asarray(ln.get_pose().p, np.float64) for ln in links])
        scene.restore()
        scene._link_pts = np.asarray(pts).reshape(-1, 3)
    return scene._link_pts


def apply_clutter(scene: Scene, count: int, seed: int, cam: str = "head") -> tuple[Callable[[], None], dict]:
    """``count`` static RoboTwin clutter models (the task's own distractor pool, excluding models of
    the scene's objects) on the table top, clear of the robot links' swept positions and every actor's
    trajectory, and visible in ``cam`` at the first and middle frame. Removed by the revert."""
    import sapien
    import transforms3d as t3d
    from envs.utils.create_actor import create_actor
    from envs.utils.rand_create_cluttered_actor import get_available_cluttered_objects

    env = scene.env
    names, info = get_available_cluttered_objects([a.name for a in scene.rec.actors])
    pool = [(n, i) for n in names if info[n]["type"] == "glb" for i in info[n]["ids"]
            if float(info[n]["params"][i]["radius"]) <= CLUTTER_MAX_RADIUS_M]
    rng = np.random.default_rng(seed)
    top = 0.741 + float(getattr(env, "table_z_bias", 0.0))
    link = _robot_link_points(scene)
    act = scene.base.actor_pose[:, :, :3].reshape(-1, 3)
    placed, props = [], []

    def remove_all():
        for a in props:
            try:
                env.scene.remove_entity(a.actor)
            except Exception:  # noqa: BLE001
                a.actor.set_pose(sapien.Pose(FAR))
        props.clear()
        placed.clear()

    tries = 0
    try:
        for _round in range(4):
            while len(props) < count and tries < 400:
                tries += 1
                n, i = pool[int(rng.integers(len(pool)))]
                r = float(info[n]["params"][i]["radius"])
                zmax = float(info[n]["params"][i]["z_max"])
                x, y = rng.uniform(-0.6 + r, 0.6 - r), rng.uniform(-0.34 + r, 0.34 - r)
                low = link[link[:, 2] < top + zmax + 0.1]
                if len(low) and np.min(np.hypot(low[:, 0] - x, low[:, 1] - y)) < r + CLUTTER_CLEARANCE_M:
                    continue
                if len(act) and np.min(np.hypot(act[:, 0] - x, act[:, 1] - y)) < r + 0.08:
                    continue
                if any(np.hypot(px - x, py - y) < r + pr + 0.01 for px, py, pr, *_ in placed):
                    continue
                yaw = float(rng.uniform(-np.pi, np.pi))
                q = t3d.quaternions.qmult([0.707107, 0.707107, 0, 0], t3d.euler.euler2quat(0, yaw, 0))
                a = create_actor(env.scene, sapien.Pose([x, y, top], q), modelname=n, model_id=i, is_static=True)
                if a is None:
                    continue
                props.append(a)
                placed.append((x, y, r, n, i))
            # visibility: drop props hidden in the camera at both check frames, then refill
            vis = np.zeros(len(props), int)
            for t in (0, scene.T // 2):
                scene.set_state(scene.base, t)
                seg = scene.render([cam])[cam]["seg"]
                for k, a in enumerate(props):
                    vis[k] = max(vis[k], int((seg == a.actor.per_scene_id).sum()))
            scene.restore()
            keep = vis >= CLUTTER_MIN_PX
            for a in [a for a, k in zip(props, keep) if not k]:
                try:
                    env.scene.remove_entity(a.actor)
                except Exception:  # noqa: BLE001
                    a.actor.set_pose(sapien.Pose(FAR))
            props[:] = [a for a, k in zip(props, keep) if k]
            placed[:] = [p for p, k in zip(placed, keep) if k]
            if len(props) >= count or tries >= 400:
                break
    except Exception:
        remove_all()
        raise
    items = [{"model": n, "id": str(i), "xy": [round(x, 4), round(y, 4)], "radius": r} for x, y, r, n, i in placed]
    return remove_all, {"clutter": len(items), "clutter_requested": int(count), "props": items, "tries": tries}


def apply_edit(scene: Scene, family: str, p: dict, *, seed: int, stats: dict) -> tuple[Callable[[], None], dict]:
    if family == "lighting":
        return apply_lighting(scene, p), {}
    if family == "robot_appearance":
        return apply_robot_appearance(scene, p)
    if family in ("scene", "material"):
        return apply_surfaces(scene, {k: float(v) for k, v in p.items()}, stats)
    if family == "clutter":
        return apply_clutter(scene, int(p["count"]), seed)
    raise KeyError(family)


def load_jobs(job_ids: list[str] | None = None) -> list[dict]:
    from ..sources.common import CONFIG_DIR

    plan = json.loads((CONFIG_DIR / "sources_robotwin.json").read_text())
    jobs = [j for j in plan["jobs"] if j["tier"] == "calibration"]
    if job_ids:
        jobs = [j for j in jobs if j["job_id"] in job_ids]
    return jobs


def source_id(job: dict) -> str:
    return "rt-" + job["job_id"]
