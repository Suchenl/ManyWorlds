"""RoboCasa kinematic replay for reference videos: full-scene MuJoCo model built from the
episode's own ``model_file`` (+ its generative textures and camera configs), per-frame
ground truth, simulator edits and state perturbations. Physics is never stepped
(``mj_forward`` only). Needs the ``anchordream-robocasa`` env (robocasa 1.5.1, the simulator
the dataset was recorded with) and a headless GL backend (``MUJOCO_GL=egl`` or ``osmesa``).
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ...rendering.robocasa_replay import _remap, apply_cam_configs, default_robosuite_assets
from . import perturb as P

ROBOT_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_", "base0_")
GRIPPER_PREFIX = "gripper0_"
ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
GRIP_SITE = "gripper0_right_grip_site"
KEYPOINTS = (
    ("link0", "robot0_link0"), ("link1", "robot0_link1"), ("link2", "robot0_link2"),
    ("link3", "robot0_link3"), ("link4", "robot0_link4"), ("link5", "robot0_link5"),
    ("link6", "robot0_link6"), ("link7", "robot0_link7"), ("wrist", "robot0_right_hand"),
    ("gripper_base", "gripper0_right_right_gripper"),
    ("fingertip_left", "gripper0_right_finger_joint1_tip"),
    ("fingertip_right", "gripper0_right_finger_joint2_tip"),
)
HIDDEN_GROUP = 5
VISUAL_GROUP = 1
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0])
KP_DEPTH_TOL_M = 0.06
CONTACT_DIST_M = 1e-3
REST_SPEED_M = 1e-3
TEX_SLOTS = {"cab": "cab_tex", "counter": "counter_tex", "wall": "wall_tex", "floor": "floor_tex"}
TEX_DIRS = {"cab": "cabinet", "counter": "counter", "wall": "wall", "floor": "floor"}


def robocasa_assets_dir() -> Path:
    import robocasa

    return Path(robocasa.__file__).parent / "models" / "assets"


def remap_robocasa_paths(text: str) -> str:
    local = str(robocasa_assets_dir()) + "/"
    return re.sub(r"/[^\"'\s<>]*?/robocasa/models/assets/", local, text)


# ---------------------------------------------------------------- episode
@dataclass
class Episode:
    hdf5: str
    demo: str
    task: str
    states: np.ndarray = field(repr=False, default=None)
    actions: np.ndarray = field(repr=False, default=None)
    model_file: str = field(repr=False, default="")
    ep_meta: dict = field(repr=False, default_factory=dict)
    interaction_type: str = ""
    gripper_index: int = 6          # action column of the gripper command (+1 close)
    states_full: np.ndarray | None = field(repr=False, default=None)   # untruncated (debug --max-frames)

    @classmethod
    def load(cls, hdf5: str, demo: str, task: str, interaction_type: str = "") -> "Episode":
        import h5py

        with h5py.File(hdf5, "r") as f:
            g = f["data"][demo]
            ep = cls(hdf5, demo, task, g["states"][()], g["actions"][()], g.attrs["model_file"],
                     json.loads(remap_robocasa_paths(g.attrs["ep_meta"])), interaction_type)
        return ep

    @classmethod
    def load_lerobot(cls, ep_dir: str, task: str, episode: int, interaction_type: str = "") -> "Episode":
        """RoboCasa365 LeRobot extras (states.npz, model.xml.gz, ep_meta.json, episode parquet),
        as extracted by ``manyworlds.bench.sources.robocasa.extract_episode``."""
        import gzip

        import pandas as pd

        d = Path(ep_dir)
        states = np.load(d / "states.npz")["states"]
        actions = np.stack(pd.read_parquet(d / f"episode_{episode:06d}.parquet")["action"].to_numpy())
        T = min(len(states), len(actions))
        model = gzip.open(d / "model.xml.gz").read().decode()
        meta = json.loads(remap_robocasa_paths((d / "ep_meta.json").read_text()))
        return cls(str(d), f"ep{episode:06d}", task, states[:T], actions[:T], model, meta, interaction_type,
                   gripper_index=11)

    @property
    def T(self) -> int:
        return int(self.actions.shape[0])

    def gripper_command_closed(self) -> np.ndarray:
        return self.actions[:, self.gripper_index] > 0

    def gen_textures(self) -> dict[str, str]:
        g = self.ep_meta.get("gen_textures") or {}
        if isinstance(g, str):
            import ast

            g = ast.literal_eval(g)
        return dict(g)

    def fixture_refs(self) -> dict[str, str]:
        r = self.ep_meta.get("fixture_refs") or {}
        if isinstance(r, str):
            import ast

            r = ast.literal_eval(r)
        return dict(r)


def _add_missing_cameras(root: ET.Element, cam_configs: dict) -> None:
    """RoboCasa365 MJCFs keep only the robot's own cameras; the recording env re-adds the
    per-episode cameras of ``ep_meta['cam_configs']`` under their parent body."""
    have = {c.get("name") for c in root.iter("camera")}
    bodies = {b.get("name"): b for b in root.iter("body")}
    for name, cfg in cam_configs.items():
        parent = bodies.get(cfg.get("parent_body"))
        if name in have or parent is None:
            continue
        ET.SubElement(parent, "camera", name=name, mode="fixed",
                      pos=" ".join(repr(float(x)) for x in cfg["pos"]),
                      quat=" ".join(repr(float(x)) for x in cfg["quat"]))


def build_scene_xml(ep: Episode, *, textures: dict[str, str] | None = None, clutter: list[dict] | None = None,
                    offscreen: int = 1024) -> str:
    """The episode's MJCF as the recording env compiled it (asset paths, generative textures,
    per-episode cameras); ``textures`` overrides slots ('cab', 'counter', 'wall', 'floor') with
    texture files; ``clutter`` appends static, non-colliding geoms."""
    from robocasa.utils import texture_swap as TS

    xml = remap_robocasa_paths(ep.model_file)
    root = ET.fromstring(xml)
    assets = default_robosuite_assets()
    for el in root.iter():
        f = el.get("file")
        if f and "robosuite/models/assets/" in f:
            el.set("file", _remap(f, assets))
    cam_cfg = ep.ep_meta.get("cam_configs") or {}
    _add_missing_cameras(root, cam_cfg)
    apply_cam_configs(root, cam_cfg)
    xml = ET.tostring(root, encoding="unicode")
    tex = {k: ep.gen_textures()[v] for k, v in TEX_SLOTS.items() if v in ep.gen_textures()}
    tex.update(textures or {})
    rng = np.random.default_rng(0)
    if "cab" in tex:
        xml = TS.replace_cab_textures(rng, xml, new_cab_texture_file=tex["cab"])
    if "counter" in tex:
        xml = TS.replace_counter_top_texture(rng, xml, new_counter_top_texture_file=tex["counter"])
    if "wall" in tex:
        xml = TS.replace_wall_texture(rng, xml, new_wall_texture_file=tex["wall"])
    if "floor" in tex:
        xml = TS.replace_floor_texture(rng, xml, new_floor_texture_file=tex["floor"])
    root = ET.fromstring(xml)
    if clutter:
        world = root.find("worldbody")
        for i, c in enumerate(clutter):
            b = ET.SubElement(world, "body", name=f"w3_clutter_{i}", pos=" ".join(f"{x:.5f}" for x in c["pos"]))
            ET.SubElement(b, "geom", name=f"w3_clutter_geom_{i}", type=c["type"],
                          size=" ".join(f"{x:.5f}" for x in c["size"]), rgba=" ".join(f"{x:.4f}" for x in c["rgba"]),
                          euler=" ".join(f"{x:.4f}" for x in c.get("euler", (0, 0, 0))),
                          contype="0", conaffinity="0", group=str(VISUAL_GROUP), mass="0.1")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(offscreen))
    glob.set("offheight", str(offscreen))
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------- task object
@dataclass
class TaskObject:
    kind: str                       # "free" | "articulated"
    root_body: int
    bodies: np.ndarray              # subtree body ids
    geoms: np.ndarray               # all geoms of the subtree
    visual_geoms: np.ndarray
    centroid_body: int              # body tracked for 3D position (handle for articulated parts)
    qadr: int                       # free joint qpos address or hinge/slide qpos address
    joint: int
    name: str
    contact_geom: int = -1          # buttons: invisible press region; contact = fingertip proximity
    contact_radius: float = 0.0
    geom_only: bool = False         # button modelled as visual geoms of the appliance body (no own body/joint)


def _names(m, typ, n):
    import mujoco

    return [mujoco.mj_id2name(m, typ, i) or "" for i in range(n)]


def subtree(m, root: int) -> np.ndarray:
    keep = np.zeros(m.nbody, dtype=bool)
    keep[root] = True
    for i in range(root + 1, m.nbody):
        if keep[m.body_parentid[i]]:
            keep[i] = True
    return np.flatnonzero(keep)


def find_task_object(m, ep: Episode) -> TaskObject:
    import mujoco

    bnames = _names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody)
    jnames = _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt)
    refs = ep.fixture_refs()
    fx = refs.get("door_fxtr") or refs.get("drawer_fxtr")
    states = ep.states_full if ep.states_full is not None else ep.states
    if "obj_main" in bnames and ep.interaction_type in ("", "pick_place"):
        root = bnames.index("obj_main")
        j = int(m.body_jntadr[root])
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError("obj_main has no free joint")
        bodies = subtree(m, root)
        kind, centroid = "free", root
    elif fx:
        cand = [j for j, n in enumerate(jnames) if n.startswith(fx) and m.jnt_type[j] in
                (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
        if not cand:
            raise RuntimeError(f"no joints for fixture {fx}")
        q = states[:, 1:1 + m.nq]
        j = max(cand, key=lambda k: np.ptp(q[:, m.jnt_qposadr[k]]))
        root = int(m.jnt_bodyid[j])
        bodies = subtree(m, root)
        handles = [b for b in bodies if "handle" in bnames[b]]
        kind, centroid = "articulated", (handles[0] if handles else root)
    elif ep.task in PRESS_REGION_HINT:
        return _find_button(m, ep, bnames, jnames)
    else:
        from ..sources.robocasa import _target_joint

        j = _target_joint(m, states, ep.task, ep.interaction_type or "articulated", refs)
        root = int(m.jnt_bodyid[j])
        bodies = subtree(m, root)
        handles = [b for b in bodies if "handle" in bnames[b]]
        kind, centroid = "articulated", (handles[0] if handles else root)
    in_sub = np.isin(m.geom_bodyid, bodies)
    geoms = np.flatnonzero(in_sub)
    vis = np.flatnonzero(in_sub & (m.geom_group == VISUAL_GROUP))
    return TaskObject(kind, root, bodies, geoms, vis, int(centroid), int(m.jnt_qposadr[j]), int(j), bnames[root])


# press region geom (invisible) and the visible button joints of the same appliance
PRESS_REGION_HINT = {
    "TurnOnMicrowave": (r"^microwave.*start_button$", r"^microwave.*Button\d*_joint$"),
    "StartCoffeeMachine": (r"^coffee_machine.*start_button$", r"^coffee_machine.*Button\d*_joint$"),
}
PRESS_MARGIN_M = 0.01
BUTTON_MAX_RBOUND_M = 0.06


def _find_button(m, ep: Episode, bnames: list[str], jnames: list[str]) -> TaskObject:
    """Buttons are rigid in the recorded states: the pressed region is the press-region geom the
    hand comes closest to; the task object is the visible button body nearest to that region."""
    import mujoco

    region_pat, joint_pat = PRESS_REGION_HINT[ep.task]
    gnames = _names(m, mujoco.mjtObj.mjOBJ_GEOM, m.ngeom)
    regions = [g for g, n in enumerate(gnames) if re.search(region_pat, n)]
    if not regions:   # some kitchens split the press region: start_button_1, start_button_2
        regions = [g for g, n in enumerate(gnames) if re.search(region_pat[:-1] + r"_\d+$", n)]
    joints = [j for j, n in enumerate(jnames) if re.search(joint_pat, n)]
    if not regions:
        raise RuntimeError(f"no press region for {ep.task}")
    d = mujoco.MjData(m)
    hand = bnames.index("robot0_right_hand")
    best = {g: np.inf for g in regions}
    nq = m.nq
    for t in np.linspace(0, len(ep.states) - 1, min(len(ep.states), 60)).astype(int):
        d.qpos[:] = ep.states[t, 1:1 + nq]
        mujoco.mj_kinematics(m, d)
        for g in regions:
            best[g] = min(best[g], float(np.linalg.norm(d.geom_xpos[g] - d.xpos[hand])))
    region = min(best, key=best.get)
    d.qpos[:] = ep.states[0, 1:1 + nq]
    mujoco.mj_kinematics(m, d)
    radius = float(m.geom_rbound[region]) + PRESS_MARGIN_M
    if not joints:
        return _button_geoms(m, d, region, radius, bnames)
    j = min(joints, key=lambda k: float(np.linalg.norm(d.xpos[m.jnt_bodyid[k]] - d.geom_xpos[region])))
    root = int(m.jnt_bodyid[j])
    bodies = subtree(m, root)
    in_sub = np.isin(m.geom_bodyid, bodies)
    return TaskObject("button", root, bodies, np.flatnonzero(in_sub),
                      np.flatnonzero(in_sub & (m.geom_group == VISUAL_GROUP)), root, int(m.jnt_qposadr[j]), int(j),
                      bnames[root], contact_geom=int(region), contact_radius=float(m.geom_rbound[region]) + PRESS_MARGIN_M)


def _button_geoms(m, d, region: int, radius: float, bnames: list[str]) -> TaskObject:
    """Appliances whose buttons are plain visual geoms of the appliance body: the task object is
    the visual geoms of the region's appliance centred within the press region."""
    body = int(m.geom_bodyid[region])
    top = body
    while m.body_parentid[top] != 0:
        top = int(m.body_parentid[top])
    appliance = subtree(m, top)
    cand = (m.geom_group == VISUAL_GROUP) & np.isin(m.geom_bodyid, appliance)
    dist = np.linalg.norm(d.geom_xpos - d.geom_xpos[region], axis=1)
    near = cand & (dist < max(radius, 0.03))
    if not near.any():   # mesh origins can sit away from the button: bounding-sphere overlap, small parts only
        near = cand & (dist < m.geom_rbound + radius) & (m.geom_rbound < BUTTON_MAX_RBOUND_M)
    vis = np.flatnonzero(near)   # empty: the button is baked into the appliance mesh (object not separable)
    return TaskObject("button", body, np.array([body]), vis, vis, body, -1, -1, bnames[body],
                      contact_geom=int(region), contact_radius=radius, geom_only=True)


# ---------------------------------------------------------------- scene
class Scene:
    """Compiled full-scene model + offscreen renderer for one camera set."""

    def __init__(self, xml: str, ep: Episode, height: int, width: int):
        import mujoco

        self.mj = mujoco
        self.ep = ep
        self.m = mujoco.MjModel.from_xml_string(xml)
        if self.m.nq != ep.states.shape[1] - 1 - self.m.nv:
            raise RuntimeError(f"qpos layout mismatch: model nq={self.m.nq} nv={self.m.nv}, states {ep.states.shape}")
        self.d = mujoco.MjData(self.m)
        self.H, self.W = height, width
        m = self.m
        bn = _names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody)
        robot_body = np.array([n.startswith(ROBOT_PREFIXES) for n in bn])
        for i in range(1, m.nbody):
            if robot_body[m.body_parentid[i]]:
                robot_body[i] = True
        self.robot_bodies = np.flatnonzero(robot_body)
        self.robot_geoms = np.flatnonzero(robot_body[m.geom_bodyid])
        self.robot_visual = np.flatnonzero(robot_body[m.geom_bodyid] & (m.geom_group == VISUAL_GROUP))
        grip_body = np.array([n.startswith(GRIPPER_PREFIX) for n in bn])
        self.gripper_geoms = np.flatnonzero(grip_body[m.geom_bodyid])
        # Saved RoboCasa MJCFs carry robosuite's translucent visualization rgba on robot geoms.
        has_mat = m.geom_matid[self.robot_visual] >= 0
        m.geom_rgba[self.robot_visual[has_mat]] = DEFAULT_RGBA
        m.geom_rgba[self.robot_visual[~has_mat], 3] = 1.0
        self.obj = find_task_object(m, ep)
        self.kp_names = [k for k, _ in KEYPOINTS]
        self.kp_bodies = np.array([bn.index(b) for _, b in KEYPOINTS])
        self.tip_bodies = self.kp_bodies[-2:]
        self._obj_geom_set = set(self.obj.geoms.tolist())
        self._grip_geom_set = set(self.gripper_geoms.tolist())
        jn = _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt)
        self.arm_qadr = np.array([m.jnt_qposadr[jn.index(j)] for j in ARM_JOINTS])
        self.finger_qadr = np.array([m.jnt_qposadr[jn.index(j)] for j in FINGER_JOINTS])
        self.free_quat_slices = [slice(int(m.jnt_qposadr[j]) + 3, int(m.jnt_qposadr[j]) + 7)
                                 for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[VISUAL_GROUP] = 1
        self.opt.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(m, height, width)
        self._saved: dict[str, np.ndarray] = {}
        self._dirty_meshes: set[int] = set()
        self.qpos_base = ep.states[:, 1:1 + m.nq].astype(np.float64).copy()

    # -- state / camera
    def set_qpos(self, q: np.ndarray) -> None:
        self.d.qpos[:] = q
        self.mj.mj_forward(self.m, self.d)

    def camera_K(self, camera: str) -> np.ndarray:
        cid = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_CAMERA, camera)
        return P.intrinsics_from_fovy(float(self.m.cam_fovy[cid]), self.H, self.W)

    def camera_T_C_W(self, camera: str) -> np.ndarray:
        cid = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_CAMERA, camera)
        return P.mujoco_camera_T_C_W(self.d.cam_xpos[cid], self.d.cam_xmat[cid])

    # -- rendering
    def render(self, camera: str, rgb: bool = True, seg: bool = True, depth: bool = True):
        r = self.renderer
        out = {}
        r.update_scene(self.d, camera=camera, scene_option=self.opt)
        if rgb:
            out["rgb"] = r.render().copy()
        if seg:
            r.enable_segmentation_rendering()
            r.update_scene(self.d, camera=camera, scene_option=self.opt)
            s = r.render()
            r.disable_segmentation_rendering()
            gid = np.where(s[..., 1] == int(self.mj.mjtObj.mjOBJ_GEOM), s[..., 0], -1)
            out["geom"] = gid
        if depth:
            r.enable_depth_rendering()
            r.update_scene(self.d, camera=camera, scene_option=self.opt)
            out["depth"] = r.render().copy()
            r.disable_depth_rendering()
        return out

    def upload_mesh(self, mesh_id: int) -> None:
        self.renderer._gl_context.make_current()
        self.mj.mjr_uploadMesh(self.m, self.renderer._mjr_context, int(mesh_id))
        self._dirty_meshes.add(int(mesh_id))

    # -- per-variant model field snapshots (hooks save before their first change; the render
    #    loop restores after every variant). Per-shard edits modify the model directly.
    def save(self, *names: str) -> None:
        for n in names:
            if n not in self._saved:
                self._saved[n] = getattr(self.m, n).copy()

    def restore(self) -> None:
        for n, v in self._saved.items():
            getattr(self.m, n)[:] = v
        dirty = sorted(self._dirty_meshes) if "mesh_vert" in self._saved else []
        self._saved.clear()
        for mid in dirty:
            self.upload_mesh(mid)
        self._dirty_meshes = set()

    def object_pos(self) -> np.ndarray:
        if self.obj.geom_only:
            g = self.obj.visual_geoms if len(self.obj.visual_geoms) else [self.obj.contact_geom]
            return self.d.geom_xpos[g].mean(0)
        return self.d.xpos[self.obj.centroid_body].copy()

    def object_contact(self) -> bool:
        """Gripper-object contact in the current state (buttons: fingertip within the press region)."""
        o, d = self.obj, self.d
        if o.contact_geom >= 0:
            return bool(np.linalg.norm(d.xpos[self.tip_bodies] - d.geom_xpos[o.contact_geom], axis=1).min()
                        < o.contact_radius)
        og, gg = self._obj_geom_set, self._grip_geom_set
        return any(c.dist <= CONTACT_DIST_M and ((c.geom1 in og and c.geom2 in gg) or (c.geom2 in og and c.geom1 in gg))
                   for c in d.contact[: d.ncon])

    def hide_geoms(self, geoms: np.ndarray) -> None:
        self.save("geom_group")
        self.m.geom_group[geoms] = HIDDEN_GROUP

    def close(self) -> None:
        self.renderer.close()


# ---------------------------------------------------------------- ground truth
def frame_gt(scene: Scene, camera: str, frame: dict, closed_cmd: bool, object_absent: bool = False) -> dict:
    m, d = scene.m, scene.d
    K, T_C_W = scene.camera_K(camera), scene.camera_T_C_W(camera)
    pts = d.xpos[scene.kp_bodies]
    uv, z = P.project(K, T_C_W, pts)
    H, W = scene.H, scene.W
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inb = (z > 1e-3) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    vis = np.zeros(len(pts), dtype=bool)
    dep = frame["depth"]
    for k in np.flatnonzero(inb):
        vis[k] = dep[vi[k], ui[k]] >= z[k] - KP_DEPTH_TOL_M
    geom = frame["geom"]
    robot_mask = np.isin(geom, scene.robot_geoms)
    obj_mask = np.isin(geom, scene.obj.geoms) if not object_absent else np.zeros_like(robot_mask)
    if obj_mask.any():
        ys, xs = np.nonzero(obj_mask)
        cen = np.array([xs.mean(), ys.mean()], dtype=np.float32)
    else:
        cen = np.array([np.nan, np.nan], dtype=np.float32)
    contact = False if object_absent else scene.object_contact()
    q = d.qpos
    return {
        "keypoints": uv.astype(np.float32), "keypoint_visible": vis, "robot_mask": robot_mask,
        "gripper_closed": bool(closed_cmd),
        "gripper_aperture_m": np.float32(q[scene.finger_qadr[0]] - q[scene.finger_qadr[1]]),
        "object_mask": obj_mask, "object_centroid": cen, "contact": contact, "object_present": not object_absent,
        "object_pos_world": scene.object_pos().astype(np.float32),
        "ee_pos_world": d.site_xpos[scene.mj.mj_name2id(m, scene.mj.mjtObj.mjOBJ_SITE, GRIP_SITE)].astype(np.float32).copy(),
        "camera_T_C_W": T_C_W.astype(np.float32),
    }


def stack_gt(frames: list[dict], scene: Scene, camera: str, fps: float) -> dict:
    gt = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    p = gt["object_pos_world"].astype(np.float64)
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    fwd = np.concatenate([sp, sp[-1:]]) if len(sp) else np.zeros(len(p))
    bwd = np.concatenate([sp[:1], sp]) if len(sp) else np.zeros(len(p))
    gt["object_at_rest"] = np.maximum(fwd, bwd) < REST_SPEED_M
    gt["keypoint_names"] = np.array(scene.kp_names)
    gt["camera_K"] = scene.camera_K(camera).astype(np.float32)
    gt["fps"] = np.float32(fps)
    gt["image_diag_px"] = np.float32(np.hypot(scene.H, scene.W))
    return gt


# ---------------------------------------------------------------- variants (states + hooks)
@dataclass
class Variant:
    """A perturbed replay: qpos per frame, gripper command per frame, and optional per-frame
    model hooks (applied after ``set_qpos``; must be undone by ``Scene.restore``)."""
    qpos: np.ndarray
    closed: np.ndarray
    hooks: list[Callable[[Scene, int], None]] = field(default_factory=list)
    object_absent: np.ndarray | None = None
    post: Callable[[int, dict, dict], np.ndarray] | None = None   # (t, frame, gt) -> rgb
    needs_plate: bool = False
    info: dict = field(default_factory=dict)


def base_variant(scene: Scene) -> Variant:
    return Variant(scene.qpos_base.copy(), scene.ep.gripper_command_closed().copy())


def _object_world_offset(scene: Scene, qpos: np.ndarray, offsets: np.ndarray, hooks: list) -> None:
    """Translate the task object by ``offsets[t]`` (world) in every frame."""
    o = scene.obj
    if o.kind == "free":
        qpos[:, o.qadr:o.qadr + 3] += offsets
        return
    scene.set_qpos(qpos[0])
    if o.geom_only:
        R_b = scene.d.xmat[o.root_body].reshape(3, 3).copy()

        def geom_hook(s: Scene, t: int, R_b=R_b):
            s.save("geom_pos")
            s.m.geom_pos[o.visual_geoms] = s._saved["geom_pos"][o.visual_geoms] + (R_b.T @ offsets[t])
            s.mj.mj_kinematics(s.m, s.d)

        hooks.append(geom_hook)
        return
    parent = int(scene.m.body_parentid[o.root_body])
    R_p = scene.d.xmat[parent].reshape(3, 3).copy()
    base_pos = scene.m.body_pos[o.root_body].copy()

    def hook(s: Scene, t: int, R_p=R_p, base_pos=base_pos):
        s.save("body_pos")
        s.m.body_pos[o.root_body] = base_pos + R_p.T @ offsets[t]
        s.mj.mj_kinematics(s.m, s.d)
        s.mj.mj_collision(s.m, s.d)

    hooks.append(hook)


def _hinge_radius(scene: Scene) -> float:
    o = scene.obj
    scene.set_qpos(scene.qpos_base[0])
    anchor = scene.d.xanchor[o.joint]
    axis = scene.d.xaxis[o.joint]
    v = scene.d.xpos[o.centroid_body] - anchor
    r = np.linalg.norm(v - np.dot(v, axis) * axis)
    return float(max(r, 0.05))


def make_variant(scene: Scene, kind: str, mag: float, params: dict, base_gt: dict, direction: np.ndarray) -> Variant:
    from ...retarget.mujoco_kinematics import SiteKinematics
    from ...retarget.task_frame import IKConfig, sequential_ik

    v = base_variant(scene)
    T = len(v.qpos)
    o = scene.obj
    if kind.startswith("object_") and o.geom_only and not len(o.visual_geoms):
        raise NotApplicable("button is part of the appliance mesh (no separable visual geometry)")
    if kind == "ee_offset":
        kin = SiteKinematics(scene.m, GRIP_SITE, ARM_JOINTS)
        q_src = v.qpos[:, scene.arm_qadr]
        ee = []
        for t in range(T):
            kin.set_reference(v.qpos[t])
            ee.append(kin.fk(q_src[t]))
        w = P.ramp(T, 0, int(params.get("ramp_frames", 10)))
        targets = P.offset_poses(np.stack(ee), direction * mag, w)
        lim = kin.limits.copy()
        lim[:, 0] = np.minimum(lim[:, 0], q_src.min(0))
        lim[:, 1] = np.maximum(lim[:, 1], q_src.max(0))
        ik = sequential_ik(targets, q_src[0], kin.fk_jac, lim, IKConfig(), q_posture=q_src,
                           before_step=lambda t: kin.set_reference(v.qpos[t]))
        v.qpos[:, scene.arm_qadr] = ik.q
        v.info.update(direction_world=direction.tolist(), ik_max_pos_residual_m=float(ik.pos_residual_m.max()),
                      ik_gate=ik.gate.as_dict())
    elif kind == "time_warp":
        tau = P.time_warp_map(T, mag)
        v.qpos = P.resample_qpos(v.qpos, tau, scene.free_quat_slices)
        v.closed = P.resample_series(v.closed.astype(float), tau) > 0.5
        v.info.update(scope="whole recorded state", peak_lag_frames=float(np.max(np.abs(tau - np.arange(T)))))
    elif kind == "gripper_mistime":
        k = int(mag)
        v.qpos[:, scene.finger_qadr] = P.shift_series(v.qpos[:, scene.finger_qadr], k)
        v.closed = P.shift_series(v.closed, k)
    elif kind == "object_delete":
        t0 = int(round(params.get("onset_frac", 0.25) * T))
        v.object_absent = np.arange(T) >= t0

        def hook(s: Scene, t: int, t0=t0):
            s.save("geom_group")
            s.m.geom_group[o.visual_geoms] = HIDDEN_GROUP if t >= t0 else s._saved["geom_group"][o.visual_geoms]

        v.hooks.append(hook)
        v.info.update(onset_frame=t0)
    elif kind == "object_move":
        t0 = int(round(params.get("onset_frac", 0.25) * T))
        w = P.ramp(T, t0, int(params.get("ramp_frames", 5)))
        _object_world_offset(scene, v.qpos, w[:, None] * direction[None] * mag, v.hooks)
        v.info.update(onset_frame=t0, direction_world=direction.tolist())
    elif kind in ("object_left_behind", "object_slide") and o.kind == "button":
        raise NotApplicable("button is rigid in the recording (never moves)")
    elif kind == "object_left_behind":
        t0 = P.first_true(base_gt["contact"])
        if t0 is None:
            t0 = P.first_true(v.closed, T // 2)
        sl = slice(o.qadr, o.qadr + 7) if o.kind == "free" else slice(o.qadr, o.qadr + 1)
        frozen = P.hold_after(v.qpos[:, sl], t0)
        if np.abs(frozen - v.qpos[:, sl]).max() < 1e-4:
            raise NotApplicable(f"object does not move after the freeze frame {int(t0)}")
        v.qpos[:, sl] = frozen
        v.info.update(freeze_frame=int(t0))
    elif kind == "object_replace":
        _replace_object_hook(scene, v)
    elif kind == "object_slide":
        pick = P.choose_rest_interval(base_gt["object_at_rest"], base_gt["contact"])
        if pick is None:
            raise NotApplicable("no contact-free rest interval")
        s, e, tail = pick
        w = P.interval_profile(T, s, e, hold_to_end=tail)
        if o.kind == "free":
            _object_world_offset(scene, v.qpos, w[:, None] * direction[None] * mag, v.hooks)
        else:
            v.qpos[:, o.qadr] += w * mag / _hinge_radius(scene)
        v.info.update(interval=[s, e], hold_to_end=tail)
    elif kind == "object_scale" and o.geom_only:
        raise NotApplicable("button geoms belong to the appliance body (no own scaling origin)")
    elif kind == "object_scale":
        _scale_object_hook(scene, v, P.scale_schedule(T, mag))
    elif kind == "background_warp":
        amp = mag * float(np.hypot(scene.H, scene.W))
        seed = zlib.crc32(f"{scene.ep.task}/{scene.ep.demo}".encode())
        ramp_w = P.linear_ramp(T)

        def post(t: int, frame: dict, gt: dict, amp=amp, seed=seed):
            dx, dy = P.warp_field(scene.H, scene.W, amp, ramp_w[t], t / max(T - 1, 1), seed=seed)
            return P.warp_background(frame["rgb"], gt["robot_mask"] | gt["object_mask"], frame.get("plate"), dx, dy)

        v.post, v.needs_plate = post, True
        v.info.update(max_displacement_px=amp)
    else:
        raise KeyError(kind)
    return v


class NotApplicable(Exception):
    pass


def _replace_object_hook(scene: Scene, v: Variant) -> None:
    import mujoco

    o, m = scene.obj, scene.m
    if o.kind != "free":
        raise NotApplicable("replacement only for rigid objects")
    vis = [g for g in o.visual_geoms if m.geom_bodyid[g] == o.root_body] or list(o.visual_geoms)
    body = int(m.geom_bodyid[vis[0]])
    vis = [g for g in vis if m.geom_bodyid[g] == body]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in vis:
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        c = m.geom_pos[g] + R @ m.geom_aabb[g, :3]
        h = np.abs(R) @ m.geom_aabb[g, 3:]
        lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
    center, half = (lo + hi) / 2, (hi - lo) / 2
    keep, rest = vis[0], np.array([g for g in o.visual_geoms if g != vis[0]], dtype=int)
    xy_aspect = max(half[0], half[1]) / max(min(half[0], half[1]), 1e-4)
    if xy_aspect < 1.3:    # roughly round footprint -> box; elongated -> cylinder lying along x
        gtype, size, quat = mujoco.mjtGeom.mjGEOM_BOX, half * np.array([0.9, 0.9, 1.0]), np.array([1.0, 0, 0, 0])
    else:
        gtype = mujoco.mjtGeom.mjGEOM_CYLINDER
        ax = int(np.argmax(half))
        r = float(np.sort(half)[1])
        size = np.array([r, half[ax], 0.0])
        quat = {0: np.array([0.7071068, 0, 0.7071068, 0]), 1: np.array([0.7071068, 0.7071068, 0, 0]),
                2: np.array([1.0, 0, 0, 0])}[ax]

    def hook(s: Scene, t: int):
        s.save("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_dataid", "geom_matid", "geom_rgba", "geom_group")
        s.m.geom_type[keep] = gtype
        s.m.geom_size[keep] = size
        s.m.geom_pos[keep] = center
        s.m.geom_quat[keep] = quat
        s.m.geom_dataid[keep] = -1
        s.m.geom_matid[keep] = -1
        s.m.geom_rgba[keep] = (0.85, 0.12, 0.55, 1.0)
        if len(rest):
            s.m.geom_group[rest] = HIDDEN_GROUP
        s.mj.mj_kinematics(s.m, s.d)

    v.hooks.append(hook)
    v.info.update(replacement={"type": "box" if gtype == mujoco.mjtGeom.mjGEOM_BOX else "cylinder",
                               "half_extent_m": half.tolist(), "rgba": [0.85, 0.12, 0.55, 1.0]})


def _scale_object_hook(scene: Scene, v: Variant, scale: np.ndarray) -> None:
    """Uniform scale about the object's root-body origin: mesh vertices, primitive sizes,
    geom offsets and child-body offsets all scale by s_t."""
    import mujoco

    o, m = scene.obj, scene.m
    geoms = o.visual_geoms
    mesh_ids = sorted({int(m.geom_dataid[g]) for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH})
    other_users = [g for g in range(m.ngeom) if g not in set(o.geoms.tolist()) and
                   m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and int(m.geom_dataid[g]) in mesh_ids]
    if other_users:
        raise NotApplicable("object meshes are shared with other geoms")
    children = [b for b in o.bodies if b != o.root_body]
    v.info.update(scale_first=float(scale[0]), scale_last=float(scale[-1]), meshes=len(mesh_ids))

    def hook(s: Scene, t: int):
        s.save("mesh_vert", "geom_size", "geom_pos", "body_pos")
        st = float(scale[t])
        sv, sg, sp, sb = s._saved["mesh_vert"], s._saved["geom_size"], s._saved["geom_pos"], s._saved["body_pos"]
        for mid in mesh_ids:
            a, n = int(s.m.mesh_vertadr[mid]), int(s.m.mesh_vertnum[mid])
            s.m.mesh_vert[a:a + n] = sv[a:a + n] * st
            s.upload_mesh(mid)
        s.m.geom_size[geoms] = sg[geoms] * st
        s.m.geom_pos[geoms] = sp[geoms] * st
        if children:
            s.m.body_pos[children] = sb[children] * st
        s.mj.mj_kinematics(s.m, s.d)

    v.hooks.append(hook)


# ---------------------------------------------------------------- runtime edits
def apply_lighting(scene: Scene, p: dict, target: np.ndarray) -> None:
    """Per-shard (permanent) light edit; lights are re-aimed at ``target``."""
    m = scene.m
    tint = np.asarray(p["tint"], dtype=np.float64)
    m.light_diffuse[:] = np.clip(m.light_diffuse * p["diffuse"] * tint, 0, 1)
    m.light_specular[:] = np.clip(m.light_specular * p["diffuse"] * tint, 0, 1)
    m.light_ambient[:] = np.clip(m.light_ambient * p["ambient"] * tint, 0, 1)
    m.light_pos[:] = m.light_pos + np.asarray(p.get("shift", (0, 0, 0)))
    for i in range(m.nlight):
        d = target - m.light_pos[i]
        m.light_dir[i] = d / (np.linalg.norm(d) + 1e-9)
    hl = m.vis.headlight
    hl.diffuse[:] = np.clip(hl.diffuse * p["headlight"] * tint, 0, 1)
    hl.ambient[:] = np.clip(hl.ambient * p["headlight"] * tint, 0, 1)
    hl.specular[:] = np.clip(hl.specular * p["headlight"], 0, 1)


def apply_robot_appearance(scene: Scene, p: dict) -> dict:
    """Per-shard (permanent) repaint of materials used only by robot geoms."""
    m = scene.m
    geoms = scene.robot_visual
    mats = sorted({int(m.geom_matid[g]) for g in geoms if m.geom_matid[g] >= 0})
    users = {mid: {g for g in range(m.ngeom) if m.geom_matid[g] == mid} for mid in mats}
    robot_set = set(geoms.tolist()) | set(scene.robot_geoms.tolist())
    mats = [mid for mid in mats if users[mid] <= robot_set]
    rgb = np.asarray(p["rgb"], dtype=np.float64)
    nomat = [g for g in geoms if m.geom_matid[g] < 0]
    mode = p["mode"]
    for mid in mats:
        luma = float(m.mat_rgba[mid, :3] @ [0.299, 0.587, 0.114])
        if mode == "tint":
            m.mat_rgba[mid, :3] = np.clip(m.mat_rgba[mid, :3] * rgb, 0, 1)
        elif mode == "paint_light" and luma > 0.45:
            m.mat_rgba[mid, :3] = rgb
        elif mode == "paint_all":
            m.mat_rgba[mid, :3] = rgb
            m.mat_specular[mid] = p.get("specular", m.mat_specular[mid])
            m.mat_shininess[mid] = p.get("shininess", m.mat_shininess[mid])
            m.mat_reflectance[mid] = p.get("reflectance", m.mat_reflectance[mid])
    for g in nomat:
        luma = float(m.geom_rgba[g, :3] @ [0.299, 0.587, 0.114])
        if mode == "tint":
            m.geom_rgba[g, :3] = np.clip(m.geom_rgba[g, :3] * rgb, 0, 1)
        elif mode == "paint_all" or (mode == "paint_light" and luma > 0.45):
            m.geom_rgba[g, :3] = rgb
    return {"materials_changed": len(mats), "geoms_without_material": len(nomat)}


def physical_gt(scene: Scene, qpos: np.ndarray) -> dict:
    """Camera-independent ground truth without rendering: contact and object rest per frame."""
    contact, pos = [], []
    for q in qpos:
        scene.set_qpos(q)
        contact.append(scene.object_contact())
        pos.append(scene.object_pos())
    p = np.stack(pos)
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1)
    fwd = np.concatenate([sp, sp[-1:]])
    bwd = np.concatenate([sp[:1], sp])
    return {"contact": np.array(contact), "object_at_rest": np.maximum(fwd, bwd) < REST_SPEED_M, "object_pos_world": p}


# ---------------------------------------------------------------- texture choice
def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def texture_stats(cache: Path) -> dict[str, dict[str, list[float]]]:
    """Mean Lab colour of every RoboCasa generative texture (cached JSON)."""
    if cache.exists():
        return json.loads(cache.read_text())
    from PIL import Image

    root = robocasa_assets_dir() / "generative_textures"
    stats = {}
    for slot, sub in TEX_DIRS.items():
        stats[slot] = {}
        for f in sorted((root / sub).glob("*.png")):
            im = Image.open(f)
            im.draft("RGB", (64, 64))
            im = np.asarray(im.convert("RGB").resize((64, 64)))
            lab = _srgb_to_lab(im.reshape(-1, 3))
            stats[slot][f.name] = lab.mean(0).tolist() + lab.std(0).tolist()
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(stats))
    os.replace(tmp, cache)
    return stats


def pick_texture(stats: dict, slot: str, current: str, percentile: float) -> str:
    """Replacement texture whose colour distance from ``current`` sits at ``percentile``."""
    s = stats[slot]
    cur = s.get(Path(current).name) if current else None
    if cur is None:   # style textures outside the generative set: distance from the slot median
        cur = np.median(np.array(list(s.values())), axis=0).tolist()
    names = [n for n in s if not current or n != Path(current).name]
    dist = np.array([np.linalg.norm(np.subtract(s[n][:3], cur[:3])) + 0.25 * np.linalg.norm(np.subtract(s[n][3:], cur[3:]))
                     for n in names])
    order = np.argsort(dist)
    k = order[int(round(percentile * (len(order) - 1)))]
    return str(robocasa_assets_dir() / "generative_textures" / TEX_DIRS[slot] / names[k])


# ---------------------------------------------------------------- clutter
PALETTE = [(0.85, 0.2, 0.15), (0.95, 0.75, 0.1), (0.2, 0.55, 0.9), (0.25, 0.7, 0.3), (0.9, 0.45, 0.1),
           (0.6, 0.3, 0.75), (0.95, 0.95, 0.9), (0.15, 0.15, 0.18), (0.55, 0.35, 0.2), (0.3, 0.8, 0.8)]


def plan_clutter(scene: Scene, fg_union: np.ndarray, camera: str, count: int, seed: int,
                 traj_points: np.ndarray, min_clear_m: float = 0.12, ray_height_m: float = 0.6,
                 surfaces: tuple[str, ...] = ("counter",)) -> list[dict]:
    """Static primitive props on counter surfaces at the task object's height, visible in
    ``camera`` at frame 0, projected away from the dilated robot/object union mask, and at
    least ``min_clear_m`` (+ own radius) from every robot keypoint / object position of the
    trajectory, so they never touch nor occlude the interaction in that camera."""
    import mujoco

    m, d = scene.m, scene.d
    scene.set_qpos(scene.qpos_base[0])
    obj_p = d.xpos[scene.obj.centroid_body].copy()
    bn = _names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody)
    K, T = scene.camera_K(camera), scene.camera_T_C_W(camera)
    rng = np.random.default_rng(seed)
    H, W = fg_union.shape
    fg = P.dilate(fg_union, max(4, int(0.02 * W)))
    grid = [(x, y) for x in np.arange(-1.0, 1.0001, 0.04) for y in np.arange(-1.0, 1.0001, 0.04)]
    rng.shuffle(grid)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.array([-1], dtype=np.int32)
    ref_z = obj_p[2] if scene.obj.kind == "free" else None
    chosen: list[dict] = []
    down = np.array([0.0, 0.0, -1.0])

    excluded = set(scene.robot_bodies.tolist()) | set(scene.obj.bodies.tolist())
    cam_pos = -T[:3, :3].T @ T[:3, 3]

    def support_layers(p0: np.ndarray, layers: int):
        """Successive hits below ``p0`` on geoms that are neither robot nor task object."""
        p = p0.copy()
        for _ in range(layers):
            dist = mujoco.mj_ray(m, d, p, down, geomgroup, 1, -1, gid)
            if dist < 0 or gid[0] < 0:
                return
            b = int(m.geom_bodyid[gid[0]])
            if b not in excluded:
                yield float(p[2] - dist), bn[b]
            p = p + down * (dist + 0.02)

    def occluded(c: np.ndarray, radius: float) -> bool:
        ray = c - cam_pos
        n = float(np.linalg.norm(ray))
        dist = mujoco.mj_ray(m, d, cam_pos, ray / n, geomgroup, 1, -1, gid)
        return 0 <= dist < n - radius - 0.01

    def pass0():
        for gx, gy in grid:
            p0 = np.array([obj_p[0] + gx, obj_p[1] + gy, obj_p[2] + ray_height_m])
            dist = mujoco.mj_ray(m, d, p0, down, geomgroup, 1, -1, gid)
            if dist < 0 or gid[0] < 0:
                yield None
                continue
            name = bn[m.geom_bodyid[gid[0]]]
            yield (p0, p0[2] - dist, name) if any(s in name for s in surfaces) else None

    def pass1():
        rng2 = np.random.default_rng(seed + 1)
        wide = [(x, y) for x in np.arange(-1.6, 1.6001, 0.04) for y in np.arange(-1.6, 1.6001, 0.04)]
        rng2.shuffle(wide)
        for gx, gy in wide:
            p0 = np.array([obj_p[0] + gx, obj_p[1] + gy, obj_p[2] + ray_height_m + 0.4])
            hits = list(support_layers(p0, 7))
            if not hits:
                yield None
            for z, name in hits:
                yield p0, z, name

    def pass2():
        """Camera rays through free pixels onto upward-facing, unobstructed supports."""
        R_wc = T[:3, :3].T
        Kinv = np.linalg.inv(K)
        pix = [(u, v) for v in range(int(0.08 * H), int(0.92 * H), 6) for u in range(int(0.08 * W), int(0.92 * W), 6)
               if not fg1[v, u]]
        np.random.default_rng(seed + 2).shuffle(pix)
        for u, v in pix:
            ray = R_wc @ (Kinv @ np.array([u + 0.5, v + 0.5, 1.0]))
            ray /= np.linalg.norm(ray)
            dist = mujoco.mj_ray(m, d, cam_pos, ray, geomgroup, 1, -1, gid)
            if dist < 0 or gid[0] < 0 or int(m.geom_bodyid[gid[0]]) in excluded:
                yield None
                continue
            h = cam_pos + dist * ray
            up = mujoco.mj_ray(m, d, h + np.array([0, 0, 0.25]), down, geomgroup, 1, -1, gid)
            if up < 0 or abs((h[2] + 0.25 - up) - h[2]) > 0.01:
                yield None
                continue
            yield h, float(h[2]), bn[int(m.geom_bodyid[gid[0]])]

    # pass 0 is the original planner (shards already rendered with it stay reproducible);
    # later passes only top up shards that pass 0 left short
    fg1 = P.dilate(fg_union, max(3, int(0.01 * W)))
    passes = [(pass0, 0, (0.15, 0.05), min_clear_m, fg), (pass1, 1, (0.4, 0.3), 0.5 * min_clear_m, fg1),
              (pass2, 2, (1.5, 1.0), 0.5 * min_clear_m, fg1)]
    reject: dict[str, int] = {}
    plan_clutter.last_reject = reject
    for gen, pierce, (below, above), clear, fg in passes:
        for cand in gen():
            if len(chosen) >= count:
                break
            reject[f"p{pierce}_tried"] = reject.get(f"p{pierce}_tried", 0) + 1
            if cand is None:
                reject[f"p{pierce}_no_surface"] = reject.get(f"p{pierce}_no_surface", 0) + 1
                continue
            p0, z, name = cand
            why = ""
            if ref_z is not None and not (ref_z - below <= z <= ref_z + above):
                continue
            c = _clutter_prop(rng, len(chosen), p0, z, name)
            radius = c["radius"]
            pc = np.asarray(c["pos"])
            uv, zc = P.project(K, T, pc[None])
            u, v = uv[0]
            if len(traj_points) and np.min(np.linalg.norm(traj_points - pc, axis=1)) < clear + radius:
                why = "trajectory"
            elif any(np.linalg.norm(np.subtract(o["pos"], pc)) < o["radius"] + radius + 0.03 for o in chosen):
                why = "other_prop"
            elif zc[0] <= 0.05 or not (0.06 * W <= u <= 0.94 * W and 0.06 * H <= v <= 0.94 * H):
                why = "out_of_view"
            else:
                f = K[0, 0]
                r_px = int(np.ceil(1.3 * radius * f / zc[0])) + 2
                y0, y1, x0, x1 = max(0, int(v) - r_px), min(H, int(v) + r_px + 1), max(0, int(u) - r_px), min(W, int(u) + r_px + 1)
                if fg[y0:y1, x0:x1].any():
                    why = "foreground"
                elif pierce and occluded(pc, radius):
                    why = "occluded"
            if why:
                reject[f"p{pierce}_{why}"] = reject.get(f"p{pierce}_{why}", 0) + 1
                continue
            c["euler"] = [0.0, 0.0, float(rng.uniform(0, np.pi))]
            if pierce:
                c["planner_pass"] = pierce
            chosen.append(c)
    return chosen


def _clutter_prop(rng, k: int, p0: np.ndarray, z: float, name: str) -> dict:
    """Random primitive resting on the surface at height ``z`` (euler is drawn on acceptance)."""
    shape = ("box", "cylinder", "sphere", "capsule")[int(rng.integers(0, 4))]
    a = rng.uniform(0.025, 0.05)
    if shape == "box":
        size = [a, rng.uniform(0.02, 0.05), rng.uniform(0.03, 0.08)]
        hz = size[2]
    elif shape == "cylinder":
        size = [a * 0.8, rng.uniform(0.03, 0.07)]
        hz = size[1]
    elif shape == "sphere":
        size = [a]
        hz = a
    else:
        size = [a * 0.6, rng.uniform(0.02, 0.05)]
        hz = size[0] + size[1]
    radius = float(np.linalg.norm([max(size[:2]) if len(size) > 1 else a, hz]))
    return {"type": shape, "size": size, "pos": [float(p0[0]), float(p0[1]), float(z + hz + 1e-3)], "radius": radius,
            "rgba": list(PALETTE[k % len(PALETTE)]) + [1.0], "support": name}
