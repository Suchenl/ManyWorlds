#!/usr/bin/env python
"""ALOHA-AgileX gripper mapping audit: commanded g vs realized q vs geometric aperture.

Does NOT use aperture_mm = constant * g. Inner-pad gap is measured from URDF prismatic
FK + collision STL vertices in millimetres.

Modes:
  geometry  CPU mesh measurement + dataset dump (no GPU)
  sapien    Empty-v1 set_qpos vs drive+step + close-up RT frames (needs Vulkan GPU)
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.path.expandvars("${MANYWORLDS_HOME}/MODELS/Robotics"))
VIDEO = REPO / "projects/ManyWorlds"
JOINT = REPO / "projects/UniRobo-joint"
EMB = REPO / "thrid_party/benchmark/RoboTwin/assets/embodiments/aloha-agilex"
URDF_DIR = EMB / "urdf"
MESH_DIR = URDF_DIR / "aloha_maniskill_sim/meshes"
EPISODE = Path(
    os.path.expandvars("${MANYWORLDS_DATA}/"
    "RoboTwin2.0/unpacked/beat_block_hammer/aloha-agilex_clean_50/data/episode0.hdf5")
)
OUT_DEFAULT = VIDEO / "_validation_exps/20260922-gripper-mapping-audit"

# Canonical numbers from config.yml + URDF (also re-read at runtime).
GRIPPER_SCALE = (-0.01, 0.045)
URDF_LIMIT = (0.0, 0.04765)
ORIGIN7 = np.array([0.08457, 0.024493, -0.00010349], dtype=np.float64)
ORIGIN8 = np.array([0.08457, -0.024496, -0.00010354], dtype=np.float64)
AXIS7 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
AXIS8 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
MIMIC_MULT, MIMIC_OFF = 1.0, 0.0
G_SWEEP = [round(x, 1) for x in np.linspace(0.0, 1.0, 11)]


def commanded_raw(g: float) -> float:
    return float(GRIPPER_SCALE[0] + float(g) * (GRIPPER_SCALE[1] - GRIPPER_SCALE[0]))


def clamp_raw(raw: float) -> float:
    return float(np.clip(raw, URDF_LIMIT[0], URDF_LIMIT[1]))


def mimic_q(raw: float) -> float:
    return float(raw * MIMIC_MULT + MIMIC_OFF)


def measure_meshes(mesh7, mesh8, q7: float, q8: float) -> dict:
    """Inner gripping-surface gap along the close axis (+Y of fl_link6).

    Both fingers are prismatic on fl_link6. With rpy=0 the world-Y of a vertex is
    origin_y + axis_y * q + local_y. Projected inner gap = min(y_link7) - max(y_link8).
    Negative gap means the collision meshes occupy the same Y slab (self-intersection
    for these parallel jaws).
    """
    from scipy.spatial import cKDTree

    v7 = np.asarray(mesh7.vertices, dtype=np.float64) + (ORIGIN7 + AXIS7 * q7)
    v8 = np.asarray(mesh8.vertices, dtype=np.float64) + (ORIGIN8 + AXIS8 * q8)
    proj = float(v7[:, 1].min() - v8[:, 1].max())
    d1, _ = cKDTree(v8).query(v7, k=1)
    d2, _ = cKDTree(v7).query(v8, k=1)
    unsigned = float(min(d1.min(), d2.min()))
    origin_gap = float((ORIGIN7 + AXIS7 * q7)[1] - (ORIGIN8 + AXIS8 * q8)[1])
    return {
        "q7": float(q7),
        "q8": float(q8),
        "measured_aperture_mm": proj * 1000.0,
        "vertex_min_distance_mm": unsigned * 1000.0,
        "origin_gap_mm": origin_gap * 1000.0,
        "self_intersection": bool(proj < -1.0e-5),
        "invalid_geometry": bool(proj < -1.0e-5 or q7 < URDF_LIMIT[0] - 1e-9
                                 or q8 < URDF_LIMIT[0] - 1e-9
                                 or q7 > URDF_LIMIT[1] + 1e-9
                                 or q8 > URDF_LIMIT[1] + 1e-9),
    }


def load_finger_meshes():
    import trimesh
    m7 = trimesh.load(MESH_DIR / "link7.STL", force="mesh")
    m8 = trimesh.load(MESH_DIR / "link8.STL", force="mesh")
    return m7, m8


def method3_dataset(ep: Path) -> dict:
    import h5py
    with h5py.File(ep, "r") as h:
        vec = np.asarray(h["joint_action/vector"], np.float64)
        left_cmd = np.asarray(h["joint_action/left_gripper"], np.float64)
        right_cmd = np.asarray(h["joint_action/right_gripper"], np.float64)
        left_ee = np.asarray(h["endpose/left_gripper"], np.float64)
        right_ee = np.asarray(h["endpose/right_gripper"], np.float64)
        keys = []

        def walk(name, obj):
            if hasattr(obj, "shape"):
                keys.append(name)
        h.visititems(walk)
    realized_keys = [k for k in keys if "qpos" in k.lower() or "realized" in k.lower()]
    return {
        "episode": str(ep),
        "n_frames": int(vec.shape[0]),
        "vector_shape": list(vec.shape),
        "g0_vector_col6": {
            "min": float(vec[:, 6].min()), "max": float(vec[:, 6].max()),
            "first": float(vec[0, 6]), "last": float(vec[-1, 6]),
        },
        "g1_vector_col13": {
            "min": float(vec[:, 13].min()), "max": float(vec[:, 13].max()),
            "first": float(vec[0, 13]), "last": float(vec[-1, 13]),
        },
        "left_gripper_equals_vector_col6": bool(np.allclose(left_cmd, vec[:, 6])),
        "right_gripper_equals_vector_col13": bool(np.allclose(right_cmd, vec[:, 13])),
        "endpose_left_equals_commanded": bool(np.allclose(left_ee, left_cmd)),
        "endpose_right_equals_commanded": bool(np.allclose(right_ee, right_cmd)),
        "hdf5_has_realized_gripper_qpos": bool(realized_keys),
        "realized_like_keys": realized_keys,
        "note": (
            "RoboTwin dumps get_left_gripper_val() which is the commanded normalized "
            "scalar, not PhysX qpos of fl_joint7. This episode has no realized raw "
            "gripper joint state."
        ),
    }


def run_geometry(out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml

    out.mkdir(parents=True, exist_ok=True)
    (out / "media").mkdir(exist_ok=True)
    cfg = yaml.safe_load((EMB / "config.yml").read_text())
    m7, m8 = load_finger_meshes()
    g_star_zero_raw = (0.0 - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])

    rows = []
    for g in G_SWEEP:
        raw = commanded_raw(g)
        q_u = raw
        q_c = clamp_raw(raw)
        mu = measure_meshes(m7, m8, q_u, mimic_q(q_u))
        mc = measure_meshes(m7, m8, q_c, mimic_q(q_c))
        rows.append({
            "g_norm": g,
            "base_joint_raw_commanded": raw,
            "base_joint_raw_clamped": q_c,
            "mimic_qpos_commanded": {"fl_joint8": mimic_q(q_u)},
            "mimic_qpos_clamped": {"fl_joint8": mimic_q(q_c)},
            "unclamped": mu,
            "clamped_to_urdf_limits": mc,
            "joint_limits": {
                "fl_joint7": {"lower": URDF_LIMIT[0], "upper": URDF_LIMIT[1], "axis": [0, 1, 0]},
                "fl_joint8": {"lower": URDF_LIMIT[0], "upper": URDF_LIMIT[1], "axis": [0, -1, 0]},
            },
            "measured_aperture_mm": mc["measured_aperture_mm"],
            "self_intersection": mu["self_intersection"],
            "invalid_geometry": mu["invalid_geometry"],
        })

    g_arr = np.array([r["g_norm"] for r in rows], dtype=np.float64)
    ap_u = np.array([r["unclamped"]["measured_aperture_mm"] for r in rows])
    ap_c = np.array([r["clamped_to_urdf_limits"]["measured_aperture_mm"] for r in rows])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(g_arr, ap_u, "o--", color="#c0392b", label="Method 1 unclamped set_qpos (current bug)")
    ax.plot(g_arr, ap_c, "s-", color="#1f6aa5", label="clamped to URDF [0, 0.04765] m")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axvline(g_star_zero_raw, color="0.5", ls=":", lw=0.8,
               label=f"commanded raw=0 at g={g_star_zero_raw:.3f}")
    ax.set_xlabel("normalized gripper g  (dataset joint_action scalar)")
    ax.set_ylabel("measured inner-pad aperture (mm)")
    ax.set_title("ALOHA-AgileX: g → geometry, not 110 mm × g")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    curve = out / "media/g_to_aperture_mm.png"
    fig.savefig(curve, dpi=140)
    plt.close(fig)

    method3 = method3_dataset(EPISODE)
    calib = {
        "embodiment": "aloha-agilex",
        "urdf": str(URDF_DIR / "arx5_description_isaac.urdf"),
        "config_yml": str(EMB / "config.yml"),
        "gripper_scale": list(GRIPPER_SCALE),
        "gripper_name": cfg.get("gripper_name"),
        "urdf_limits_m": {"fl_joint7": list(URDF_LIMIT), "fl_joint8": list(URDF_LIMIT)},
        "urdf_has_mimic_tag": False,
        "config_mimic": {"joint": "fl_joint8", "multiplier": MIMIC_MULT, "offset": MIMIC_OFF},
        "formula_commanded_raw": "raw = scale[0] + g * (scale[1] - scale[0])",
        "formula_mimic": "q_mimic = raw * multiplier + offset",
        "formula_aperture_mm": (
            "measured_aperture_mm = 1000 * (min_y(collision fl_link7) - max_y(collision fl_link8)); "
            "for legal q>=0 this equals ~2000 * q_base_m because pads already touch at q=0"
        ),
        "do_not_use": "aperture_mm = 110 * g   or   0.4 = 44 mm",
        "g_where_commanded_raw_hits_urdf_lower": g_star_zero_raw,
        "g_to_aperture_after_clamp": [
            {"g_norm": r["g_norm"],
             "base_joint_raw": r["base_joint_raw_clamped"],
             "all_mimic_qpos": r["mimic_qpos_clamped"],
             "measured_aperture_mm": r["clamped_to_urdf_limits"]["measured_aperture_mm"],
             "self_intersection": r["clamped_to_urdf_limits"]["self_intersection"],
             "invalid_geometry": r["clamped_to_urdf_limits"]["invalid_geometry"],
             "relevant_joint_limits": r["joint_limits"]}
            for r in rows
        ],
        "g_to_aperture_unclamped_set_qpos": [
            {"g_norm": r["g_norm"],
             "base_joint_raw": r["base_joint_raw_commanded"],
             "all_mimic_qpos": r["mimic_qpos_commanded"],
             "measured_aperture_mm": r["unclamped"]["measured_aperture_mm"],
             "self_intersection": r["unclamped"]["self_intersection"],
             "invalid_geometry": r["unclamped"]["invalid_geometry"],
             "relevant_joint_limits": r["joint_limits"]}
            for r in rows
        ],
        "suggested_physical_bins_mm": [
            {"label": "small", "aperture_mm": 20.0, "q_m": 0.010,
             "g_norm": (0.010 - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])},
            {"label": "medium-small", "aperture_mm": 40.0, "q_m": 0.020,
             "g_norm": (0.020 - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])},
            {"label": "medium-large", "aperture_mm": 60.0, "q_m": 0.030,
             "g_norm": (0.030 - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])},
            {"label": "large", "aperture_mm": 80.0, "q_m": 0.040,
             "g_norm": (0.040 - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])},
        ],
        "method3_dataset": method3,
        "curve_png": str(curve.relative_to(out)),
        "rows_detail": rows,
    }
    calib_path = out / "gripper_aperture_calibration.json"
    calib_path.write_text(json.dumps(calib, indent=2) + "\n")
    print("[audit] wrote", calib_path)
    print("[audit] curve", curve)
    for r in rows:
        u, c = r["unclamped"], r["clamped_to_urdf_limits"]
        print(f"  g={r['g_norm']:.1f} raw={r['base_joint_raw_commanded']:+.5f}  "
              f"unclamp {u['measured_aperture_mm']:+7.2f} mm x={u['self_intersection']}  "
              f"clamp {c['measured_aperture_mm']:+7.2f} mm")
    return calib


def _qlimits_table(target) -> dict:
    from unirobo.render.sapien_articulation import to_numpy
    lims = to_numpy(target.get_qlimits()).reshape(-1, 2)
    names = [j.get_name() for j in target.get_active_joints()]
    out = {}
    for n, (lo, hi) in zip(names, lims):
        if n in ("fl_joint7", "fl_joint8", "fr_joint7", "fr_joint8"):
            out[n] = {"lower": float(lo), "upper": float(hi)}
    return out


def clip_qpos_to_limits(target, q: np.ndarray) -> np.ndarray:
    from unirobo.render.sapien_articulation import to_numpy
    q = np.asarray(q, np.float32).copy()
    lims = to_numpy(target.get_qlimits()).reshape(-1, 2)
    for i in range(min(len(q), len(lims))):
        lo, hi = float(lims[i, 0]), float(lims[i, 1])
        if np.isfinite(lo):
            q[i] = max(float(q[i]), lo)
        if np.isfinite(hi):
            q[i] = min(float(q[i]), hi)
    return q


def _named_q(target, q, names) -> dict:
    from unirobo.render.sapien_articulation import to_numpy
    q = np.asarray(to_numpy(q), dtype=np.float64).reshape(-1)
    name2idx = {j.get_name(): i for i, j in enumerate(target.get_active_joints())}
    return {n: float(q[name2idx[n]]) for n in names if n in name2idx}


def _set_named(target, q, updates: dict) -> np.ndarray:
    from unirobo.render.sapien_articulation import to_numpy
    q = np.asarray(to_numpy(q), dtype=np.float32).copy()
    name2idx = {j.get_name(): i for i, j in enumerate(target.get_active_joints())}
    for n, v in updates.items():
        q[name2idx[n]] = float(v)
    return q


def _measure_from_poses(target, mesh7, mesh8) -> dict:
    """Use live SAPIEN link poses to place the same collision STLs."""
    from scipy.spatial import cKDTree
    from unirobo.render.sapien_articulation import to_numpy

    pose = {}
    for link in target.get_links():
        name = link.get_name() if hasattr(link, "get_name") else link.name
        if name in ("fl_link6", "fl_link7", "fl_link8"):
            T = to_numpy(link.pose.to_transformation_matrix())
            pose[name] = T[0] if T.ndim == 3 else T
    if len(pose) < 3:
        return {"error": f"missing links {sorted(pose)}"}

    def world_verts(mesh, T):
        v = np.asarray(mesh.vertices, dtype=np.float64)
        h = np.concatenate([v, np.ones((len(v), 1))], axis=1)
        return (h @ T.T)[:, :3]

    v7 = world_verts(mesh7, pose["fl_link7"])
    v8 = world_verts(mesh8, pose["fl_link8"])
    R6 = pose["fl_link6"][:3, :3]
    p6 = pose["fl_link6"][:3, 3]
    axis = R6 @ np.array([0.0, 1.0, 0.0])
    proj7 = (v7 - p6) @ axis
    proj8 = (v8 - p6) @ axis
    gap = float(proj7.min() - proj8.max())
    d1, _ = cKDTree(v8).query(v7, k=1)
    d2, _ = cKDTree(v7).query(v8, k=1)
    return {
        "measured_aperture_mm": gap * 1000.0,
        "vertex_min_distance_mm": float(min(d1.min(), d2.min())) * 1000.0,
        "self_intersection": bool(gap < -1.0e-5),
    }


def _make_cams(scene, target, W, H, spp, E0, K):
    """One finger close-up (fit_view) + the episode head camera (known-good framing)."""
    from mani_skill.sensors.camera import Camera, CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.structs.pose import Pose as MSPose
    from unirobo.data.robotwin_assets import CV2SAPIEN
    from unirobo.render import sapien_rt
    from unirobo.render.sapien_articulation import fit_view, visual_vertices

    finger_keep = {"fl_link6", "fl_link7", "fl_link8"}
    V = visual_vertices(target, finger_keep)
    if V is None or len(V) < 8:
        V = visual_vertices(target)
    center = 0.5 * (V.max(0) + V.min(0))
    fov = 0.70
    aspect = W / float(H)
    eye, tgt = fit_view(V, center, dir_unit=np.array([0.35, 0.75, 0.55]), fov_rad=fov,
                        margin=1.15, aspect=aspect)
    close = Camera(CameraConfig(
        uid="grip_closeup", pose=sapien_utils.look_at(eye.tolist(), tgt.tolist()),
        width=W, height=H, fov=float(fov), near=0.01, far=10.0, shader_pack="rt",
        shader_config=sapien_rt.rt_shader_config(spp=spp),
    ), scene)

    Rwc = E0[:3, :3].T
    cam2world = np.eye(4)
    cam2world[:3, :3] = Rwc @ CV2SAPIEN
    cam2world[:3, 3] = -Rwc @ E0[:3, 3]
    fovy = 2.0 * np.arctan(H / (2.0 * K[1, 1]))
    m = cam2world[:3, :3]
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        quat = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        if i == 0:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            quat = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
        elif i == 1:
            s = np.sqrt(1.0 - m[0, 0] + m[1, 1] - m[2, 2]) * 2
            quat = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
        else:
            s = np.sqrt(1.0 - m[0, 0] - m[1, 1] + m[2, 2]) * 2
            quat = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    head = Camera(CameraConfig(
        uid="grip_head", pose=MSPose.create_from_pq(p=cam2world[:3, 3], q=quat),
        width=W, height=H, fov=float(fovy), near=0.01, far=100.0, shader_pack="rt",
        shader_config=sapien_rt.rt_shader_config(spp=spp),
    ), scene)
    return close, head


def run_sapien(out: Path, no_oidn: bool, rt_spp: int, drive_steps: int) -> dict:
    for p in (JOINT / "src", REPO / "thrid_party/simulator/ManiSkill", VIDEO / "src"):
        sys.path.insert(0, str(p))

    import gymnasium as gym
    import h5py
    import sapien
    import yaml
    import mani_skill  # noqa: F401
    from PIL import Image
    from mani_skill.envs.sapien_env import BaseEnv
    from unirobo.data.robotwin_assets import actions_to_qpos, arm_joint_names
    from unirobo.domain.embodiment.spec import load_embodiment
    from unirobo.render import sapien_rt
    from unirobo.render.sapien_articulation import hide_links, to_numpy
    from unirobo.render.urdf_visuals import arm_subtree_links, fix_rb_order_sapien
    from manyworlds.video_prior.proxy import uint8_image

    mesh7, mesh8 = load_finger_meshes()
    media = out / "media" / "closeups"
    media.mkdir(parents=True, exist_ok=True)

    spec = load_embodiment(EMB)
    cfg_path = EMB / "config.yml"
    urdf = URDF_DIR / "arx5_description_isaac.urdf"
    sapien_rt.configure_ray_tracing(spp=rt_spp)
    env = gym.make("Empty-v1", obs_mode="none", reward_mode="none", enable_shadow=True,
                   robot_uids="panda", render_mode="rgb_array", sim_backend="cpu")
    env.reset(seed=0)
    base: BaseEnv = env.unwrapped
    scene = base.scene
    sapien_rt.apply_robotwin_light_rig(scene)
    base.agent.robot.set_pose(sapien.Pose([100, 100, 100]))
    loader = scene.create_urdf_loader()
    loader.name = "aloha_audit"
    target = loader.load(str(urdf))
    p7 = np.asarray((spec.robot_pose or [[0, 0, 0, 1, 0, 0, 0]])[0], float)
    target.set_pose(sapien.Pose(p=p7[:3].tolist(), q=p7[3:7].tolist()))
    print("[audit] COLLADA fix", fix_rb_order_sapien(target))
    keep = arm_subtree_links(urdf, arm_joint_names(cfg_path))
    hide_links(target, keep)

    sapien_limits = _qlimits_table(target)
    print("[audit] sapien gripper limits", sapien_limits)

    with h5py.File(EPISODE, "r") as h:
        actions = np.asarray(h["joint_action/vector"], np.float32)
        gcam = h["observation/head_camera"]
        K0 = np.asarray(gcam["intrinsic_cv"][0], np.float64)
        E0 = np.asarray(gcam["extrinsic_cv"][0], np.float64)
    freeze_idx = 80 if actions.shape[0] > 80 else 0
    dof = len(target.get_active_joints())
    n_map = max(len(yaml.safe_load(cfg_path.read_text()).get("arm_joints_name") or []), 1)
    q_ep = actions_to_qpos(target, cfg_path, actions[freeze_idx:freeze_idx + 1], dof, n_map)[0]
    q_arm = np.asarray(q_ep[0] if isinstance(q_ep, list) else q_ep, np.float32)
    if n_map > 1 and isinstance(q_ep, list) and len(q_ep) > 1:
        q_arm = np.asarray(sum(q_ep), np.float32)

    grip_names = ("fl_joint7", "fl_joint8", "fr_joint7", "fr_joint8")
    W, H = 640, 480
    native_h, native_w = int(round(2 * K0[1, 2])), int(round(2 * K0[0, 2]))
    sy, sx = H / native_h, W / native_w
    K = K0.copy()
    K[0, 0] *= sx; K[1, 1] *= sy; K[0, 2] *= sx; K[1, 2] *= sy

    target.set_qpos(q_arm)
    scene.update_render()
    close_cam, head_cam = _make_cams(scene, target, W, H, rt_spp, E0, K)

    def _grab(cam):
        cam.capture()
        obs = cam.get_obs(rgb=True, depth=False, position=False, segmentation=True)
        rgb = to_numpy(obs["rgb"])
        return (rgb[0] if rgb.ndim == 4 else rgb)[..., :3].astype(np.uint8)

    def render_named(tag: str, q):
        target.set_qpos(np.asarray(q, np.float32))
        scene.update_render()
        paths = {}
        for suffix, cam in (("close", close_cam), ("head", head_cam)):
            rgb = _grab(cam)
            path = media / f"{tag}_{suffix}.png"
            uint8_image(rgb.astype(np.float32) / 255.0).save(path)
            print("[audit] frame", path, "mean", float(rgb.mean()))
            paths[suffix] = str(path.relative_to(out))
        return paths

    method1 = []
    for g in G_SWEEP:
        raw = commanded_raw(g)
        q_u = _set_named(target, q_arm, {
            "fl_joint7": raw, "fl_joint8": mimic_q(raw),
            "fr_joint7": raw, "fr_joint8": mimic_q(raw),
        })
        target.set_qpos(q_u)
        scene.update_render()
        realized = _named_q(target, target.get_qpos(), grip_names)
        geom = _measure_from_poses(target, mesh7, mesh8)
        rec = {
            "method": "set_qpos_unclamped",
            "g_norm": g,
            "commanded_raw": raw,
            "qpos_written": _named_q(target, q_u, ["fl_joint7", "fl_joint8"]),
            "sapien_qpos_after_set": realized,
            "geometry": geom,
        }
        method1.append(rec)
        tag = f"m1_unclamped_g{str(g).replace('.', '')}"
        if g in (0.0, 0.4, 1.0) or geom.get("self_intersection"):
            rec["closeup"] = render_named(tag, q_u)

    method1_fix = []
    for g in (0.0, 0.4, 1.0):
        raw = clamp_raw(commanded_raw(g))
        q_c = _set_named(target, q_arm, {
            "fl_joint7": raw, "fl_joint8": mimic_q(raw),
            "fr_joint7": raw, "fr_joint8": mimic_q(raw),
        })
        q_c = clip_qpos_to_limits(target, q_c)
        target.set_qpos(q_c)
        scene.update_render()
        geom = _measure_from_poses(target, mesh7, mesh8)
        rec = {
            "method": "set_qpos_clamped_urdf",
            "g_norm": g,
            "commanded_raw_before_clamp": commanded_raw(g),
            "q_after_clamp": raw,
            "sapien_qpos_after_set": _named_q(target, target.get_qpos(), grip_names),
            "geometry": geom,
            "closeup": render_named(f"m1_clamped_g{str(g).replace('.', '')}", q_c),
        }
        method1_fix.append(rec)

    # Method 2: native-style drive target + physics steps (no direct_q_qdot_replay).
    method2 = []
    name2joint = {j.get_name(): j for j in target.get_active_joints()}
    for g in (0.0, 0.4, 1.0):
        raw = commanded_raw(g)
        q0 = clip_qpos_to_limits(target, _set_named(target, q_arm, {
            "fl_joint7": 0.02, "fl_joint8": 0.02, "fr_joint7": 0.02, "fr_joint8": 0.02,
        }))
        target.set_qpos(q0)
        target.set_qvel(np.zeros_like(q0))
        for n in grip_names:
            j = name2joint[n]
            try:
                j.set_drive_property(stiffness=1000.0, damping=200.0)
            except Exception:
                try:
                    j.set_drive_properties(stiffness=1000.0, damping=200.0)
                except Exception as exc:
                    print("[audit] drive_property skip", n, exc)
            j.set_drive_target(raw * (MIMIC_MULT if n.endswith("8") else 1.0) + (
                MIMIC_OFF if n.endswith("8") else 0.0))
        step_err = None
        for _ in range(drive_steps):
            try:
                qf = target.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
                target.set_qf(qf)
            except Exception:
                pass
            try:
                if hasattr(scene, "step"):
                    scene.step()
                elif hasattr(scene, "px"):
                    scene.px.step()
                else:
                    env.step(None)
            except Exception as exc:
                step_err = f"{type(exc).__name__}: {exc}"
                break
        scene.update_render()
        geom = _measure_from_poses(target, mesh7, mesh8)
        rec = {
            "method": "drive_target_then_step",
            "g_norm": g,
            "commanded_raw": raw,
            "drive_steps": drive_steps,
            "step_error": step_err,
            "sapien_qpos_after_step": _named_q(target, target.get_qpos(), grip_names),
            "geometry": geom,
            "closeup": render_named(f"m2_drive_g{str(g).replace('.', '')}", target.get_qpos()),
        }
        method2.append(rec)
        print("[audit] method2", g, rec["sapien_qpos_after_step"], geom)

    report = {
        "hardware_note": "Empty-v1 sapien_rt close-ups",
        "freeze_arm_frame": int(freeze_idx),
        "sapien_joint_limits": sapien_limits,
        "method1_set_qpos_unclamped": method1,
        "method1_set_qpos_clamped": method1_fix,
        "method2_drive_then_step": method2,
        "rt_spp": rt_spp,
        "no_oidn": no_oidn,
    }
    path = out / "sapien_methods.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("[audit] wrote", path)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--mode", choices=("geometry", "sapien", "both"), default="geometry")
    ap.add_argument("--no-oidn", action="store_true")
    ap.add_argument("--rt-spp", type=int, default=16)
    ap.add_argument("--drive-steps", type=int, default=120)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("geometry", "both"):
        run_geometry(out)
    if args.mode in ("sapien", "both"):
        run_sapien(out, args.no_oidn, args.rt_spp, args.drive_steps)


if __name__ == "__main__":
    main()
