#!/usr/bin/env python
"""Dump RoboTwin robot-only RGBA by replaying a real episode through sapien_rt.

Reuses UniRobo-joint production staging (same path as verify_vs_dataset.py):
Empty-v1 + URDF loader + joint_action mapping + RT shader + robot_mask.
Does not rewrite a renderer. Scene props are never loaded (Empty-v1), so the
foreground is robot links only.
"""
from __future__ import annotations
import os

import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(os.path.expandvars("${MANYWORLDS_HOME}/MODELS/Robotics"))
VIDEO = REPO / "projects/ManyWorlds"
JOINT = REPO / "projects/UniRobo-joint"
for p in (JOINT / "src", REPO / "thrid_party/simulator/ManiSkill", VIDEO / "src"):
    sys.path.insert(0, str(p))

from unirobo.data.robotwin_assets import (  # noqa: E402
    CV2SAPIEN, DUALARM_DIS, EMBODIMENT_ROOT as EMB,
    actions_to_qpos, arm_joint_names, dualarm_base_poses,
)
from unirobo.domain.embodiment.spec import load_embodiment  # noqa: E402
from unirobo.render import sapien_rt  # noqa: E402
from unirobo.render.sapien_articulation import hide_links, link_id_sets, to_numpy  # noqa: E402
from unirobo.render.urdf_visuals import arm_subtree_links, fix_rb_order_sapien  # noqa: E402
from manyworlds.video_prior.proxy import alpha_composite, uint8_image  # noqa: E402

ASSET = {"ur5": "ur5-wsg", "arx-x5": "ARX-X5", "franka": "franka-panda",
         "piper": "piper", "aloha-agilex": "aloha-agilex"}
EPISODE = (
    Path(os.path.expandvars("${MANYWORLDS_DATA}/"
         "RoboTwin2.0/unpacked/beat_block_hammer/aloha-agilex_clean_50/data/episode0.hdf5"))
)
BG_URL = "https://commons.wikimedia.org/wiki/File:Chemistry-lab.JPG"
BG_FILE = "chemistry_lab_cc0.jpg"


def _decode_jpeg_rgb(entry) -> np.ndarray:
    """Decode a RoboTwin HDF5 jpeg blob (``|S`` / bytes) to RGB uint8."""
    if isinstance(entry, (bytes, bytearray, np.bytes_)):
        raw = bytes(entry)
    elif isinstance(entry, np.ndarray) and entry.dtype.kind in "SU":
        raw = bytes(entry)
    else:
        raw = bytes(np.asarray(entry))
    import cv2
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("failed to decode observation jpeg")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _mat2quat(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, np.float64)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    if i == 0:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 - m[0, 0] + m[1, 1] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 - m[0, 0] - m[1, 1] + m[2, 2]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(VIDEO / "outputs/g2_zero_train/proxies"))
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--rt-spp", type=int, default=32)
    ap.add_argument("--episode", default=str(EPISODE))
    ap.add_argument(
        "--gripper-norm-floor",
        type=float,
        default=None,
        help="Clamp each gripper scalar in joint_action/vector to at least this "
             "normalized [0,1] value so jaws never fully close. None = replay as recorded.",
    )
    ap.add_argument(
        "--left-gripper-aperture-mm",
        type=float,
        default=None,
        help="Set the LEFT gripper command so inner-pad gap is this many millimetres "
             "(Part A calibration: a_mm ≈ 2000 * clip(raw,0,0.04765)). Right gripper unchanged.",
    )
    ap.add_argument("--no-oidn", action="store_true", help="Skip OIDN (needed on GPUs without CUDA OIDN).")
    ap.add_argument(
        "--bg-from-obs0",
        action="store_true",
        help="World-model mode: freeze current observation I_t as the static "
             "background, P = A*R + (1-A)*I_t. No future RGB/object pose.",
    )
    ap.add_argument(
        "--dump-gt",
        action="store_true",
        help="Decode sampled head_camera RGB from the same HDF5 (contact GT only).",
    )
    ap.add_argument(
        "--right-arm-j0-offset",
        type=float,
        default=0.0,
        help="Add this many radians to every right-arm j0 command (miss/"
             "no-contact counterfactual). 0 = replay recorded action.",
    )
    args = ap.parse_args()

    import h5py, sapien, yaml
    import gymnasium as gym
    import mani_skill  # noqa: F401
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.sensors.camera import Camera, CameraConfig
    from mani_skill.utils.structs.pose import Pose as MSPose

    ep = Path(args.episode)
    obs0_rgb = None
    gt_rgb = None
    miss_stats = None
    with h5py.File(ep, "r") as h:
        n = int(h["joint_action/vector"].shape[0])
        idxs = np.linspace(0, n - 1, args.num_frames, dtype=int)
        actions = np.asarray(h["joint_action/vector"][idxs], np.float32)
        grip_floor_stats = None
        cfg_for_grip = yaml.safe_load((EMB / ASSET["aloha-agilex"] / "config.yml").read_text())
        arm_names = cfg_for_grip.get("arm_joints_name") or []
        cur, cols = 0, []
        for names in arm_names:
            cur += len(names)
            if cur < actions.shape[1]:
                cols.append(cur)
                cur += 1
        if args.gripper_norm_floor is not None:
            floor = float(args.gripper_norm_floor)
            if not 0.0 <= floor <= 1.0:
                raise ValueError(f"--gripper-norm-floor must be in [0,1], got {floor}")
            before = {f"g{i}": [float(actions[:, c].min()), float(actions[:, c].max())] for i, c in enumerate(cols)}
            for c in cols:
                actions[:, c] = np.maximum(actions[:, c], floor)
            after = {f"g{i}": [float(actions[:, c].min()), float(actions[:, c].max())] for i, c in enumerate(cols)}
            grip_floor_stats = {"floor": floor, "columns": cols, "before": before, "after": after}
            print("[g2] gripper_norm_floor", json.dumps(grip_floor_stats))
        if args.left_gripper_aperture_mm is not None:
            mm = float(args.left_gripper_aperture_mm)
            if mm < 0 or mm > 90.0 + 1e-6:
                raise ValueError(f"--left-gripper-aperture-mm must be in [0, 90], got {mm}")
            scale = tuple(float(x) for x in (cfg_for_grip.get("gripper_scale") or [-0.01, 0.045]))
            q_m = mm / 2000.0
            g_set = float(np.clip((q_m - scale[0]) / (scale[1] - scale[0]), 0.0, 1.0))
            if not cols:
                raise RuntimeError("no gripper columns in joint_action/vector")
            left_col = cols[0]
            before = [float(actions[:, left_col].min()), float(actions[:, left_col].max())]
            actions[:, left_col] = g_set
            grip_floor_stats = {
                "left_gripper_aperture_mm": mm,
                "q_m": q_m,
                "g_norm": g_set,
                "column": left_col,
                "scale": list(scale),
                "before": before,
                "after": [float(actions[:, left_col].min()), float(actions[:, left_col].max())],
                "calibration": "a_mm ≈ 2000 * clip(scale[0] + g*(scale[1]-scale[0]), 0, 0.04765)",
            }
            print("[g2] left_gripper_aperture_mm", json.dumps(grip_floor_stats))
        miss_stats = None
        if abs(float(args.right_arm_j0_offset)) > 1e-12:
            # vector = [left6, left_g, right6, right_g]
            col = 7
            if actions.shape[1] <= col:
                raise RuntimeError("joint_action/vector has no right-arm j0")
            before = [float(actions[:, col].min()), float(actions[:, col].max())]
            actions[:, col] = actions[:, col] + float(args.right_arm_j0_offset)
            miss_stats = {
                "right_arm_j0_offset_rad": float(args.right_arm_j0_offset),
                "column": col,
                "before": before,
                "after": [float(actions[:, col].min()), float(actions[:, col].max())],
                "note": "counterfactual miss: same episode I_t, perturbed candidate action",
            }
            print("[g2] right_arm_j0_offset", json.dumps(miss_stats))
        g = h["observation/head_camera"]
        K0 = np.asarray(g["intrinsic_cv"][0], np.float64)
        E0 = np.asarray(g["extrinsic_cv"][0], np.float64)
        obs0_rgb = _decode_jpeg_rgb(g["rgb"][0]) if args.bg_from_obs0 else None
        gt_rgb = None
        if args.dump_gt:
            gt_rgb = [_decode_jpeg_rgb(g["rgb"][int(i)]) for i in idxs]

    native_h, native_w = int(round(2 * K0[1, 2])), int(round(2 * K0[0, 2]))
    sy, sx = args.height / native_h, args.width / native_w
    K = K0.copy()
    K[0, 0] *= sx; K[1, 1] *= sy; K[0, 2] *= sx; K[1, 2] *= sy
    H, W = args.height, args.width

    sapien_rt.configure_ray_tracing(spp=args.rt_spp)
    env = gym.make("Empty-v1", obs_mode="none", reward_mode="none", enable_shadow=True,
                   robot_uids="panda", render_mode="rgb_array", sim_backend="cpu")
    env.reset(seed=0)
    base: BaseEnv = env.unwrapped
    scene = base.scene
    sapien_rt.apply_robotwin_light_rig(scene)
    base.agent.robot.set_pose(sapien.Pose([100, 100, 100]))

    name = "aloha-agilex"
    asset = ASSET[name]
    cfg_path = EMB / asset / "config.yml"
    urdf = (EMB / asset / yaml.safe_load(cfg_path.read_text())["urdf_path"]).resolve()
    spec = load_embodiment(EMB / asset)
    loader = scene.create_urdf_loader()
    loader.name = "target"
    targets = [loader.load(str(urdf))]
    p7 = np.asarray((spec.robot_pose or [[0, 0, 0, 1, 0, 0, 0]])[0], float)
    targets[0].set_pose(sapien.Pose(p=p7[:3].tolist(), q=p7[3:7].tolist()))
    if asset in DUALARM_DIS:
        left7, right7 = dualarm_base_poses(spec, DUALARM_DIS[asset])
        targets[0].set_pose(sapien.Pose(p=left7[:3].tolist(), q=left7[3:7].tolist()))
        loader_r = scene.create_urdf_loader(); loader_r.name = "target_r"
        tr = loader_r.load(str(urdf))
        tr.set_pose(sapien.Pose(p=right7[:3].tolist(), q=right7[3:7].tolist()))
        targets.append(tr)
    print("[g2] COLLADA fix", sum(fix_rb_order_sapien(t) for t in targets))
    keep = arm_subtree_links(urdf, arm_joint_names(cfg_path))
    print("[g2] arms-only hide", sum(hide_links(t, keep) for t in targets), "keep", len(keep))
    robot_ids = {i for t in targets for ids in link_id_sets(t, keep) for i in ids}

    Rwc = E0[:3, :3].T
    cam2world = np.eye(4)
    cam2world[:3, :3] = Rwc @ CV2SAPIEN
    cam2world[:3, 3] = -Rwc @ E0[:3, 3]
    fovy = 2.0 * np.arctan(H / (2.0 * K[1, 1]))
    cam = Camera(CameraConfig(
        uid="g2cam", pose=MSPose.create_from_pq(p=cam2world[:3, 3], q=_mat2quat(cam2world[:3, :3])),
        width=W, height=H, fov=float(fovy), near=0.01, far=100.0, shader_pack="rt",
        shader_config=sapien_rt.rt_shader_config(spp=args.rt_spp),
    ), scene)
    den = None
    oidn_note = "disabled"
    if not args.no_oidn:
        try:
            den = sapien_rt.make_denoiser()
            oidn_note = "on" if den is not None else "unavailable"
        except Exception as exc:
            den = None
            oidn_note = f"skip:{type(exc).__name__}: {exc}"
            print("[g2] oidn skip", oidn_note)

    out = Path(args.out)
    for sub in ("frames", "robot_rgb", "alpha", "background", "robot_rgba"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if args.dump_gt:
        (out / "gt_rgb").mkdir(parents=True, exist_ok=True)
    if args.bg_from_obs0:
        if obs0_rgb is None:
            raise RuntimeError("--bg-from-obs0 requires a decoded I_t")
        bg = np.asarray(
            Image.fromarray(obs0_rgb).resize((W, H), Image.Resampling.BICUBIC)
        ).astype(np.float32) / 255.0
        uint8_image(bg).save(out / "current_frame.png")
        uint8_image(bg).save(out / "background" / "current_observation.png")
        bg_meta = {
            "mode": "world_model_I_t",
            "formula": "P_tau = A_tau * R_tau + (1 - A_tau) * I_t",
            "note": "I_t is the first head_camera frame; frozen for all tau. No future RGB.",
        }
    else:
        bg_path = out / "background" / BG_FILE
        if not bg_path.is_file():
            raise FileNotFoundError(bg_path)
        bg = np.asarray(Image.open(bg_path).convert("RGB").resize((W, H), Image.Resampling.BICUBIC)).astype(np.float32) / 255.0
        bg_meta = {
            "file": str(bg_path),
            "url": BG_URL,
            "license": "CC0",
            "title": "Chemistry-lab.JPG (Wikimedia Commons)",
        }
    if gt_rgb is not None:
        for fi, arr in enumerate(gt_rgb):
            Image.fromarray(arr).resize((W, H), Image.Resampling.BICUBIC).save(
                out / "gt_rgb" / f"{fi:05d}.png"
            )

    dof = len(targets[0].get_active_joints())
    # Native dual-arm (aloha) is one URDF with two arm_joints_name groups. Production
    # actions_to_qpos maps one group per n_inst; merge the groups back into one qpos.
    n_map = len(targets) if asset in DUALARM_DIS else max(
        len(yaml.safe_load(cfg_path.read_text()).get("arm_joints_name") or []), 1)
    q_raw = actions_to_qpos(targets[0], cfg_path, actions, dof, n_map)
    if len(targets) == 1 and n_map > 1:
        q_all = [[sum(qs)] for qs in q_raw]
    else:
        q_all = q_raw
    # Defensive: even if actions_to_qpos is an older unclamped copy, never set_qpos
    # below URDF limits (aloha-agilex g=0 -> raw=-0.01 would self-intersect).
    lims0 = to_numpy(targets[0].get_qlimits()).reshape(-1, 2)

    def _clip_q(q):
        q = np.asarray(q, np.float32).copy()
        for i in range(min(len(q), len(lims0))):
            lo, hi = float(lims0[i, 0]), float(lims0[i, 1])
            if np.isfinite(lo):
                q[i] = max(float(q[i]), lo)
            if np.isfinite(hi):
                q[i] = min(float(q[i]), hi)
        return q

    q_all = [[_clip_q(q) for q in q_list] for q_list in q_all]
    print("[g2] qpos map n_inst", n_map, "dof", dof, "nonzero_frame0",
          int(np.count_nonzero(q_all[0][0])))
    covers = []
    for fi, q_list in enumerate(q_all):
        for t, q in zip(targets, q_list):
            t.set_qpos(np.asarray(q, np.float32))
        scene.update_render()
        cam.capture()
        obs = cam.get_obs(rgb=True, depth=False, position=False, segmentation=True)
        rgb = to_numpy(obs["rgb"]); rgb = (rgb[0] if rgb.ndim == 4 else rgb)[..., :3].astype(np.uint8)
        if den is not None:
            def _pic(n):
                try:
                    p = cam.camera.get_picture(n)
                except Exception:
                    return None
                a = to_numpy(p[0] if isinstance(p, list) else p)
                return (a[0] if a.ndim == 4 else a).astype(np.float32, copy=False)
            col = _pic("Color")
            rgb = den(col if col is not None else rgb, albedo=_pic("Albedo"), normal=_pic("Normal"))
        mask = sapien_rt.robot_mask(to_numpy(obs["segmentation"]), robot_ids)
        robot = rgb.astype(np.float32) / 255.0
        alpha = mask.astype(np.float32)
        proxy = alpha_composite(robot, alpha, bg)
        uint8_image(robot).save(out / "robot_rgb" / f"{fi:05d}.png")
        uint8_image(np.repeat(alpha[..., None], 3, 2)).save(out / "alpha" / f"{fi:05d}.png")
        uint8_image(bg).save(out / "background" / f"{fi:05d}.png")
        uint8_image(proxy).save(out / "frames" / f"{fi:05d}.png")
        rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
        Image.fromarray(rgba, mode="RGBA").save(out / "robot_rgba" / f"{fi:05d}.png")
        covers.append(float(alpha.mean()))
        if fi % 10 == 0:
            print(f"[g2] frame {fi}/{len(q_all)} robot_cover={covers[-1]:.3f}")

    uint8_image(np.asarray(Image.open(out / "frames" / "00000.png")).astype(np.float32) / 255.0).save(out / "first_frame.png")
    try:
        import imageio
        w = imageio.get_writer(str(out / "proxy_composited.mp4"), fps=args.fps, codec="libx264", quality=8)
        for fi in range(len(q_all)):
            w.append_data(np.asarray(Image.open(out / "frames" / f"{fi:05d}.png").convert("RGB")))
        w.close()
    except Exception as exc:
        print("[g2] mp4 skip", exc)

    task_name = ep.parent.parent.parent.name
    meta = {
        "formula": "P_tau = A_tau * R_tau + (1 - A_tau) * B_tau",
        "world_model": bool(args.bg_from_obs0),
        "robot_source": {
            "renderer": "sapien_rt",
            "embodiment": "aloha-agilex",
            "task": task_name,
            "split": ep.parent.parent.name,
            "episode": str(ep),
            "q_source": "joint_action/vector",
            "urdf": str(urdf),
            "arms_only": True,
            "empty_scene": "Empty-v1 (no task props; robot-link mask only)",
            "rt_spp": args.rt_spp,
            "oidn": oidn_note,
            "gripper_norm_floor": grip_floor_stats,
            "right_arm_j0_offset": miss_stats,
            "mean_robot_cover": float(np.mean(covers)),
            "future_rgb_used": False,
            "future_object_pose_used": False,
        },
        "background_source": bg_meta,
        "gt_rgb_dumped": bool(gt_rgb is not None),
        "camera": "RoboTwin head_camera (episode0 extrinsic_cv/intrinsic_cv, scaled 2x)",
        "native_resolution": [native_h, native_w],
        "height": H, "width": W, "num_frames": int(len(q_all)), "fps": args.fps,
        "episode_source_frames": int(n), "sampled_indices": idxs.tolist(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("PROXY_ROBOTWIN_OK", json.dumps({"cover": float(np.mean(covers)), "frames": len(q_all)}))
    if float(np.mean(covers)) < 0.01:
        raise SystemExit("robot mask nearly empty; abort")
    env.close()


if __name__ == "__main__":
    sys.exit(main())
