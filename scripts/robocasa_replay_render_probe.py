#!/usr/bin/env python
"""Replay one RoboCasa demo from stored sim states and render full-scene and robot-only videos.

Env construction follows robocasa/scripts/playback_dataset.py (robosuite.make(**env_args) +
reset_to(model_file, ep_meta)); every step does sim.set_state_from_flattened(states[t]) + forward.

Outputs (in --out-dir):
  full_128.mp4, full_480x640.mp4, robot_only_480x640.mp4, frames_side_by_side.png, probe.json

Run headless on a training node, e.g.
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=${MANYWORLDS_HOME}/.cache/osmesa/lib \
    python scripts/robocasa_replay_render_probe.py --dataset <hdf5> --demo demo_0
"""
import argparse
import json
import os
import platform
import re
import time

import cv2
import h5py
import imageio
import mujoco
import numpy as np
import robosuite

import robocasa  # noqa: F401  (registers kitchen envs)
from robocasa.scripts.playback_dataset import reset_to

ROBOT_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")
HIDDEN_GROUP = 5
CONTROL_FREQ_HZ = 20


def robot_body_ids(model):
    """Bodies whose name starts with a robot prefix, plus all their descendants."""
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
    keep = np.zeros(model.nbody, dtype=bool)
    for i, n in enumerate(names):
        if n.startswith(ROBOT_PREFIXES):
            keep[i] = True
    for i in range(1, model.nbody):  # parents always precede children in MuJoCo body order
        if keep[model.body_parentid[i]]:
            keep[i] = True
    roots = sorted({names[i] for i in range(model.nbody) if keep[i] and not keep[model.body_parentid[i]]})
    return keep, roots


def remap_asset_paths(text):
    """Absolute robocasa asset paths from the recording machine -> this robocasa checkout.

    edit_model_xml only remaps fixtures/textures/objaverse, and ep_meta['gen_textures'] is never
    remapped, so generative-texture paths must be fixed here.
    """
    local = os.path.join(os.path.dirname(robocasa.__file__), "models", "assets") + "/"
    return re.sub(r"/[^\"'\s<>]*?/robocasa/models/assets/", local, text)


def missing_files(xml):
    paths = re.findall(r'file="([^"]+)"', xml)
    return sorted({p for p in paths if p.startswith("/") and "/robosuite/" not in p and not os.path.exists(p)})


def apply_ep_meta_cameras(sim, ep_meta_str):
    """With randomize_cameras=True, Kitchen.reset() re-samples camera noise and ignores
    ep_meta['cam_configs']; dataset_states_to_obs writes ep_meta after reset_to, so ep_meta holds the
    poses that rendered the stored obs. Write them back into the compiled model."""
    m = sim.model._model
    applied = {}
    for cam, cfg in json.loads(ep_meta_str).get("cam_configs", {}).items():
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if cid < 0:
            continue
        parent = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.cam_bodyid[cid])
        if cfg.get("parent_body") not in (None, parent):
            applied[cam] = f"skipped: parent {parent} != {cfg.get('parent_body')}"
            continue
        before = m.cam_pos[cid].copy()
        m.cam_pos[cid] = cfg["pos"]
        m.cam_quat[cid] = cfg["quat"]
        if "fovy" in cfg.get("camera_attribs", {}):
            m.cam_fovy[cid] = float(cfg["camera_attribs"]["fovy"])
        applied[cam] = f"pos shift {np.linalg.norm(m.cam_pos[cid] - before):.4f} m"
    sim.forward()
    return applied


def render(sim, cam, h, w):
    return sim.render(camera_name=cam, height=h, width=w)  # raw OpenGL (bottom-up) orientation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--demo", default="demo_0")
    ap.add_argument("--camera", default="robot0_agentview_left")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-ep-meta-cams", action="store_true", help="keep the camera noise re-sampled at reset")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    with h5py.File(args.dataset, "r") as f:
        env_meta = json.loads(f["data"].attrs["env_args"])
        g = f[f"data/{args.demo}"]
        states = g["states"][()]
        actions = g["actions"][()]
        stored = g[f"obs/{args.camera}_image"][()]
        stored_seg = g[f"obs/{args.camera}_segmentation_class"][()]
        model_xml = g.attrs["model_file"]
        ep_meta = g.attrs.get("ep_meta", None)
    T = states.shape[0] if args.max_steps is None else min(args.max_steps, states.shape[0])
    model_xml = remap_asset_paths(model_xml)
    if ep_meta is not None:
        ep_meta = remap_asset_paths(ep_meta)
    missing = missing_files(model_xml)
    print(f"model_file absolute paths still missing after remap: {len(missing)} {missing[:5]}")

    env_kwargs = dict(env_meta["env_kwargs"])
    env_kwargs["env_name"] = env_meta["env_name"]
    env_kwargs["has_renderer"] = False
    env_kwargs["renderer"] = "mjviewer"
    env_kwargs["has_offscreen_renderer"] = True
    env_kwargs["use_camera_obs"] = False
    t0 = time.time()
    env = robosuite.make(**env_kwargs)
    t_make = time.time() - t0
    t0 = time.time()
    reset_to(env, {"states": states[0], "model": model_xml, "ep_meta": ep_meta})
    t_reset = time.time() - t0
    sim = env.sim
    cam_applied = {}
    if ep_meta is not None and not args.no_ep_meta_cams:
        cam_applied = apply_ep_meta_cameras(sim, ep_meta)
    print(f"ep_meta camera poses applied: {cam_applied}")

    # pass 1: full scene
    full128, full480 = [], []
    t0 = time.time()
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        full128.append(render(sim, args.camera, 128, 128))
        full480.append(render(sim, args.camera, 480, 640))
    t_full = time.time() - t0
    full128 = np.stack(full128)
    full480 = np.stack(full480)

    st = stored[:T].astype(np.float32)
    diff_raw = float(np.abs(full128.astype(np.float32) - st).mean())
    diff_flip = float(np.abs(full128[:, ::-1].astype(np.float32) - st).mean())
    per_frame_raw = np.abs(full128.astype(np.float32) - st).mean(axis=(1, 2, 3))
    per_frame_flip = np.abs(full128[:, ::-1].astype(np.float32) - st).mean(axis=(1, 2, 3))
    stored_is_flipped = diff_flip < diff_raw
    best_pf = per_frame_flip if stored_is_flipped else per_frame_raw

    # pass 2: robot only (non-robot geoms/sites moved to a disabled vis group, skybox off)
    model = sim.model._model
    keep, roots = robot_body_ids(model)
    geom_robot = keep[model.geom_bodyid]
    site_robot = keep[model.site_bodyid]
    model.geom_group[~geom_robot] = HIDDEN_GROUP
    model.site_group[~site_robot] = HIDDEN_GROUP
    ctx = sim._render_context_offscreen
    ctx.vopt.geomgroup[HIDDEN_GROUP] = 0
    ctx.vopt.sitegroup[HIDDEN_GROUP] = 0
    ctx.scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
    robot480, robot128 = [], []
    t0 = time.time()
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        robot480.append(render(sim, args.camera, 480, 640))
        robot128.append(render(sim, args.camera, 128, 128))
    t_robot = time.time() - t0
    robot480 = np.stack(robot480)
    robot128 = np.stack(robot128)
    robot_px_frac = float((robot480.max(axis=-1) > 0).mean())

    # robot-only 128 silhouette vs stored segmentation_class (per class id present)
    mask_gl = robot128.max(axis=-1) > 0
    seg = stored_seg[:T, ..., 0]
    seg_check = {}
    for orient, mask in [("seg_same_as_raw_render(gl)", mask_gl), ("seg_flipped_like_image", mask_gl[:, ::-1])]:
        per_cls = {}
        robot_classes = []
        for c in np.unique(seg):
            sc = seg == c
            inside = np.logical_and(sc, mask).sum() / max(sc.sum(), 1)
            per_cls[int(c)] = float(inside)
            if inside > 0.5:
                robot_classes.append(int(c))
        union_mask = np.isin(seg, robot_classes)
        iou = np.logical_and(union_mask, mask).sum() / max(np.logical_or(union_mask, mask).sum(), 1)
        seg_check[orient] = {
            "classes_mostly_inside_silhouette": robot_classes,
            "iou_silhouette_vs_union_of_those_classes": float(iou),
            "fraction_of_class_pixels_inside_silhouette": per_cls,
        }
    best_orient = max(seg_check, key=lambda k: seg_check[k]["iou_silhouette_vs_union_of_those_classes"])

    # write videos in upright (image) orientation
    def up(x):
        return x[:, ::-1]

    fps = CONTROL_FREQ_HZ
    imageio.mimwrite(os.path.join(args.out_dir, "full_128.mp4"), up(full128), fps=fps, macro_block_size=1)
    imageio.mimwrite(os.path.join(args.out_dir, "full_480x640.mp4"), up(full480), fps=fps)
    imageio.mimwrite(os.path.join(args.out_dir, "robot_only_480x640.mp4"), up(robot480), fps=fps)

    # side-by-side PNG: rows = frame 0 / 50% / last; cols = stored128 | render128 | full480x640 | robot480x640
    rows = []
    stored_up = stored[:T] if stored_is_flipped else stored[:T, ::-1]
    for t in [0, T // 2, T - 1]:
        a = cv2.resize(stored_up[t], (480, 480), interpolation=cv2.INTER_NEAREST)
        b = cv2.resize(full128[t, ::-1], (480, 480), interpolation=cv2.INTER_NEAREST)
        row = np.concatenate([a, b, full480[t, ::-1], robot480[t, ::-1]], axis=1)
        for x, label in [(0, f"stored128 t={t}"), (480, "render128"), (960, "full 480x640"), (1600, "robot-only 480x640")]:
            cv2.putText(row, label, (x + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        rows.append(row)
    png = np.ascontiguousarray(np.concatenate(rows, axis=0))
    imageio.imwrite(os.path.join(args.out_dir, "frames_side_by_side.png"), png)

    probe = {
        "dataset": args.dataset,
        "demo": args.demo,
        "camera": args.camera,
        "env_name": env_meta["env_name"],
        "env_version_in_dataset": env_meta.get("env_version"),
        "ep_lang": json.loads(ep_meta).get("lang") if ep_meta is not None else None,
        "ep_meta_camera_poses_applied": cam_applied,
        "num_states": int(states.shape[0]),
        "num_actions": int(actions.shape[0]),
        "num_stored_frames": int(stored.shape[0]),
        "num_rendered_frames": int(T),
        "pixel_diff_128_vs_stored": {
            "mean_abs_raw_render": diff_raw,
            "mean_abs_render_flipped_vertically": diff_flip,
            "stored_matches_flipped_render": bool(stored_is_flipped),
            "best_mean_abs": min(diff_raw, diff_flip),
            "best_per_frame_min": float(best_pf.min()),
            "best_per_frame_median": float(np.median(best_pf)),
            "best_per_frame_max": float(best_pf.max()),
            "units": "uint8 levels [0,255], averaged over all pixels and channels",
        },
        "robot_only": {
            "body_prefixes": list(ROBOT_PREFIXES),
            "robot_root_bodies": roots,
            "n_bodies_total": int(model.nbody),
            "n_robot_bodies": int(keep.sum()),
            "n_geoms_total": int(model.ngeom),
            "n_robot_geoms": int(geom_robot.sum()),
            "method": "non-robot geoms/sites -> vis group 5 (disabled in vopt), skybox off",
            "nonblack_pixel_fraction_mean": robot_px_frac,
            "silhouette128_vs_stored_segmentation_class": seg_check,
            "stored_segmentation_orientation": best_orient,
        },
        "render_backend": {
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
        },
        "fps_assumption": fps,
        "fps_note": "RoboCasa control_freq 20 Hz; one stored state/action per control step",
        "env_control_freq": getattr(env, "control_freq", None),
        "timing_s": {
            "robosuite_make": t_make,
            "reset_to_model": t_reset,
            "full_pass_128_and_480x640": t_full,
            "robot_only_pass": t_robot,
            "total": time.time() - t_start,
        },
        "versions": {
            "python": platform.python_version(),
            "robosuite": robosuite.__version__,
            "robocasa": getattr(robocasa, "__version__", None),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "host": platform.node(),
        },
    }
    try:
        import robomimic
        import torch

        probe["versions"].update(robomimic=robomimic.__version__, torch=torch.__version__)
    except Exception as e:  # noqa: BLE001
        probe["versions"]["import_error"] = repr(e)
    with open(os.path.join(args.out_dir, "probe.json"), "w") as fp:
        json.dump(probe, fp, indent=2)
    print(json.dumps(probe, indent=2))
    env.close()


if __name__ == "__main__":
    main()
