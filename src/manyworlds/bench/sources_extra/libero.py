"""LIBERO simulated sources (gt_kind = exact), Franka Panda in MuJoCo, re-rendered from the demos.

Demos come from the ``libero-logic`` HDF5 copy (5 suites). Each demo stores the full MJCF
(``attrs['model_file']``, with asset paths of the original authors' machine) and the flattened
simulator state per step (``[time, qpos, qvel]``). The replay remaps asset paths to the vendored
LIBERO repo / the installed robosuite, loads the model with raw MuJoCo (LIBERO itself is not
installed), sets each recorded state and renders the ``agentview`` camera at ``SIZE`` x ``SIZE``
with depth + segmentation (``MUJOCO_GL=egl`` on a GPU node). GT: projected robot body keypoints with
depth-based visibility, robot / object masks, commanded gripper state (action[-1] > 0), finger
aperture, gripper-object contact and object rest. Manipulated object = the non-robot free body that
moves most (else the non-robot hinge/slide joint that moves most).

Eval demos are disjoint from W2's realism-pool LIBERO entries (400 demos, read from
``configs/bench/realism_pool.json``); preference goes to task files W2 never used. The probe/eval
split is written to ``configs/bench/libero_split.json`` by ``plan_extra``.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import at_rest, depth_visible, mask_centroid, project, stable_hash
from manyworlds.bench.sources_extra.base import MAX_S, choose_window, interaction_type, n_events, write_extra_source

DATA = Path(os.path.expandvars("${MANYWORLDS_DATA}/libero-logic/datasets"))
REPO = Path(__file__).resolve().parents[4]
POOL = REPO / "configs/bench/realism_pool.json"
SPLIT = REPO / "configs/bench/libero_split.json"
LIBERO_PKG = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/LIBERO/libero/libero"))
SUITES = ["libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial"]
N_PER_SUITE = 6
FPS = 20.0
SIZE = 384
CAMERA = "agentview"
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
GRIPPER_PREFIX = "gripper0_"


def pool_keys() -> set[str]:
    ents = json.loads(POOL.read_text())["entries"]
    return {e["episode_key"] for e in ents if e.get("source") == "libero"}


def select() -> list[dict]:
    import h5py

    used = pool_keys()
    used_files = Counter(k.rsplit("/", 1)[0] for k in used)
    rows = []
    for suite in SUITES:
        files = sorted((DATA / suite).glob("*.hdf5"),
                       key=lambda p: (used_files.get(f"{suite}/{p.stem}", 0), stable_hash(f"libero:{p.stem}")))
        picked = 0
        for f in files:
            if picked >= N_PER_SUITE:
                break
            with h5py.File(f, "r") as h:
                lang = json.loads(h["data"].attrs["problem_info"])["language_instruction"]
                demos = sorted(h["data"].keys(), key=lambda d: stable_hash(f"liberodemo:{f.stem}:{d}"))
                for d in demos:
                    key = f"{suite}/{f.stem}/{d}"
                    T = int(h[f"data/{d}/actions"].shape[0])
                    if key in used or T < 3 * FPS:
                        continue
                    rows.append({"domain": "libero", "suite": suite, "file": str(f), "demo": d, "episode_key": key,
                                 "task": f.stem.removesuffix("_demo"), "task_sentence": lang, "length": T,
                                 "task_file_in_w2_pool": bool(used_files.get(f"{suite}/{f.stem}", 0))})
                    picked += 1
                    break
    for i, r in enumerate(rows):
        r["rank"] = i
        r["source_id"] = f"libero-{r['suite'].replace('libero_', '')}-{r['task'][:40].lower().replace('_', '')}-{r['demo'].replace('_', '')}"
    return rows


def plan_extra(rows: list[dict]) -> dict:
    used = sorted(pool_keys())
    eval_keys = [r["episode_key"] for r in rows]
    split = {
        "version": 1,
        "description": "LIBERO split: 'probe' = W2 realism-pool LIBERO demos (third simulator of the realism probe, "
                       "read-only reference to configs/bench/realism_pool.json); 'eval' = W4b broad-tier sources. "
                       "Disjoint at demo level; task-file overlap listed.",
        "probe": {"source": "configs/bench/realism_pool.json (W2)", "n": len(used),
                  "by_suite": dict(Counter(k.split("/")[0] for k in used)), "episode_keys": used},
        "eval": {"n": len(eval_keys), "by_suite": dict(Counter(k.split("/")[0] for k in eval_keys)), "episode_keys": eval_keys},
        "demo_overlap": sorted(set(used) & set(eval_keys)),
        "task_file_overlap": sorted({k.rsplit("/", 1)[0] for k in used} & {k.rsplit("/", 1)[0] for k in eval_keys}),
    }
    SPLIT.write_text(json.dumps(split, indent=1))
    return {"libero_split": str(SPLIT.relative_to(REPO)), "demo_overlap_with_w2_pool": len(split["demo_overlap"]),
            "task_file_overlap_with_w2_pool": len(split["task_file_overlap"])}


def _robosuite_models() -> Path:
    import robosuite

    return Path(robosuite.__file__).parent / "models"


def remap_assets(xml: str) -> tuple[str, list[str]]:
    rs = _robosuite_models()
    missing = []

    def fix(m):
        p = m.group(1)
        q = p
        if "/chiliocosm/" in p:
            q = str(LIBERO_PKG / p.split("/chiliocosm/", 1)[1])
        elif "/robosuite/models/" in p:
            q = str(rs / p.split("/robosuite/models/", 1)[1])
            if not os.path.exists(q):          # robosuite 1.5 renamed assets/mounts -> assets/bases
                q = q.replace("/assets/mounts/", "/assets/bases/")
        if not os.path.exists(q):
            missing.append(q)
        return f'file="{q}"'

    return re.sub(r'file="([^"]+)"', fix, xml), missing


def _subtree(m, root: int) -> np.ndarray:
    inside = np.zeros(m.nbody, bool)
    for b in range(m.nbody):
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        inside[b] = a == root
    return inside


def _camera_cv(m, d, cid: int, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    fy = 0.5 * H / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], np.float64)
    R_wc = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ d.cam_xpos[cid]
    return K, T


def export_episode(row: dict, out_root: Path | None = None) -> str:
    import h5py
    import mujoco

    with h5py.File(row["file"], "r") as h:
        g = h[f"data/{row['demo']}"]
        xml = g.attrs["model_file"]
        states = g["states"][:]
        actions = g["actions"][:]
        gripper_q = g["obs/gripper_states"][:]
    xml, missing = remap_assets(xml)
    if missing:
        raise FileNotFoundError(f"{len(missing)} assets missing, e.g. {missing[:3]}")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    if states.shape[1] != 1 + m.nq + m.nv:
        raise ValueError(f"state dim {states.shape[1]} != 1+nq+nv ({1 + m.nq + m.nv})")
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, SIZE)
    m.vis.global_.offheight = max(m.vis.global_.offheight, SIZE)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
    if cid < 0:
        raise ValueError(f"camera {CAMERA} missing")

    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    body_robot = np.array([n.startswith(ROBOT_PREFIXES) for n in names])
    body_grip = np.array([n.startswith(GRIPPER_PREFIX) for n in names])
    geom_robot, geom_grip = body_robot[m.geom_bodyid], body_grip[m.geom_bodyid]
    kp_names = [n for n in (f"robot0_link{i}" for i in range(8)) if n in names] + ["robot0_right_hand"]
    kp_names += sorted(n for n in names if n.startswith(GRIPPER_PREFIX) and ("tip" in n or n.endswith("finger")))
    kp_ids = [names.index(n) for n in kp_names if n in names]
    kp_names = [names[i] for i in kp_ids]

    qpos = states[:, 1:1 + m.nq]
    FREE = mujoco.mjtJoint.mjJNT_FREE
    jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
    best, best_motion, kind = -1, 0.0, ""
    for j in range(m.njnt):
        if body_robot[m.jnt_bodyid[j]] or jnames[j].startswith(ROBOT_PREFIXES):
            continue
        a = m.jnt_qposadr[j]
        if m.jnt_type[j] == FREE:
            mot = float(np.linalg.norm(qpos[:, a:a + 3] - qpos[:1, a:a + 3], axis=1).max())
            if mot > best_motion and mot > 0.02:
                best, best_motion, kind = j, mot, "free"
    if best < 0:
        for j in range(m.njnt):
            if m.jnt_type[j] == FREE or body_robot[m.jnt_bodyid[j]]:
                continue
            a = m.jnt_qposadr[j]
            mot = float(qpos[:, a].max() - qpos[:, a].min()) * (10.0 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else 1.0)
            if mot > best_motion:
                best, best_motion, kind = j, mot, "articulated"
    if best < 0:
        raise ValueError("no moving object")
    obj_body = int(m.jnt_bodyid[best])
    geom_obj = _subtree(m, obj_body)[m.geom_bodyid]

    closed_all = actions[:, -1] > 0
    s, e = choose_window(len(states), FPS, closed_all, MAX_S)
    rgb_r = mujoco.Renderer(m, SIZE, SIZE)
    dep_r = mujoco.Renderer(m, SIZE, SIZE)
    dep_r.enable_depth_rendering()
    seg_r = mujoco.Renderer(m, SIZE, SIZE)
    seg_r.enable_segmentation_rendering()
    GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
    frames, robot_m, obj_m, kps, vis, Ks, Ts, contact, obj_pos, obj_q, kpw = [], [], [], [], [], [], [], [], [], [], []
    for t in range(s, e):
        d.time = states[t, 0]
        d.qpos[:] = states[t, 1:1 + m.nq]
        d.qvel[:] = states[t, 1 + m.nq:]
        mujoco.mj_forward(m, d)
        for r in (rgb_r, dep_r, seg_r):
            r.update_scene(d, camera=cid)
        rgb, depth, seg = rgb_r.render(), dep_r.render(), seg_r.render()
        is_geom = seg[..., 1] == GEOM
        gid = np.where(is_geom, seg[..., 0], 0)
        rm, om = is_geom & geom_robot[gid], is_geom & geom_obj[gid]
        K, Tcw = _camera_cv(m, d, cid, SIZE, SIZE)
        w = d.xpos[kp_ids].copy()
        uv, z = project(w, K, Tcw)
        c = False
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (geom_grip[g1] and geom_obj[g2]) or (geom_grip[g2] and geom_obj[g1]):
                c = True
                break
        frames.append(rgb.copy())
        robot_m.append(rm)
        obj_m.append(om)
        kps.append(uv)
        vis.append(depth_visible(uv, z, depth, rm))
        Ks.append(K)
        Ts.append(Tcw)
        contact.append(c)
        obj_pos.append(d.xpos[obj_body].copy())
        obj_q.append(float(d.qpos[m.jnt_qposadr[best]]) if kind == "articulated" else 0.0)
        kpw.append(w)
    for r in (rgb_r, dep_r, seg_r):
        r.close()
    T = len(frames)
    robot_m, obj_m = np.stack(robot_m), np.stack(obj_m)
    aperture = (gripper_q[s:e, 0] - gripper_q[s:e, 1]).astype(np.float32)
    rest = at_rest(np.asarray(obj_pos), 1e-3, np.asarray(obj_q) if kind == "articulated" else None, 5e-3)
    gt = {"keypoints": np.stack(kps).astype(np.float32), "keypoint_visible": np.stack(vis),
          "keypoint_names": np.array(kp_names), "robot_mask": robot_m, "gripper_closed": closed_all[s:e],
          "gripper_aperture_m": aperture, "object_mask": obj_m, "object_centroid": mask_centroid(obj_m),
          "contact": np.asarray(contact), "object_at_rest": rest}
    obj_name = names[obj_body]
    extra = {
        "dataset": "LIBERO (libero-logic HDF5 demos), native MuJoCo re-render", "episode_key": row["episode_key"],
        "config": f"libero:{row['suite']}", "platform": "panda", "suite": row["suite"], "hdf5": row["file"],
        "demo": row["demo"], "cameras": ["agentview", "robot0_eye_in_hand", "frontview", "birdview", "sideview"],
        "calibrated_views": ["agentview", "robot0_eye_in_hand", "frontview", "birdview", "sideview"],
        "clip": {"start": int(s), "end": int(e), "episode_length": int(len(states))},
        "object_body": obj_name, "object_kind": kind, "object_motion": best_motion,
        "gripper_closed_from": "commanded gripper action[-1] > 0 (LIBERO: -1 open, +1 close)",
        "gripper_aperture_from": "obs/gripper_states finger qpos (q0 - q1), metres",
        "render": f"raw MuJoCo {mujoco.__version__} replay of recorded states, {SIZE}x{SIZE}, asset paths remapped",
        "robot_mask_fraction_mean": float(robot_m.mean()), "keypoint_visible_fraction": float(np.stack(vis).mean()),
        "object_visible_fraction": float(obj_m.reshape(T, -1).any(1).mean()),
        "contact_fraction": float(np.mean(contact)), "close_events_in_clip": n_events(closed_all, s, e),
        "task_file_in_w2_pool": row["task_file_in_w2_pool"], "selection_rank": row["rank"],
    }
    return write_extra_source(
        domain="libero", source_id=row["source_id"], frames=frames, fps=FPS, gt=gt, embodiment="panda",
        task=row["task"], task_sentence=row["task_sentence"], interaction=interaction_type(row["task_sentence"]),
        camera=CAMERA, camera_moving=False, gt_kind="exact",
        robot_description="Franka Emika Panda 7-DoF arm with parallel gripper (LIBERO / robosuite)",
        extra=extra, scene_condition="clean",
        side_files={"camera.npz": {"K": np.stack(Ks), "T_world_to_cam": np.stack(Ts),
                                   "keypoints_world": np.stack(kpw).astype(np.float32)}},
        out_root=out_root)
