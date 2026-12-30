"""RoboCasa dense tier: RoboCasa365 human demos (PandaOmron) replayed natively at 480 px.

Data: RoboCasa365 pretrain/atomic per-task ``lerobot.tar`` (LeRobot v2 layout with
``extras/episode_*/{states.npz, model.xml.gz, ep_meta.json}``), which carries the full
simulator state, so every frame is re-rendered from the recorded state (no upsampling).

Replay needs the ``robocasa`` conda env (robocasa 1.0.1 / robosuite 1.5.2 / mujoco 3.3.1,
the versions the demos were recorded with) and EGL; run it on a remote node, never here.
"""

from __future__ import annotations
import os

import gzip
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import SourceRecord
from manyworlds.bench.sources.common import (
    STAGING, at_rest, depth_visible, dump_json, mask_centroid, project, save_gt, stable_hash,
    write_source, write_video,
)

DATA_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/nv-community/robocasa365-datasets"))
ATOMIC = DATA_ROOT / "pretrain" / "atomic"
EMBODIMENT = "pandaomron"
ROBOT_DESCRIPTION = "Franka Panda 7-DoF arm with parallel gripper on an Omron mobile base with torso lift"
FPS = 20.0

# task -> (interaction_type, subtype, wrist camera). 4 pick-place / 4 articulated / 4 fine-contact.
TASKS: dict[str, tuple[str, str, bool]] = {
    "PickPlaceCounterToCabinet": ("pick_place", "counter_to_cabinet", True),
    "PickPlaceCounterToSink": ("pick_place", "counter_to_sink", True),
    "PickPlaceCounterToMicrowave": ("pick_place", "counter_to_microwave", False),
    "PickPlaceStoveToCounter": ("pick_place", "stove_to_counter", False),
    "OpenDrawer": ("articulated", "drawer_open", True),
    "OpenCabinet": ("articulated", "hinge_door_open", False),
    "OpenMicrowave": ("articulated", "hinge_door_open", False),
    "CloseFridge": ("articulated", "hinge_door_close", False),
    "TurnOnStove": ("fine_contact", "knob", True),
    "AdjustToasterOvenTemperature": ("fine_contact", "knob", False),
    "TurnOnMicrowave": ("fine_contact", "button", False),
    "StartCoffeeMachine": ("fine_contact", "button", False),
}
THIRD_PERSON = {"left": "robot0_agentview_left", "right": "robot0_agentview_right"}
WRIST = {"wrist": "robot0_eye_in_hand"}
N_EVAL, N_CALIB, N_SPARE = 10, 2, 4
MIN_LEN, MAX_LEN = 80, 400          # 4-20 s at 20 Hz

KEYPOINT_BODIES = [f"robot0_link{i}" for i in range(8)] + [
    "robot0_right_hand", "gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip",
]
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")
GRIPPER_PREFIX = "gripper0_"
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
GRIPPER_ACTION_INDEX = 11           # LeRobot action layout: ... gripper_close (-1 open, +1 close)


def task_tar(task: str) -> Path:
    tars = sorted((ATOMIC / task).glob("*/lerobot.tar"))
    if not tars:
        raise FileNotFoundError(f"no lerobot.tar for {task} under {ATOMIC}")
    return tars[-1]


def source_id(task: str, episode: int, cam: str) -> str:
    return f"rc-{task}-ep{episode:06d}-{cam}"


# --------------------------------------------------------------------------- selection

def scan_task(task: str) -> list[dict]:
    """Episode index, length, layout/style ids and instruction for every demo in the task tar
    (reads only tar headers + small json members)."""
    tar_path = task_tar(task)
    metas, lengths = {}, {}
    pat = re.compile(r"extras/episode_(\d+)/ep_meta\.json$")
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.name.endswith("meta/episodes.jsonl"):
                for line in tf.extractfile(m).read().decode().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        lengths[int(r["episode_index"])] = int(r["length"])
                continue
            g = pat.search(m.name)
            if g:
                meta = json.loads(tf.extractfile(m).read())
                metas[int(g.group(1))] = {
                    "layout_id": meta.get("layout_id"), "style_id": meta.get("style_id"), "lang": meta.get("lang", ""),
                }
    return [
        {"task": task, "episode": ep, "length": lengths.get(ep), "tar": str(tar_path), **metas[ep]}
        for ep in sorted(metas)
    ]


def select_task(rows: list[dict], n_eval: int = N_EVAL, n_calib: int = N_CALIB, n_spare: int = N_SPARE) -> list[dict]:
    """Greedy layout/style spread: each pick maximises (new layout, new style), ties broken by a
    stable hash. Candidates are ranked; `assign_tiers` later keeps the first n_eval valid ones as
    eval sources and the next n_calib as calibration (spares replace episodes whose views fail)."""
    pool = [r for r in rows if r["length"] and MIN_LEN <= r["length"] <= MAX_LEN]
    pool.sort(key=lambda r: stable_hash(f"robocasa:{r['task']}:{r['episode']}"))
    picked, layouts, styles = [], set(), set()
    while pool and len(picked) < n_eval + n_calib + n_spare:
        best = max(pool, key=lambda r: (r["layout_id"] not in layouts, r["style_id"] not in styles, -pool.index(r)))
        pool.remove(best)
        layouts.add(best["layout_id"])
        styles.add(best["style_id"])
        picked.append(best)
    for i, r in enumerate(picked):
        r["rank"] = i
        r["tier"] = "dense" if i < n_eval else "calibration" if i < n_eval + n_calib else "spare"
    return picked


# An episode is usable only if every third-person view shows the robot and the target part.
MIN_ROBOT_PX, MIN_KP_VISIBLE, MIN_OBJ_VISIBLE, MIN_OBJ_VISIBLE_BUTTON = 0.02, 0.3, 0.5, 0.4


def episode_valid(records: dict[str, dict]) -> tuple[bool, str]:
    third = {c: r for c, r in records.items() if c in THIRD_PERSON}
    if set(third) != set(THIRD_PERSON):
        return False, "missing third-person view"
    for c, r in third.items():
        e = r["extra"]
        if e["robot_mask_fraction_mean"] < MIN_ROBOT_PX:
            return False, f"{c}: robot barely visible"
        if e.get("keypoint_visible_fraction", 1.0) < MIN_KP_VISIBLE:
            return False, f"{c}: keypoints mostly hidden"
    # buttons are a few pixels wide and covered by the hand while pressed
    min_obj = MIN_OBJ_VISIBLE_BUTTON if next(iter(third.values()))["extra"].get("subtype") == "button" else MIN_OBJ_VISIBLE
    if max(r["extra"]["object_visible_fraction"] for r in third.values()) < min_obj:
        return False, "target part not visible"
    if next(iter(third.values()))["extra"]["contact_fraction"] <= 0:
        return False, "no gripper-object contact"
    return True, ""


def assign_tiers(by_task: dict[str, list[tuple[int, bool]]], n_eval: int = N_EVAL, n_calib: int = N_CALIB) -> dict:
    """{task: [(rank, valid)]} -> {(task, rank): tier} with the first valid ranks as dense, then calibration."""
    out = {}
    for task, ranks in by_task.items():
        k = 0
        for rank, ok in sorted(ranks):
            if not ok:
                out[(task, rank)] = "rejected"
                continue
            out[(task, rank)] = "dense" if k < n_eval else "calibration" if k < n_eval + n_calib else "spare"
            k += 1
    return out


def build_plan(tasks: dict | None = None) -> list[dict]:
    plan = []
    for task, (itype, subtype, wrist) in (tasks or TASKS).items():
        for r in select_task(scan_task(task)):
            cams = dict(THIRD_PERSON, **(WRIST if wrist else {}))
            plan.append({**r, "interaction_type": itype, "subtype": subtype, "cameras": cams})
    return plan


# --------------------------------------------------------------------------- extraction

def extract_episode(tar_path: str | Path, episode: int, cache: Path) -> Path:
    """Copy extras/episode_k/*, dataset_meta.json and the episode parquet out of the tar."""
    ep_dir = cache / f"episode_{episode:06d}"
    want = {
        f"extras/episode_{episode:06d}/states.npz", f"extras/episode_{episode:06d}/model.xml.gz",
        f"extras/episode_{episode:06d}/ep_meta.json", "extras/dataset_meta.json",
        f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet",
    }
    if ep_dir.exists() and all((ep_dir / Path(w).name).exists() for w in want):
        return ep_dir
    ep_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        for m in tf:
            tail = m.name.split("lerobot/", 1)[-1]
            if tail in want:
                (ep_dir / Path(tail).name).write_bytes(tf.extractfile(m).read())
    missing = [w for w in want if not (ep_dir / Path(w).name).exists()]
    if missing:
        raise FileNotFoundError(f"{tar_path}: missing {missing}")
    return ep_dir


# --------------------------------------------------------------------------- replay + GT

def _reset_to(env, model_xml: str, ep_meta: dict, state0: np.ndarray) -> None:
    """Same sequence as robocasa.scripts.dataset_scripts.playback_dataset.reset_to."""
    env.set_ep_meta(ep_meta) if hasattr(env, "set_ep_meta") else env.set_attrs_from_ep_meta(ep_meta)
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(model_xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(state0)
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()


def _apply_cam_configs(sim, cam_configs: dict) -> None:
    import mujoco

    m = sim.model._model
    for cam, cfg in cam_configs.items():
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if cid < 0:
            continue
        m.cam_pos[cid] = cfg["pos"]
        m.cam_quat[cid] = cfg["quat"]
        if "fovy" in (cfg.get("camera_attribs") or {}):
            m.cam_fovy[cid] = float(cfg["camera_attribs"]["fovy"])
    sim.forward()


def _camera_cv(m, d, cid: int, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo camera -> OpenCV K and world->camera T (image rows top-down)."""
    fy = 0.5 * H / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], np.float64)
    R_wc = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])     # cv camera axes in world
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ d.cam_xpos[cid]
    return K, T


def _body_roots(m) -> list[str]:
    import mujoco

    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]


def _subtree(m, root: int) -> np.ndarray:
    inside = np.zeros(m.nbody, bool)
    for b in range(m.nbody):
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        inside[b] = a == root
    return inside


# regex on joint names narrowing the manipulated fixture part (fixture_refs is often empty)
TARGET_JOINT_HINT = {
    "TurnOnStove": r"^stove.*knob", "AdjustToasterOvenTemperature": r"^toaster_oven.*knob_temp",
    "TurnOnMicrowave": r"^microwave.*Button", "StartCoffeeMachine": r"^coffee_machine.*Button",
    "OpenMicrowave": r"^microwave.*microjoint", "OpenCabinet": r"hinge", "CloseFridge": r"fridge.*door",
    "OpenDrawer": r"",
}


def _target_joint(m, states: np.ndarray, task: str, interaction_type: str, fixture_refs: dict) -> int:
    """Joint of the manipulated object: the task object's free joint for pick-place, otherwise the
    fixture joint (door / drawer / knob / button) that moves most over the full episode, among
    joints of the referenced fixture and matching the task hint when those filters match anything."""
    import mujoco

    qpos = states[:, 1:1 + m.nq]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
    FREE, SLIDE = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_SLIDE
    if interaction_type == "pick_place":
        for j, n in enumerate(names):
            if n.startswith("obj_") and m.jnt_type[j] == FREE:
                return j
        raise ValueError("no free joint named obj_* in pick-place episode")
    cands = [j for j, n in enumerate(names) if m.jnt_type[j] != FREE and not n.startswith(ROBOT_PREFIXES)]
    prefixes = tuple(v for k, v in fixture_refs.items() if "counter" not in k)
    hint = TARGET_JOINT_HINT.get(task, "")
    for keep in (lambda n: n.startswith(prefixes) if prefixes else True, lambda n: bool(re.search(hint, n))):
        narrowed = [j for j in cands if keep(names[j])]
        cands = narrowed or cands

    def motion(j: int) -> float:
        q = qpos[:, m.jnt_qposadr[j]]
        return float(q.max() - q.min()) * (10.0 if m.jnt_type[j] == SLIDE else 1.0)

    best = max(cands, key=motion, default=-1)
    if best < 0 or motion(best) <= 1e-4:
        raise ValueError(f"no fixture joint moves among {[names[j] for j in cands][:8]}")
    return best


# Buttons are rigid in the recorded states (their joints never move), so they are found by geom name.
TARGET_GEOM_HINT = {
    "TurnOnMicrowave": r"^microwave.*start_button", "StartCoffeeMachine": r"^coffee_machine.*start_button",
}
PRESS_MARGIN_M = 0.01


def _pressed_geom(sim, states: np.ndarray, pattern: str, probe_body: int) -> int:
    """Among geoms matching `pattern`, the one the gripper comes closest to during the episode."""
    import mujoco

    m, d = sim.model._model, sim.data._data
    gids = [g for g in range(m.ngeom) if re.search(pattern, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    if not gids:
        raise ValueError(f"no geom matches {pattern}")
    best = {g: np.inf for g in gids}
    for t in np.linspace(0, len(states) - 1, min(len(states), 60)).astype(int):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        for g in gids:
            best[g] = min(best[g], float(np.linalg.norm(d.geom_xpos[g] - d.xpos[probe_body])))
    return min(best, key=best.get)


@dataclass
class ReplayResult:
    source_ids: list[str]
    alignment: dict


def export_episode(row: dict, cache_root: Path, out_root: Path | None = None, size: int = 480,
                   max_frames: int | None = None) -> ReplayResult:
    import mujoco
    import pandas as pd
    import robocasa  # noqa: F401  registers the kitchen environments
    import robosuite
    from robosuite.utils.camera_utils import get_real_depth_map

    task, ep = row["task"], int(row["episode"])
    ep_dir = extract_episode(row["tar"], ep, cache_root / task)
    states_full = np.load(ep_dir / "states.npz")["states"]
    states = states_full
    model_xml = gzip.open(ep_dir / "model.xml.gz").read().decode()
    ep_meta = json.loads((ep_dir / "ep_meta.json").read_text())
    env_meta = json.loads((ep_dir / "dataset_meta.json").read_text())["env_args"]
    actions = np.stack(pd.read_parquet(ep_dir / f"episode_{ep:06d}.parquet")["action"].to_numpy())
    T = len(states) if max_frames is None else min(len(states), max_frames)
    states = states[:T]

    kw = dict(env_meta["env_kwargs"], env_name=env_meta["env_name"], has_renderer=False, renderer="mjviewer",
              has_offscreen_renderer=True, use_camera_obs=False)
    env = robosuite.make(**kw)
    _reset_to(env, model_xml, ep_meta, states[0])
    _apply_cam_configs(env.sim, ep_meta.get("cam_configs", {}))
    sim = env.sim
    m, d = sim.model._model, sim.data._data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, size)
    m.vis.global_.offheight = max(m.vis.global_.offheight, size)

    body_names = _body_roots(m)
    body_is_robot = np.array([n.startswith(ROBOT_PREFIXES) for n in body_names])
    body_is_gripper = np.array([n.startswith(GRIPPER_PREFIX) for n in body_names])
    geom_is_robot = body_is_robot[m.geom_bodyid]
    geom_is_gripper = body_is_gripper[m.geom_bodyid]
    kp_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in KEYPOINT_BODIES]
    if min(kp_ids) < 0:
        raise ValueError(f"missing keypoint bodies: {[n for n, i in zip(KEYPOINT_BODIES, kp_ids) if i < 0]}")
    tip_ids = kp_ids[-2:]
    press_geom = -1
    if task in TARGET_GEOM_HINT:
        press_geom = _pressed_geom(sim, states_full, TARGET_GEOM_HINT[task], kp_ids[KEYPOINT_BODIES.index("robot0_right_hand")])
        press_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, press_geom)
        geom_is_obj = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(press_name)
                                for g in range(m.ngeom)])
        obj_body = int(m.geom_bodyid[press_geom])
        tj = -1
        press_radius = float(m.geom_rbound[press_geom]) + PRESS_MARGIN_M
    else:
        tj = _target_joint(m, states_full, task, row["interaction_type"], ep_meta.get("fixture_refs", {}))
        obj_body = int(m.jnt_bodyid[tj])
        geom_is_obj = _subtree(m, obj_body)[m.geom_bodyid]
    fj = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in FINGER_JOINTS]

    cams = row["cameras"]
    cids = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for c, n in cams.items()}
    if min(cids.values()) < 0:
        raise ValueError(f"camera missing in model: {cids}")
    buf = {c: {k: [] for k in ("rgb", "robot", "obj", "kp", "vis", "K", "T")} for c in cams}
    obj_pos, obj_q, contact = [], [], []
    GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
    kp_world_all = []
    for t in range(T):
        sim.set_state_from_flattened(states[t])
        sim.forward()
        kp_w = d.xpos[kp_ids].copy()
        kp_world_all.append(kp_w)
        if press_geom >= 0:
            obj_pos.append(d.geom_xpos[press_geom].copy())
            obj_q.append(0.0)
            c = bool(np.linalg.norm(d.xpos[tip_ids] - d.geom_xpos[press_geom], axis=1).min() < press_radius)
        else:
            obj_pos.append(d.xpos[obj_body].copy())
            obj_q.append(float(d.qpos[m.jnt_qposadr[tj]]) if m.jnt_type[tj] != mujoco.mjtJoint.mjJNT_FREE else 0.0)
            c = False
            for i in range(d.ncon):
                g1, g2 = d.contact[i].geom1, d.contact[i].geom2
                if (geom_is_gripper[g1] and geom_is_obj[g2]) or (geom_is_gripper[g2] and geom_is_obj[g1]):
                    c = True
                    break
        contact.append(c)
        for cam, name in cams.items():
            rgb, depth = sim.render(width=size, height=size, camera_name=name, depth=True)
            if press_geom >= 0:   # button geoms can be invisible; show them for the segmentation pass only
                saved = m.geom_rgba[press_geom].copy(), int(m.geom_group[press_geom])
                m.geom_rgba[press_geom, 3], m.geom_group[press_geom] = 1.0, 1
            seg = sim.render(width=size, height=size, camera_name=name, segmentation=True)
            if press_geom >= 0:
                m.geom_rgba[press_geom], m.geom_group[press_geom] = saved
            rgb, depth, seg = rgb[::-1], get_real_depth_map(sim, depth[::-1]), seg[::-1]
            is_geom = seg[..., 0] == GEOM
            gid = np.where(is_geom, seg[..., 1], 0)
            robot = is_geom & geom_is_robot[gid]
            obj = is_geom & geom_is_obj[gid]
            K, Tcw = _camera_cv(m, d, cids[cam], size, size)
            uv, z = project(kp_w, K, Tcw)
            b = buf[cam]
            b["rgb"].append(rgb)
            b["robot"].append(robot)
            b["obj"].append(obj)
            b["kp"].append(uv)
            b["vis"].append(depth_visible(uv, z, depth, robot))
            b["K"].append(K)
            b["T"].append(Tcw)
    env.close()

    grip_cmd = actions[:T, GRIPPER_ACTION_INDEX] > 0 if len(actions) >= T else np.zeros(T, bool)
    aperture = (states[:, 1 + fj[0]] - states[:, 1 + fj[1]]).astype(np.float32)
    obj_pos = np.asarray(obj_pos)
    slide_or_hinge = tj >= 0 and m.jnt_type[tj] != mujoco.mjtJoint.mjJNT_FREE
    rest = at_rest(obj_pos, 1e-3, np.asarray(obj_q) if slide_or_hinge else None, 5e-3)
    if press_geom >= 0:
        rest = ~np.asarray(contact)
    out_root = out_root or STAGING / "robocasa"
    sids, align = [], {}
    obj_name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, press_geom) if press_geom >= 0
                else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, obj_body))
    for cam, name in cams.items():
        b = buf[cam]
        sid = source_id(task, ep, cam)
        sd = out_root / sid
        write_video(b["rgb"], sd / "source.mp4", FPS)
        robot_m = np.stack(b["robot"])
        obj_m = np.stack(b["obj"])
        save_gt(
            sd / "gt.npz",
            keypoints=np.stack(b["kp"]).astype(np.float32),
            keypoint_visible=np.stack(b["vis"]),
            keypoint_names=np.array(KEYPOINT_BODIES),
            robot_mask=robot_m,
            gripper_closed=grip_cmd,
            gripper_aperture_m=aperture,
            object_mask=obj_m,
            object_centroid=mask_centroid(obj_m),
            contact=np.asarray(contact),
            object_at_rest=rest,
        )
        Ks, Ts = np.stack(b["K"]), np.stack(b["T"])
        np.savez_compressed(sd / "camera.npz", K=Ks, T_world_to_cam=Ts, keypoints_world=np.stack(kp_world_all))
        centers = np.linalg.inv(Ts)[:, :3, 3]
        moving = cam == "wrist" or float(np.linalg.norm(centers - centers[0], axis=1).max()) > 0.01
        rec = SourceRecord(
            source_id=sid, domain="robocasa", tier=row["tier"], embodiment=EMBODIMENT, task=task,
            interaction_type=row["interaction_type"], camera=name.replace("robot0_", ""), camera_moving=bool(moving),
            scene_condition="clean", video_path=str((sd / "source.mp4").resolve()), gt_path=str((sd / "gt.npz").resolve()),
            gt_kind="exact", fps=FPS, num_frames=T, width=size, height=size, robot_description=ROBOT_DESCRIPTION,
            task_sentence=ep_meta.get("lang") or row.get("lang", ""),
            extra={
                "dataset": "RoboCasa365 pretrain/atomic human", "tar": row["tar"], "episode_index": ep,
                "layout_id": row["layout_id"], "style_id": row["style_id"], "subtype": row["subtype"],
                "episode_length": int(len(states_full)),
                "object_body": obj_name, "camera_file": str((sd / "camera.npz").resolve()),
                "states_file": str((ep_dir / "states.npz").resolve()),
                "gripper_closed_from": "commanded gripper action (+1 close)",
                "gripper_aperture_from": "finger joint qpos (q1 - q2), metres",
                "render": f"native simulator replay {size}x{size}, robosuite offscreen",
                "robot_mask_fraction_mean": float(robot_m.mean()),
                "keypoint_visible_fraction": float(np.stack(b["vis"]).mean()),
                "selection_rank": row.get("rank"),
                "object_visible_fraction": float(obj_m.reshape(T, -1).any(1).mean()),
                "contact_fraction": float(np.mean(contact)),
            },
        )
        write_source(rec, sd)
        sids.append(sid)
        align[cam] = {"robot_px": float(robot_m.mean()), "kp_visible": float(np.stack(b["vis"]).mean())}
    return ReplayResult(sids, align)


def write_plan(plan: list[dict], path: Path) -> None:
    dump_json({"dataset": str(ATOMIC), "embodiment": EMBODIMENT, "fps": FPS, "episodes": plan}, path)
