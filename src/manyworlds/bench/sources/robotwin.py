"""RoboTwin 2.0 broad tier: 11 dual-arm configurations x ~20 tasks, one trajectory per feasible cell.

Every source is (re)collected with RoboTwin's expert planner through our own driver, which
reuses RoboTwin's task classes unmodified and records per saved frame: raw colour, raw actor-id
segmentation and depth of the assigned camera, camera K/extrinsics, robot link poses, commanded
gripper values, finger positions and gripper contacts. Homogeneous configurations reuse the
seeds of the published RoboTwin 2.0 episodes (so the trajectory matches a public episode);
heterogeneous pairs use RoboTwin's ``embodiment: [left, right, dis]`` form with a seed search.

Collection needs the ``robotwin-collection-rt13c3c47`` env and a GPU (SAPIEN + cuRobo); run remote.
"""

from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import SourceRecord
from manyworlds.bench.sources.common import (
    STAGING, at_rest, depth_visible, mask_centroid, project, save_gt, stable_hash, write_source, write_video,
)
from manyworlds.bench.sources.pool import is_reserved_for_eval, pool_rule

ROBOTWIN_ROOT = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin"))
UNPACKED = Path(os.path.expandvars("${MANYWORLDS_DATA}/RoboTwin2.0/unpacked"))
RAW = STAGING / "robotwin_raw"
STAGE = STAGING / "robotwin"

# short id -> (RoboTwin asset name, name used in the published data dirs, two-arm spacing dis [m])
EMBODIMENTS = {
    "aloha": ("aloha-agilex", "aloha-agilex", None),
    "franka": ("franka-panda", "franka", 0.8),
    "ur5": ("ur5-wsg", "ur5", 0.8),
    "piper": ("piper", "piper", 0.6),
    "arx": ("ARX-X5", "arx-x5", 0.6),
}
DESCRIPTIONS = {
    "aloha": "AgileX ALOHA dual-arm platform: two 6-DoF arms with parallel grippers on one base",
    "franka": "Franka Panda 7-DoF arm with parallel gripper",
    "ur5": "UR5 6-DoF arm with WSG parallel gripper",
    "piper": "AgileX Piper 6-DoF arm with parallel gripper",
    "arx": "ARX-X5 6-DoF arm with parallel gripper",
}
SINGLE = ["franka", "ur5", "piper", "arx"]
CONFIGS: dict[str, tuple[str, ...]] = {"aloha": ("aloha",)}
CONFIGS.update({f"{e}_{e}": (e, e) for e in SINGLE})
CONFIGS.update({f"{a}_{b}": (a, b) for i, a in enumerate(SINGLE) for b in SINGLE[i + 1:]})

# 20 tasks covering every interaction type; the remaining 30 RoboTwin tasks are the extension set.
TASKS: dict[str, str] = {
    "place_empty_cup": "pick_place", "place_container_plate": "pick_place", "move_can_pot": "pick_place",
    "stack_blocks_two": "pick_place", "place_object_scale": "pick_place",
    "open_laptop": "articulated", "open_microwave": "articulated",
    "click_bell": "fine_contact", "press_stapler": "fine_contact", "turn_switch": "fine_contact",
    "stamp_seal": "fine_contact",
    "lift_pot": "bimanual", "grab_roller": "bimanual", "handover_mic": "bimanual",
    "place_dual_shoes": "bimanual", "handover_block": "bimanual",
    "beat_block_hammer": "other", "shake_bottle": "other", "hanging_mug": "other", "rotate_qrcode": "other",
}
TASK_SUBTYPE = {"beat_block_hammer": "tool_use", "shake_bottle": "in_hand_motion", "hanging_mug": "hanging",
                "rotate_qrcode": "reorientation"}
ART_SUBTYPE = {"door": "revolute_door", "lid": "revolute_lid", "drawer": "prismatic_drawer"}   # robotwin_art kinds
CALIB_TASKS = ["click_bell", "place_empty_cup", "stack_blocks_two", "beat_block_hammer"]
SCENES = ("clean", "randomized")
CAMERAS = ("head", "left", "right")
CAMERA_NAME = {"head": "head_camera", "left": "left_camera", "right": "right_camera"}
CAMERA_TYPE = "Large_D435"         # 640 x 480, fovy 37 (RoboTwin's D435 at 2x)
SAVE_FREQ = 15
FPS = 250.0 / SAVE_FREQ
MAX_SEED_TRIES = 12


def embodiment_arg(config: str) -> list:
    parts = CONFIGS[config]
    if parts == ("aloha",):
        return [EMBODIMENTS["aloha"][0]]
    a, b = parts
    dis = round((EMBODIMENTS[a][2] + EMBODIMENTS[b][2]) / 2, 3)
    return [EMBODIMENTS[a][0], EMBODIMENTS[b][0], dis]


def is_heterogeneous(config: str) -> bool:
    p = CONFIGS[config]
    return len(p) == 2 and p[0] != p[1]


def published_dir(config: str, task: str, scene: str) -> Path | None:
    """Published episodes exist for aloha and the four homogeneous pairs only."""
    if is_heterogeneous(config):
        return None
    data_name = EMBODIMENTS[CONFIGS[config][0]][1]
    d = UNPACKED / task / f"{data_name}_{'clean_50' if scene == 'clean' else 'randomized_500'}"
    return d if (d / "seed.txt").exists() else None


def published_seeds(config: str, task: str, scene: str) -> list[tuple[str, int]]:
    """[(episode_id, seed)] of published episodes reserved for evaluation, in stable-hash order."""
    d = published_dir(config, task, scene)
    if d is None:
        return []
    seeds = [int(s) for s in (d / "seed.txt").read_text().split()]
    eps = [(f"{task}/{d.name}/episode{k}", s) for k, s in enumerate(seeds)]
    eps = [e for e in eps if is_reserved_for_eval("robotwin", e[0])]
    return sorted(eps, key=lambda e: stable_hash(e[0]))


def cell_assignment(ci: int, ti: int) -> tuple[str, str]:
    """Scene alternates and cameras rotate along both axes, so every config and every task sees
    both scene conditions and all three cameras."""
    return SCENES[(ci + ti) % 2], CAMERAS[(ci + ti) % 3]


def build_plan() -> list[dict]:
    """One eval job per (config, task) cell + two calibration jobs per config."""
    jobs = []
    for ci, config in enumerate(CONFIGS):
        for ti, task in enumerate(TASKS):
            scene, cam = cell_assignment(ci, ti)
            jobs.append(_job(config, task, scene, cam, "broad", rank=0))
        calib = [t for t in CALIB_TASKS]
        for k in range(2):
            scene = SCENES[k]
            jobs.append(_job(config, calib[(ci + k) % len(calib)], scene, "head", "calibration", rank=1 + k,
                             cameras=list(CAMERAS)))
    return jobs


def _job(config: str, task: str, scene: str, cam: str, tier: str, rank: int, cameras: list[str] | None = None) -> dict:
    pub = published_seeds(config, task, scene)
    base = 100_000 + stable_hash(f"robotwin:{config}:{task}:{scene}:{rank}") % 800_000
    if pub:
        pick = pub[min(rank, len(pub) - 1)]
        seeds, origin = [pick[1]] + [s for _, s in pub if s != pick[1]][:MAX_SEED_TRIES - 1], pick[0]
    else:
        seeds, origin = list(range(base, base + MAX_SEED_TRIES)), None
    return {
        "job_id": f"{config}-{task}-{scene}-{tier}{rank}", "config": config, "embodiment": embodiment_arg(config),
        "task": task, "interaction_type": TASKS[task], "scene": scene, "camera": cam,
        "cameras": cameras or [cam], "tier": tier, "rank": rank, "seeds": seeds,
        "published_episode": origin, "published_dir": str(published_dir(config, task, scene) or ""),
        "heterogeneous": is_heterogeneous(config),
        "pool_rule": pool_rule("robotwin") if origin else "new_collection",
    }


def source_id(job: dict, cam: str) -> str:
    if job.get("art"):
        return f"rt-{job['config']}-{job['task']}-pm{job['art']['model_id']}-{job['scene']}-art{job['rank']}-{cam}"
    return f"rt-{job['config']}-{job['task']}-{job['scene']}-{'cal' if job['tier'] == 'calibration' else 'ev'}{job['rank']}-{cam}"


def task_args(job: dict, save_path: Path) -> dict:
    """RoboTwin run args for one job (demo_clean / demo_randomized + our overrides)."""
    import yaml

    base = "demo_clean" if job["scene"] == "clean" else "demo_randomized"
    args = yaml.safe_load((ROBOTWIN_ROOT / "task_config" / f"{base}.yml").read_text())
    args.update(
        task_name=job["task"], task_config=f"w4_{base}", embodiment=job["embodiment"], episode_num=1,
        save_freq=SAVE_FREQ, render_freq=0, collect_data=True, use_seed=False, clear_cache_freq=1,
        save_path=str(save_path),
    )
    args["camera"] = dict(args["camera"], head_camera_type=CAMERA_TYPE, wrist_camera_type=CAMERA_TYPE,
                          collect_head_camera=True, collect_wrist_camera=True)
    args["data_type"] = dict(args["data_type"], rgb=True, depth=False, pointcloud=False, third_view=False,
                             mesh_segmentation=False, actor_segmentation=False, endpose=True, qpos=True)
    return args


# --------------------------------------------------------------------------- in-simulator recording

class FrameRecorder:
    """Hooked after RoboTwin's ``_take_picture`` (i.e. on every saved frame)."""

    def __init__(self, env, cameras: list[str]):
        self.env, self.cameras, self.frames = env, cameras, []
        robot = env.robot
        self.arms = {"left": (robot.left_entity, robot.left_arm_joints, robot.left_gripper),
                     "right": (robot.right_entity, robot.right_arm_joints, robot.right_gripper)}
        self.kp_links, self.kp_names = [], []
        for arm, (entity, joints, gripper) in self.arms.items():
            links = [entity.get_links()[0]] if CONFIGS_IS_SEPARATE(env) or arm == "left" else []
            links += [j.get_child_link() for j in joints]
            links += [g[0].get_child_link() for g in gripper[:2]]
            for ln in links:
                self.kp_links.append(ln)
                self.kp_names.append(f"{arm}:{ln.get_name()}")
        self.finger_links = {arm: [g[0].get_child_link() for g in gripper[:2]] for arm, (_, _, gripper) in self.arms.items()}
        robot_entities = set()
        for entity, _, _ in self.arms.values():
            for ln in entity.get_links():
                robot_entities.add(ln.entity.per_scene_id)
        self.robot_ids = np.array(sorted(robot_entities), np.int64)
        grip_names = set(robot.gripper_name)
        for arm, (entity, _, _) in self.arms.items():
            for ln in entity.get_links():
                if ln.get_name() in grip_names or ln in sum(self.finger_links.values(), []):
                    grip_names.add(ln.get_name())
        self.gripper_link_names = grip_names
        self.robot_link_names = {ln.get_name() for e, _, _ in self.arms.values() for ln in e.get_links()}
        # realised finger opening: two finger joints per arm, measured from their closed (val=0) targets
        self.finger_q = {}
        for arm, (entity, _, gripper) in self.arms.items():
            active = entity.get_active_joints()
            scale0 = (robot.left_gripper_scale if arm == "left" else robot.right_gripper_scale)[0]
            spec = []
            for joint, mult, bias in gripper[:2]:
                idx = next(i for i, j in enumerate(active) if j is joint or j.get_name() == joint.get_name())
                prismatic = "prismatic" in str(joint.type).lower()
                lo, hi = np.asarray(joint.get_limits(), np.float64).reshape(-1)[:2]
                spec.append((idx, float(np.clip(mult * scale0 + bias, lo, hi)), prismatic))
            self.finger_q[arm] = (entity, spec)

    def camera_obj(self, cam: str):
        c = self.env.cameras
        if cam == "left":
            return c.left_camera
        if cam == "right":
            return c.right_camera
        return dict(zip(c.static_camera_name, c.static_camera_list))[CAMERA_NAME[cam]]

    def __call__(self) -> None:
        env = self.env
        env._update_render()
        env.cameras.update_picture()
        rec = {"cams": {}}
        rec["joint_action"] = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(),
                                       np.float64)
        for cam in self.cameras:
            camera = self.camera_obj(cam)
            rgba = camera.get_picture("Color")
            seg = camera.get_picture("Segmentation")[..., 1].astype(np.int32)
            pos = camera.get_picture("Position")
            rec["cams"][cam] = {
                "rgb": (np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8), "seg": seg,
                "depth": (-pos[..., 2]).astype(np.float32),
                "K": np.asarray(camera.get_intrinsic_matrix(), np.float64),
                "E": np.asarray(camera.get_extrinsic_matrix(), np.float64),
            }
        rec["kp_world"] = np.array([ln.get_entity_pose().p for ln in self.kp_links], np.float64)
        rec["grip_cmd"] = np.array([env.robot.left_gripper_val, env.robot.right_gripper_val], np.float64)
        rec["fingers"] = {a: np.array([ln.get_entity_pose().p for ln in ls], np.float64) for a, ls in self.finger_links.items()}
        ap = []
        for arm in ("left", "right"):
            entity, spec = self.finger_q[arm]
            q = entity.get_qpos()
            ap.append(sum(abs(float(q[i]) - closed) for i, closed, _ in spec) if all(p for _, _, p in spec) else np.nan)
        rec["aperture"] = np.array(ap, np.float64)
        contacts = set()
        for c in env.scene.get_contacts():
            n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
            if n0 in self.gripper_link_names and n1 not in self.robot_link_names:
                contacts.add(n1)
            elif n1 in self.gripper_link_names and n0 not in self.robot_link_names:
                contacts.add(n0)
        rec["contacts"] = sorted(contacts)
        rec["entities"] = {e.name: (int(e.per_scene_id), np.asarray(e.get_pose().p, np.float64))
                           for e in env.scene.get_entities() if e.per_scene_id not in set(self.robot_ids.tolist())}
        if hasattr(env, "w4_art_state"):
            rec["art_qpos"] = env.w4_art_state()["qpos"]
        self.frames.append(rec)

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"kp_world": np.stack([f["kp_world"] for f in self.frames]),
                  "grip_cmd": np.stack([f["grip_cmd"] for f in self.frames]),
                  "joint_action": np.stack([f["joint_action"] for f in self.frames]),
                  "aperture": np.stack([f["aperture"] for f in self.frames]),
                  "robot_ids": self.robot_ids}
        for a in ("left", "right"):
            arrays[f"fingers_{a}"] = np.stack([f["fingers"][a] for f in self.frames])
        if "art_qpos" in self.frames[0]:
            arrays["art_qpos"] = np.stack([f["art_qpos"] for f in self.frames])
        for cam in self.cameras:
            for k in ("rgb", "seg", "depth", "K", "E"):
                arrays[f"{cam}_{k}"] = np.stack([f["cams"][cam][k] for f in self.frames])
            if arrays[f"{cam}_seg"].max() < 32767:
                arrays[f"{cam}_seg"] = arrays[f"{cam}_seg"].astype(np.int16)
        names = sorted({n for f in self.frames for n in f["entities"]})
        ids = {n: next(f["entities"][n][0] for f in self.frames if n in f["entities"]) for n in names}
        arrays["entity_pos"] = np.stack([[f["entities"].get(n, (0, np.full(3, np.nan)))[1] for n in names]
                                         for f in self.frames])
        np.savez_compressed(path, **arrays)
        meta = dict(meta, kp_names=self.kp_names, entity_names=names, entity_ids=[ids[n] for n in names],
                    contacts=[f["contacts"] for f in self.frames], cameras=self.cameras, fps=FPS)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


SEED_TIMEOUT_S, COLLECT_TIMEOUT_S = 600, 900   # a normal seed plans in 1-6 min; runaway planner loops never end
SEARCH_BUDGET_S = 1800
MAX_RENDER_HANGS = 3


class JobTimeout(BaseException):
    """BaseException so RoboTwin's internal `except Exception` retry loops cannot swallow it."""


class _time_limit:
    """SIGALRM-based wall-clock limit (fires between Python bytecodes, i.e. between sim steps)."""

    def __init__(self, seconds: int):
        self.seconds = seconds

    def __enter__(self):
        import signal

        def _raise(signum, frame):
            raise JobTimeout(f"exceeded {self.seconds}s")

        self.old = signal.signal(signal.SIGALRM, _raise)
        signal.alarm(self.seconds)

    def __exit__(self, *exc):
        import signal

        signal.alarm(0)
        signal.signal(signal.SIGALRM, self.old)
        return False


def CONFIGS_IS_SEPARATE(env) -> bool:
    return env.robot.left_entity is not env.robot.right_entity


def full_task_args(job: dict, save_path: Path) -> dict:
    """task_args plus the embodiment fields script.collect_data would fill in."""
    import importlib

    args = task_args(job, save_path)
    cs = importlib.import_module("script.collect_data")
    emb_cfg = __import__("yaml").safe_load((ROBOTWIN_ROOT / "task_config" / "_embodiment_config.yml").read_text())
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


def run_job(job: dict, raw_root: Path = RAW) -> dict:
    """Seed search (expert planner) then data collection with the recorder attached.
    Must run with cwd = ROBOTWIN_ROOT inside the RoboTwin env."""
    import importlib
    import os
    import time

    save_path = raw_root / job["job_id"]
    out = save_path / "w4_frames.npz"
    if out.exists() and out.with_suffix(".json").exists():
        return {**json.loads(out.with_suffix(".json").read_text()), "cached": True}
    args = full_task_args(job, save_path)
    cs = importlib.import_module("script.collect_data")
    os.makedirs(save_path, exist_ok=True)
    # SIGALRM cannot interrupt native (SAPIEN / planner) code; this hard watchdog dumps stacks and exits.
    import faulthandler
    faulthandler.dump_traceback_later(SEARCH_BUDGET_S + SEED_TIMEOUT_S + COLLECT_TIMEOUT_S, exit=True)
    if job.get("art"):                     # PartNet-Mobility articulated extension (robotwin_art)
        from manyworlds.bench.sources import robotwin_art as ra
        ra.prepare_asset(job["art"]["model_id"])
        env = ra.make_task_class()()
        env.w4_inst = job["art"]
    else:
        env = cs.class_decorator(job["task"])
    tried, seed, t0 = [], None, time.time()
    # seeds whose replay deadlocked inside SAPIEN take_picture (the watchdog killed the worker)
    hang_file = save_path / "w4_render_hang.json"
    hung = json.loads(hang_file.read_text()) if hang_file.exists() else []
    tried += [{"seed": s, "ok": False, "error": "render hang in SAPIEN take_picture"} for s in hung]
    if len(hung) >= MAX_RENDER_HANGS:
        faulthandler.cancel_dump_traceback_later()
        result = {"job": job, "tried": tried, "seed": None, "plan_seconds": 0.0}
        (save_path / "w4_infeasible.json").write_text(json.dumps(result, indent=1))
        return {**result, "ok": False}
    args["need_plan"], args["save_data"] = True, False
    for s in job["seeds"]:
        if s in hung:
            continue
        ok, err = False, ""
        try:
            with _time_limit(SEED_TIMEOUT_S):
                env.setup_demo(now_ep_num=0, seed=s, **args)
                env.play_once()
                ok = bool(env.plan_success and env.check_success())
            if ok:
                env.save_traj_data(0)
        except (Exception, JobTimeout) as e:  # planner / instability / timeout failures count as a failed seed
            err = repr(e)[:200]
        try:
            env.close_env()
        except Exception:
            pass
        tried.append({"seed": s, "ok": ok, "error": err})
        if getattr(env, "w4_trace", None) is not None:
            tried[-1]["trace"] = [list(t) for t in env.w4_trace]
            env.w4_trace = None
        if ok:
            seed = s
            break
        if time.time() - t0 > SEARCH_BUDGET_S:
            tried.append({"seed": None, "ok": False, "error": f"seed-search budget {SEARCH_BUDGET_S}s exhausted"})
            break
    result = {"job": job, "tried": tried, "seed": seed, "plan_seconds": round(time.time() - t0, 1)}
    if seed is None:
        faulthandler.cancel_dump_traceback_later()
        (save_path / "w4_infeasible.json").write_text(json.dumps(result, indent=1))
        return {**result, "ok": False}
    faulthandler.dump_traceback_later(COLLECT_TIMEOUT_S + 300, exit=True)
    hang_file.write_text(json.dumps(hung + [seed]))   # reverted below unless the replay never returns
    args.update(need_plan=False, save_data=True, render_freq=0)
    env.setup_demo(now_ep_num=0, seed=seed, **args)
    traj = env.load_tran_data(0)
    args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
    env.set_path_lst(args)
    recorder = FrameRecorder(env, job["cameras"])
    env._take_picture = recorder          # replaces RoboTwin's pkl/hdf5 saving for this episode
    with _time_limit(COLLECT_TIMEOUT_S):
        info = env.play_once()
    hang_file.write_text(json.dumps(hung))
    success = bool(env.check_success())
    instruction = ""
    try:
        instruction = env.get_instruction() or ""
    except Exception:
        pass
    env.close_env(clear_cache=True)
    if hasattr(env, "w4_meta"):
        result["articulation"] = env.w4_meta
    meta = {**result, "ok": success, "scene_info": info, "instruction": instruction,
            "collect_seconds": round(time.time() - t0, 1), "n_frames": len(recorder.frames)}
    recorder.save(out, meta)
    faulthandler.cancel_dump_traceback_later()
    return meta


# --------------------------------------------------------------------------- GT export (CPU, no SAPIEN)

SCENE_ENTITY = ("table", "wall", "ground", "floor", "camera", "light", "")


def _is_scene(name: str) -> bool:
    n = name.lower()
    return n in SCENE_ENTITY or any(n.startswith(s) for s in SCENE_ENTITY if s)


def pick_object(meta: dict, entity_pos: np.ndarray) -> int | None:
    """Index into meta['entity_names'] of the manipulated object: most gripper-contacted non-scene
    entity; if nothing is contacted, the most displaced one."""
    names = meta["entity_names"]
    counts = np.zeros(len(names))
    for frame in meta["contacts"]:
        for n in frame:
            if n in names and not _is_scene(n):
                counts[names.index(n)] += 1
    if counts.max() > 0:
        return int(counts.argmax())
    disp = np.nan_to_num(np.linalg.norm(entity_pos - entity_pos[:1], axis=-1), nan=0.0).max(0)
    disp[[i for i, n in enumerate(names) if _is_scene(n)]] = 0
    return int(disp.argmax()) if disp.max() > 5e-3 else None


def task_sentence(task: str) -> str:
    """RoboTwin's own task description (``description/task_instruction/<task>.json``), placeholders unwrapped."""
    p = ROBOTWIN_ROOT / "description" / "task_instruction" / f"{task}.json"
    try:
        text = json.loads(p.read_text())["full_description"]
    except (OSError, KeyError, ValueError):
        text = task.replace("_", " ")
    text = text.replace("<", "").replace(">", "").strip()
    return text[:1].upper() + text[1:]


def export_job(job: dict, raw_root: Path = RAW, out_root: Path = STAGE) -> list[str]:
    raw = raw_root / job["job_id"] / "w4_frames.npz"
    meta = json.loads(raw.with_suffix(".json").read_text())
    if not meta.get("ok"):
        return []
    z = np.load(raw)
    T = len(z["kp_world"])
    art = meta.get("articulation")
    if art:   # the manipulated object is the articulated part itself
        oi = meta["entity_names"].index(art["link"]) if art["link"] in meta["entity_names"] else None
    else:
        oi = pick_object(meta, z["entity_pos"])
    obj_name = meta["entity_names"][oi] if oi is not None else None
    obj_id = meta["entity_ids"][oi] if oi is not None else -1
    contact = np.array([obj_name in c for c in meta["contacts"]], bool) if obj_name else np.zeros(T, bool)
    if art:   # a hinged link's origin sits on its axis, so rest comes from the joint, not the link position
        jq = z["art_qpos"][:, art["joint_index"]]
        tol = 2e-3 if art["joint_type"] == "revolute" else 5e-4
        rest = np.r_[True, np.abs(np.diff(jq)) < tol]
    else:
        rest = at_rest(z["entity_pos"][:, oi], 1e-3) if oi is not None else np.ones(T, bool)
    grip_cmd = z["grip_cmd"].astype(np.float32)
    aperture = z["aperture"].astype(np.float32)
    single = CONFIGS[job["config"]] == ("aloha",)
    emb = "+".join(EMBODIMENTS[e][0] for e in CONFIGS[job["config"]]) if not single else EMBODIMENTS["aloha"][0]
    desc = DESCRIPTIONS["aloha"] if single else \
        f"left arm: {DESCRIPTIONS[CONFIGS[job['config']][0]]}; right arm: {DESCRIPTIONS[CONFIGS[job['config']][1]]}"
    sids = []
    for cam in job["cameras"]:
        sid = source_id(job, cam)
        sd = out_root / sid
        sd.mkdir(parents=True, exist_ok=True)
        rgb, seg, depth = z[f"{cam}_rgb"], z[f"{cam}_seg"], z[f"{cam}_depth"]
        K = z[f"{cam}_K"]
        E = np.tile(np.eye(4), (T, 1, 1))
        E[:, :3, :] = z[f"{cam}_E"][:, :3, :4]
        H, W = rgb.shape[1:3]
        robot_m = np.isin(seg, z["robot_ids"])
        obj_m = seg == obj_id if obj_id >= 0 else np.zeros_like(robot_m)
        kp, vis = [], []
        for t in range(T):
            uv, zc = project(z["kp_world"][t], K[t], E[t])
            kp.append(uv)
            vis.append(depth_visible(uv, zc, depth[t], robot_m[t]))
        write_video(rgb, sd / "source.mp4", FPS)
        save_gt(sd / "gt.npz", keypoints=np.stack(kp).astype(np.float32), keypoint_visible=np.stack(vis),
                keypoint_names=np.array(meta["kp_names"]), robot_mask=robot_m, gripper_closed=grip_cmd < 0.5,
                gripper_aperture_m=aperture, object_mask=obj_m, object_centroid=mask_centroid(obj_m),
                contact=contact, object_at_rest=rest)
        np.savez_compressed(sd / "camera.npz", K=K, T_world_to_cam=E, keypoints_world=z["kp_world"])
        art_extra = {}
        if art:
            art_extra = export_articulation(sd / "articulation.npz", art, z["art_qpos"], obj_m, contact)
            art_extra["articulation_file"] = str((sd / "articulation.npz").resolve())
        centers = np.linalg.inv(E)[:, :3, 3]
        moving = cam != "head" or float(np.linalg.norm(centers - centers[0], axis=1).max()) > 0.01
        rec = SourceRecord(
            source_id=sid, domain="robotwin", tier=job["tier"], embodiment=emb, task=job["task"],
            interaction_type=job["interaction_type"], camera=CAMERA_NAME[cam], camera_moving=bool(moving),
            scene_condition="clean" if job["scene"] == "clean" else "randomized",
            video_path=str((sd / "source.mp4").resolve()), gt_path=str((sd / "gt.npz").resolve()),
            gt_kind="exact", fps=FPS, num_frames=T, width=W, height=H, robot_description=desc,
            task_sentence=meta.get("instruction") or task_sentence(job["task"]),
            extra={
                "config": job["config"], "heterogeneous": job["heterogeneous"], "embodiment_arg": job["embodiment"],
                "seed": meta["seed"], "seeds_tried": len(meta["tried"]), "published_episode": job["published_episode"],
                "pool_rule": job["pool_rule"],
                "subtype": ART_SUBTYPE[art["kind"]] if art else TASK_SUBTYPE.get(job["task"], job["interaction_type"]),
                "object_entity": obj_name, "camera_file": str((sd / "camera.npz").resolve()),
                "raw_frames": str(raw.resolve()),
                "gripper_closed_from": "commanded normalized gripper value < 0.5 (left, right)",
                "gripper_aperture_from": "finger joint qpos from closed limit, metres (left, right)",
                "render": f"RoboTwin 2.0 SAPIEN {CAMERA_TYPE} {W}x{H}, expert planner (cuRobo)",
                "robot_mask_fraction_mean": float(robot_m.mean()),
                "robot_visible": bool(robot_m.mean() >= ROBOT_VISIBLE_MIN),
                "keypoint_visible_fraction": float(np.stack(vis).mean()),
                "object_visible_fraction": float(obj_m.reshape(T, -1).any(1).mean()),
                "contact_fraction": float(contact.mean()),
                **art_extra,
            },
        )
        write_source(rec, sd)
        sids.append(sid)
    return sids


ROBOT_VISIBLE_MIN = 0.005   # mean robot-pixel fraction; idle-arm wrist views fall below and skip robot metrics


def export_articulation(path: Path, art: dict, art_qpos: np.ndarray, part_mask: np.ndarray,
                        contact: np.ndarray) -> dict:
    """Side file for articulated sources (gt.npz keys are fixed): packed part mask, per-frame part bbox
    (x0, y0, x1, y1; NaN when invisible) for SAM box prompts, joint state and opening from closed."""
    T, H, W = part_mask.shape
    bbox = np.full((T, 4), np.nan, np.float32)
    for t in range(T):
        ys, xs = np.nonzero(part_mask[t])
        if len(xs):
            bbox[t] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    ji = art["joint_index"]
    opening = ((art_qpos[:, ji] - art["closed_q"][ji]) * art["open_sign"]).astype(np.float32)
    np.savez_compressed(
        path, part_mask=np.packbits(part_mask, axis=-1), masks_packed_width=np.int32(W), part_bbox=bbox,
        part_centroid=mask_centroid(part_mask).astype(np.float32), joint_qpos=art_qpos[:, ji].astype(np.float32),
        opening=opening, all_qpos=art_qpos.astype(np.float32), joint_names=np.array(art["joint_names"]),
        joint_limits=np.asarray(art["limits"], np.float32), contact_part=contact)
    return {"articulation": {k: art[k] for k in ("model_id", "category", "kind", "joint", "link", "joint_type",
                                                  "init_opening", "success_opening", "scale")},
            "opening_final": float(opening[-1]), "opening_max": float(opening.max()),
            "opening_unit": "rad" if art["joint_type"] == "revolute" else "m",
            "part_visible_fraction": float(np.isfinite(bbox[:, 0]).mean())}
