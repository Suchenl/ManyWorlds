"""Realism training pool: real robot videos (label 1) vs simulator renders (label 0).

Eval-source hold-out rule (shared with W4, do not change without a handoff note):
    u = int(sha256(f"{domain}:{episode_key}").hexdigest()[:8], 16) / 2**32
    reserved_for_eval  <=>  u < RESERVE_FRACTION
Episode keys:
    droid        "episode_000045"                              (lerobot episode_index, all cameras)
    robomind2    "<task>/<episode_dir>"                        e.g. "place_green_apple_on_left_shelf_middle_layer/0926_091126"
    robotwin     "<task>/<config>/episode<N>"                  e.g. "adjust_bottle/aloha-agilex_clean_50/episode0"
    robocasa365  "<source_prefix>/<source_episode_index>"      (RoboCasa365 lerobot v3; reserved as a precaution)
Reserved episodes never enter the pool; W4 must pick evaluation sources only from them.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RESERVE_FRACTION = 0.35
HOLDOUT_FRACTION = 0.2
RESERVED_DOMAINS = ("droid", "robomind2", "robotwin", "robocasa365")

ROBOTICS = os.path.expandvars("${MANYWORLDS_DATA}")
DROID_ROOT = f"{ROBOTICS}/droid_1000"
ROBOMIND2_ROOT = f"{ROBOTICS}/RoboMIND2.0/RoboMIND2.0-Tianyi-mobile/data/tienyi_mobile"
AGIBOT_ROOT = f"{ROBOTICS}/AgiBotWorld-Beta-slice/observations"
BRIDGE_ROOT = f"{ROBOTICS}/BridgeDataV2-slice/bridge_data_v2"
ROBOTWIN_ROOT = f"{ROBOTICS}/RoboTwin2.0/unpacked"
ROBOCASA365_ROOT = f"{ROBOTICS}/RoboCasa365_lerobot/v3.0/pretrain/atomic_full_hf_ember"
LIBERO_ROOT = os.path.expandvars("${MANYWORLDS_DATA}/libero-logic/datasets")


def unit_hash(domain: str, key: str, salt: str = "") -> float:
    h = hashlib.sha256(f"{salt}{domain}:{key}".encode()).hexdigest()[:8]
    return int(h, 16) / 2**32


def is_reserved_for_eval(domain: str, episode_key: str) -> bool:
    return domain in RESERVED_DOMAINS and unit_hash(domain, episode_key) < RESERVE_FRACTION


def probe_split(entry_id: str) -> str:
    return "holdout" if unit_hash("split", entry_id, salt="probe:") < HOLDOUT_FRACTION else "train"


@dataclass
class PoolEntry:
    id: str
    label: int                      # 1 = real camera footage, 0 = simulator render
    source: str                     # dataset name
    embodiment: str
    embodiment_family: str          # single_arm | bimanual | mobile_single_arm | mobile_bimanual
    scene_type: str
    simulator: str | None
    episode_key: str
    camera: str
    locator: dict[str, Any]         # how io.read_frames finds the frames
    native_fps: float
    split: str = "train"
    extra: dict[str, Any] = field(default_factory=dict)


def _pick(keys: list[str], domain: str, n: int) -> list[str]:
    return sorted(keys, key=lambda k: unit_hash(domain, k, salt="pick:"))[:n]


def droid_entries(n: int) -> tuple[list[PoolEntry], list[str]]:
    vids = sorted(glob.glob(f"{DROID_ROOT}/videos/chunk-*/observation.images.exterior_1_left/episode_*.mp4"))
    keys = [Path(v).stem for v in vids]
    reserved = [k for k in keys if is_reserved_for_eval("droid", k)]
    free = {k: v for k, v in zip(keys, vids) if not is_reserved_for_eval("droid", k)}
    out = []
    for k in _pick(list(free), "droid", n):
        cam = "exterior_1_left" if unit_hash("droid", k, salt="cam:") < 0.5 else "exterior_2_left"
        path = free[k].replace("exterior_1_left", cam)
        out.append(PoolEntry(f"droid/{k}/{cam}", 1, "droid", "franka", "single_arm", "home_lab", None, k, cam,
                             {"kind": "mp4", "path": path}, 15.0))
    return out, reserved


def robomind2_entries(n: int) -> tuple[list[PoolEntry], list[str]]:
    files = sorted(glob.glob(f"{ROBOMIND2_ROOT}/*/success_episodes/*/data/trajectory.hdf5"))
    key_of = {f: f"{Path(f).parents[3].name}/{Path(f).parents[1].name}" for f in files}
    reserved = [k for k in key_of.values() if is_reserved_for_eval("robomind2", k)]
    free = {k: f for f, k in key_of.items() if not is_reserved_for_eval("robomind2", k)}
    out = [PoolEntry(f"robomind2/{k}/camera_top", 1, "robomind2", "tianyi", "mobile_bimanual", "shelf", None, k,
                     "camera_top", {"kind": "h5_jpeg", "path": free[k],
                                    "dataset": "camera_observations/color_images/camera_top",
                                    "timestamps": "camera_observations/timestamp"}, 16.0)
           for k in _pick(list(free), "robomind2", n)]
    return out, reserved


def agibot_entries(n: int) -> list[PoolEntry]:
    vids = sorted(glob.glob(f"{AGIBOT_ROOT}/*/*/videos/head_color.mp4"))
    by_key = {f"{Path(v).parents[2].name}/{Path(v).parents[1].name}": v for v in vids}
    return [PoolEntry(f"agibot/{k}/head_color", 1, "agibot_world", "genie1", "mobile_bimanual", "home_retail", None, k,
                      "head_color", {"kind": "mp4", "path": by_key[k]}, 30.0)
            for k in _pick(list(by_key), "agibot", n)]


def bridge_entries(n: int) -> list[PoolEntry]:
    dirs = sorted(glob.glob(f"{BRIDGE_ROOT}/*/*/*/*/raw/traj_group*/traj*/images0"))
    by_key = {str(Path(d).parent.relative_to(BRIDGE_ROOT)): d for d in dirs}
    return [PoolEntry(f"bridge/{k}/images0", 1, "bridge_v2", "widowx", "single_arm", "toy_kitchen", None, k, "images0",
                      {"kind": "image_dir", "path": by_key[k], "pattern": "im_*.jpg"}, 5.0)
            for k in _pick(list(by_key), "bridge", n)]


OPENX_META = {  # dataset -> (embodiment, family, scene)
    "fractal20220817_data": ("google_robot", "mobile_single_arm", "office_kitchen"),
    "jaco_play": ("jaco", "single_arm", "toy_kitchen"),
    "viola": ("franka", "single_arm", "tabletop"),
    "berkeley_cable_routing": ("franka", "single_arm", "tabletop"),
}


def openx_entries(export_root: str | Path, n_per: dict[str, int]) -> list[PoolEntry]:
    """Frames exported by scripts/bench_realism_export_openx.py into <export_root>/<dataset>/<episode>/*.jpg."""
    out = []
    for ds, n in n_per.items():
        dirs = sorted(d for d in glob.glob(f"{export_root}/{ds}/ep*") if os.path.isdir(d))
        by_key = {Path(d).name: d for d in dirs}
        emb, fam, scene = OPENX_META[ds]
        fps = float(json.loads(Path(f"{export_root}/{ds}/meta.json").read_text()).get("fps", 10)) if Path(f"{export_root}/{ds}/meta.json").exists() else 10.0
        for k in _pick(list(by_key), f"openx/{ds}", n):
            out.append(PoolEntry(f"openx/{ds}/{k}", 1, f"openx_{ds}", emb, fam, scene, None, k, "image",
                                 {"kind": "image_dir", "path": by_key[k], "pattern": "*.jpg"}, fps))
    return out


ROBOTWIN_EMB = {"aloha-agilex": "aloha_agilex", "arx-x5": "arx_x5", "franka": "franka_dual", "ur5": "ur5_dual"}


def robotwin_entries(n_per_config: int) -> tuple[list[PoolEntry], dict[str, list[int]]]:
    """n_per_config episodes per (embodiment, clean|randomized), spread over tasks."""
    reserved: dict[str, list[int]] = {}
    free_by_cfg: dict[str, list[tuple[str, str]]] = {}
    for task_dir in sorted(glob.glob(f"{ROBOTWIN_ROOT}/*")):
        task = Path(task_dir).name
        for cfg_dir in sorted(glob.glob(f"{task_dir}/*_*")):
            cfg = Path(cfg_dir).name
            if not os.path.isdir(f"{cfg_dir}/data"):
                continue
            eps = sorted(int(m.group(1)) for f in os.listdir(f"{cfg_dir}/data") if (m := re.match(r"episode(\d+)\.hdf5$", f)))
            res = []
            for e in eps:
                key = f"{task}/{cfg}/episode{e}"
                if is_reserved_for_eval("robotwin", key):
                    res.append(e)
                else:
                    free_by_cfg.setdefault(cfg, []).append((key, f"{cfg_dir}/data/episode{e}.hdf5"))
            reserved[f"{task}/{cfg}"] = res
    out = []
    for cfg, items in sorted(free_by_cfg.items()):
        emb_raw, cond = cfg.rsplit("_", 2)[0], cfg.rsplit("_", 2)[1]
        path_of = dict(items)
        # round-robin over tasks so every task is represented
        by_task: dict[str, list[str]] = {}
        for k in _pick(list(path_of), f"robotwin/{cfg}", len(path_of)):
            by_task.setdefault(k.split("/")[0], []).append(k)
        chosen: list[str] = []
        while len(chosen) < n_per_config and any(by_task.values()):
            for t in sorted(by_task):
                if by_task[t] and len(chosen) < n_per_config:
                    chosen.append(by_task[t].pop(0))
        for k in chosen:
            out.append(PoolEntry(f"robotwin/{k}/head_camera", 0, "robotwin2", ROBOTWIN_EMB.get(emb_raw, emb_raw), "bimanual",
                                 "tabletop", "sapien_robotwin", k, "head_camera",
                                 {"kind": "h5_jpeg", "path": path_of[k], "dataset": "observation/head_camera/rgb"}, 15.0,
                                 extra={"condition": cond}))
    return out, reserved


def robocasa365_entries(n: int) -> tuple[list[PoolEntry], list[str]]:
    import pandas as pd

    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROBOCASA365_ROOT}/meta/episodes/*/*.parquet"))])
    rows = {f"{r['source_prefix']}/{r['source_episode_index']}": r for _, r in meta.iterrows()}
    reserved = [k for k in rows if is_reserved_for_eval("robocasa365", k)]
    free = [k for k in rows if not is_reserved_for_eval("robocasa365", k)]
    out = []
    for k in _pick(free, "robocasa365", n):
        r = rows[k]
        cam = "robot0_agentview_left" if unit_hash("robocasa365", k, salt="cam:") < 0.5 else "robot0_agentview_right"
        vk = f"videos/observation.images.{cam}"
        path = f"{ROBOCASA365_ROOT}/videos/observation.images.{cam}/chunk-{int(r[vk + '/chunk_index']):03d}/file-{int(r[vk + '/file_index']):03d}.mp4"
        out.append(PoolEntry(f"robocasa365/{k}/{cam}", 0, "robocasa365", "panda_omron", "mobile_single_arm", "kitchen",
                             "mujoco_robocasa", k, cam,
                             {"kind": "mp4", "path": path, "start": float(r[vk + "/from_timestamp"]),
                              "end": float(r[vk + "/to_timestamp"])}, 20.0,
                             extra={"task": k.split("/")[2] if k.count("/") >= 3 else k}))
    return out, reserved


LIBERO_SCENE = {"KITCHEN": "kitchen", "LIVING": "living_room", "STUDY": "study"}


def libero_entries(n: int) -> list[PoolEntry]:
    import h5py

    cands = []
    for f in sorted(glob.glob(f"{LIBERO_ROOT}/*/*_demo.hdf5")):
        suite = Path(f).parent.name
        with h5py.File(f, "r") as h:
            demos = sorted(h["data"].keys())
        for d in demos:
            cands.append((f"{suite}/{Path(f).stem}/{d}", f, d))
    path_of = {k: (f, d) for k, f, d in cands}
    out = []
    for k in _pick(list(path_of), "libero", n):
        f, d = path_of[k]
        stem = Path(f).stem
        scene = next((v for p, v in LIBERO_SCENE.items() if stem.startswith(p)), "tabletop")
        out.append(PoolEntry(f"libero/{k}/agentview", 0, "libero", "panda", "single_arm", scene, "mujoco_libero", k,
                             "agentview_rgb", {"kind": "h5_array", "path": f, "dataset": f"data/{d}/obs/agentview_rgb",
                                               "flip_vertical": True}, 20.0))
    return out


def reserved_counts(reserved: dict[str, Any]) -> dict[str, int]:
    out = {}
    for dom, v in reserved.items():
        out[dom] = sum(len(x) for x in v.values()) if isinstance(v, dict) else len(v)
    return out


def summarize(entries: list[PoolEntry]) -> dict[str, Any]:
    from collections import Counter

    return {
        "n": len(entries),
        "by_label": dict(Counter(e.label for e in entries)),
        "by_source": dict(Counter(e.source for e in entries)),
        "by_embodiment": {str(k): v for k, v in Counter((e.label, e.embodiment) for e in entries).items()},
        "by_family": {str(k): v for k, v in Counter((e.label, e.embodiment_family) for e in entries).items()},
        "by_scene": {str(k): v for k, v in Counter((e.label, e.scene_type) for e in entries).items()},
        "by_split": {str(k): v for k, v in Counter((e.label, e.split) for e in entries).items()},
    }


def load_pool(path: str | Path) -> tuple[list[PoolEntry], dict[str, Any]]:
    cfg = json.loads(Path(path).read_text())
    return [PoolEntry(**e) for e in cfg["entries"]], cfg


def entries_to_json(entries: list[PoolEntry]) -> list[dict[str, Any]]:
    return [asdict(e) for e in entries]
