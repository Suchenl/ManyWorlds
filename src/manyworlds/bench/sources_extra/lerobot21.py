"""LeRobot v2.1 real-robot sources without camera calibration (gt_kind = tracker_pseudo):
RoboCOIN (15 platforms), Galaxea Open-World (R1 Lite), RealSource-World (Realman RS-02), Dexora
(AIRBOT dual arm + 12-DoF dexterous hands).

Per source: one camera of one episode, clipped to <= 20 s around the first gripper close (episode
middle when there is no gripper signal), longest side <= 640 px, native fps. gt.npz carries only
what the recording provides: binary gripper state from the proprio opening channel (threshold at
the episode's mid-range, direction fixed by assuming the gripper starts open), aperture NaN (no
metric unit in these exports). Image-space keys are left for W1's tracker pseudo-GT
(``extra.gt_pending``).
"""

from __future__ import annotations
import os

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from manyworlds.bench.sources.common import stable_hash
from manyworlds.bench.sources_extra.base import (
    MAX_S, MIN_S, choose_window, closed_from_opening, decode_video, interaction_type, n_events, out_size,
    pick_round_robin, slug, write_extra_source,
)

ROBOCOIN_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/RoboCOIN/RoboCOIN"))
GALAXEA_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/galaxea_open_world/Galaxea-Open-World-Dataset/lerobot_extracted"))
REALSOURCE_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/realsource_world/RealSource-World"))
DEXORA_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/Dexora/Dexora_Real-World_Dataset"))

MAX_EPISODE_S = 180.0

# RoboCOIN task-directory prefix -> (platform id, family, description, humanoid/mobile head camera moves)
ROBOCOIN_PLATFORMS: list[tuple[str, tuple[str, str, str, bool]]] = [
    ("AI2_Alphabot_2", ("ai2-alphabot2", "half_humanoid_bimanual", "AI2 AlphaBot 2 wheeled half-humanoid with two arms and parallel grippers", True)),
    ("alpha_bot_2", ("ai2-alphabot2", "half_humanoid_bimanual", "AI2 AlphaBot 2 wheeled half-humanoid with two arms and parallel grippers", True)),
    ("AIRBOT_MMK2", ("airbot-mmk2", "mobile_bimanual_dexhand", "AIRBOT MMK2 mobile dual-arm robot with multi-finger hands", True)),
    ("Airbot_MMK2", ("airbot-mmk2", "mobile_bimanual_dexhand", "AIRBOT MMK2 mobile dual-arm robot with multi-finger hands", True)),
    ("Agilex_Cobot_Magic", ("agilex-cobot-magic", "bimanual", "AgileX Cobot Magic (ALOHA-style) dual 6-DoF arms with parallel grippers", False)),
    ("Cobot_Magic", ("agilex-cobot-magic", "bimanual", "AgileX Cobot Magic (ALOHA-style) dual 6-DoF arms with parallel grippers", False)),
    ("AgiBot-g1", ("agibot-g1", "mobile_bimanual", "AgiBot G1 (A2D) wheeled dual 7-DoF arm robot with grippers", True)),
    ("Galaxea_R1_Lite", ("galaxea-r1lite", "mobile_bimanual", "Galaxea R1 Lite wheeled dual 6-DoF arm robot with parallel grippers", True)),
    ("R1_Lite", ("galaxea-r1lite", "mobile_bimanual", "Galaxea R1 Lite wheeled dual 6-DoF arm robot with parallel grippers", True)),
    ("Galbot_G1", ("galbot-g1", "mobile_bimanual", "Galbot G1 wheeled dual-arm robot with parallel grippers", True)),
    ("Galbot_g1", ("galbot-g1", "mobile_bimanual", "Galbot G1 wheeled dual-arm robot with parallel grippers", True)),
    ("G1edu-u3", ("unitree-g1", "humanoid_dexhand", "Unitree G1 humanoid with Dex3 three-finger hands", True)),
    ("Unitree_G1edu-u3", ("unitree-g1", "humanoid_dexhand", "Unitree G1 humanoid with Dex3 three-finger hands", True)),
    ("Leju_Kuavo_4", ("leju-kuavo4", "humanoid_dexhand", "Leju Kuavo 4 humanoid with dexterous hands", True)),
    ("leju", ("leju-kuavo4", "humanoid_dexhand", "Leju Kuavo 4 humanoid with dexterous hands", True)),
    ("RMC-AIDA-L", ("realman-aida-l", "mobile_bimanual", "Realman RMC-AIDA-L wheeled dual-arm robot with parallel grippers", True)),
    ("Realman_RMC_AIDA_L", ("realman-aida-l", "mobile_bimanual", "Realman RMC-AIDA-L wheeled dual-arm robot with parallel grippers", True)),
    ("Tianqin_A2", ("tianqin-a2", "mobile_bimanual", "Tianqin A2 dual-arm robot", True)),
]


def robocoin_platform(task_dir: str) -> tuple[str, str, str, bool] | None:
    for prefix, info in sorted(ROBOCOIN_PLATFORMS, key=lambda x: -len(x[0])):
        if task_dir.startswith(prefix + "_") or task_dir == prefix:
            return info
    return None


def is_wrist(cam: str) -> bool:
    return "wrist" in cam or "hand_camera" in cam or cam.endswith("_hand")


def cam_name(key: str) -> str:
    return key.replace("observation.images.", "")


@dataclass
class Spec:
    domain: str
    prefix: str
    n_target: int
    groups: Callable[[], dict[str, list[dict]]]      # group -> candidate task dirs [{dir, platform, ...}]
    gripper_names: Callable[[list[str]], list[int]]  # indices of opening channels in observation.state
    state_columns: Callable[[dict], list[str]] = lambda info: ["observation.state"]
    wrist_every: int = 5
    min_range: float = 0.1
    open_high: bool | None = True                    # larger = more open; None = infer (gripper starts open)
    direction_doc: str = ""


def _info(d: Path) -> dict | None:
    try:
        return json.loads((d / "meta" / "info.json").read_text())
    except Exception:
        return None


def _episodes(d: Path) -> list[dict]:
    out = []
    for line in (d / "meta" / "episodes.jsonl").read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------- per-dataset groups

def robocoin_groups() -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for name in sorted(p.name for p in ROBOCOIN_ROOT.iterdir()):
        plat = robocoin_platform(name)
        if plat is None:
            continue
        g[plat[0]].append({"dir": str(ROBOCOIN_ROOT / name), "platform": plat[0], "family": plat[1],
                           "robot_description": plat[2], "head_moves": plat[3], "task": name})
    return g


def galaxea_groups() -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for name in sorted(p.name for p in GALAXEA_ROOT.iterdir()):
        fam = re.sub(r"(_\d+)+$", "", name)
        g[fam].append({"dir": str(GALAXEA_ROOT / name), "platform": "galaxea-r1lite", "family": "mobile_bimanual",
                       "robot_description": "Galaxea R1 Lite wheeled robot with torso and two 6-DoF arms with parallel grippers",
                       "head_moves": True, "task": fam})
    return g


def realsource_groups() -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for name in sorted(p.name for p in REALSOURCE_ROOT.iterdir()):
        if name.startswith("Long_Term") or not (REALSOURCE_ROOT / name / "meta" / "info.json").exists():
            continue
        g[name].append({"dir": str(REALSOURCE_ROOT / name), "platform": "realman-rs02", "family": "mobile_bimanual",
                        "robot_description": "Realman RS-02 dual 7-DoF arm robot with lift and parallel grippers",
                        "head_moves": False, "task": name})
    return g


def dexora_groups() -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for name in ("airbot_pick_and_place", "airbot_assemble", "airbot_articulation", "airbot_dexterous"):
        if (DEXORA_ROOT / name / "meta" / "info.json").exists():
            g[name].append({"dir": str(DEXORA_ROOT / name), "platform": "dexora-airbot-dexhand", "family": "bimanual_dexhand",
                            "robot_description": "AIRBOT Play dual 6-DoF arms with 12-DoF dexterous hands, head and spine joints",
                            "head_moves": True, "task": name, "per_group": 3})
    return g


def _named(names: list[str], pred) -> list[int]:
    return [i for i, n in enumerate(names) if pred(n)]


SPECS: dict[str, Spec] = {
    "robocoin": Spec("robocoin", "coin", 26, robocoin_groups,
                     lambda names: _named(names, lambda n: n.endswith("gripper_open")), min_range=0.1,
                     direction_doc="state name *_gripper_open (larger = more open)"),
    "galaxea": Spec("galaxea", "galaxea", 24, galaxea_groups, lambda names: [0, 1],
                    state_columns=lambda info: ["observation.state.left_gripper", "observation.state.right_gripper"],
                    min_range=10.0, direction_doc="dataset README: 0 = closed, 100 = open"),
    "realsource": Spec("realsource", "rsw", 20, realsource_groups,
                       lambda names: _named(names, lambda n: n in ("LeftGripper.pos", "RightGripper.pos")),
                       min_range=0.1, open_high=None,
                       direction_doc="README gives no semantics; inferred per arm assuming the gripper starts open"),
    "dexora": Spec("dexora", "dexora", 12, dexora_groups, lambda names: []),
}


# --------------------------------------------------------------------------- selection

def source_id(spec: Spec, row: dict) -> str:
    return f"{spec.prefix}-{slug(row['task'], 36)}-ep{row['episode']:06d}-{slug(cam_name(row['camera']), 20)}"


def select(domain: str) -> list[dict]:
    spec = SPECS[domain]
    groups = spec.groups()
    cands: dict[str, list[dict]] = {}
    for gname, items in groups.items():
        per_group = items[0].get("per_group", 1) if items else 1
        rows = []
        for it in sorted(items, key=lambda it: stable_hash(f"{domain}:task:{it['dir']}")):
            d = Path(it["dir"])
            info = _info(d)
            if info is None:
                continue
            fps = float(info["fps"])
            cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
            eps = [e for e in _episodes(d) if MIN_S * fps * 2 <= int(e.get("length", 0)) <= MAX_EPISODE_S * fps]
            eps = sorted(eps, key=lambda e: stable_hash(f"{domain}:ep:{d.name}/{e['episode_index']}"))
            taken = 0
            for e in eps:
                ep = int(e["episode_index"])
                chunk = ep // int(info.get("chunks_size", 1000))
                vps = [d / info["video_path"].format(episode_chunk=chunk, video_key=c, episode_index=ep) for c in cams]
                dp = d / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
                if not (dp.exists() and all(v.exists() for v in vps)):
                    continue
                lang = (e.get("tasks") or [""])
                lang = next((t for t in lang if t and "@" not in t), lang[0] if lang else "")
                rows.append({**it, "episode": ep, "length": int(e["length"]), "fps": fps, "cameras": cams,
                             "chunk": chunk, "lang": str(lang), "episode_key": f"{d.name}/episode_{ep:06d}"})
                taken += 1
                if taken >= per_group:
                    break
            if len(rows) >= max(per_group, 3):
                break
        if rows:
            cands[gname] = rows
    picked = pick_round_robin(cands, spec.n_target, salt=f"{domain}:grp:")
    for i, r in enumerate(picked):
        third = [c for c in r["cameras"] if not is_wrist(c)]
        wrist = [c for c in r["cameras"] if is_wrist(c)]
        use_wrist = bool(wrist) and (i % spec.wrist_every == spec.wrist_every - 1 or not third)
        pool = wrist if use_wrist else third
        r["camera"] = sorted(pool, key=lambda c: stable_hash(f"{domain}:cam:{r['episode_key']}:{c}"))[0]
        if not use_wrist:  # prefer the main head / high view when present
            main = [c for c in third if any(k in c for k in ("head_rgb", "high_rgb", "cam_high", "head_camera", "front_head", "camera_head", "top"))]
            if main:
                r["camera"] = sorted(main)[0]
        r["domain"] = domain
        r["rank"] = i
        r["source_id"] = source_id(spec, r)
    return picked


# --------------------------------------------------------------------------- export

def _state(df, columns: list[str]) -> np.ndarray:
    parts = [np.stack(df[c].to_numpy()).reshape(len(df), -1).astype(np.float64) for c in columns]
    return np.concatenate(parts, 1)


def export_episode(row: dict, out_root: Path | None = None) -> str:
    import pandas as pd

    spec = SPECS[row["domain"]]
    d = Path(row["dir"])
    info = _info(d)
    ep, chunk, fps = row["episode"], row["chunk"], row["fps"]
    df = pd.read_parquet(d / info["data_path"].format(episode_chunk=chunk, episode_index=ep))
    cols = spec.state_columns(info)
    names = []
    for c in cols:
        nm = info["features"][c].get("names") or []
        names += list(nm) if isinstance(nm, list) else []
    state = _state(df, cols)
    gi = spec.gripper_names(names)
    closed, ginfo, flipped = None, {}, []
    if gi:
        sig = state[:, gi]
        if spec.open_high is False:
            sig = -sig
        closed, ginfo = closed_from_opening(sig, spec.min_range)
        if closed is not None and spec.open_high is None:
            c2 = closed.reshape(len(closed), -1)
            head = max(1, len(c2) // 20)
            for j in range(c2.shape[1]):
                if ginfo["thresholds"][j] is not None and c2[:head, j].mean() > 0.5:
                    closed_j, _ = closed_from_opening(-sig[:, j], spec.min_range)
                    c2[:, j] = closed_j
                    flipped.append(j)
            closed = c2
        if closed is not None:
            closed = closed.reshape(len(closed), -1)
    T_all = len(df)
    s, e = choose_window(T_all, fps, closed, MAX_S)
    vkey = row["camera"]
    vp = d / info["video_path"].format(episode_chunk=chunk, video_key=vkey, episode_index=ep)
    vf = info["features"][vkey]
    shape = vf.get("shape") or [0, 0, 3]
    H0, W0 = (shape[0], shape[1]) if vf.get("names", ["height"])[0] == "height" else (shape[1], shape[2])
    size = out_size(W0, H0)
    frames = decode_video(vp, s, e, 1, size)
    T = min(len(frames), e - s)
    frames = frames[:T]
    gt: dict[str, np.ndarray] = {"object_centroid": np.full((T, 2), np.nan, np.float32)}
    if closed is not None:
        cw = closed[s:s + T]
        gt["gripper_closed"] = cw[:, 0] if cw.shape[1] == 1 else cw
        gt["gripper_aperture_m"] = np.full(gt["gripper_closed"].shape, np.nan, np.float32)
    lang = row.get("lang") or row["task"].replace("_", " ")
    bimanual = "bimanual" in row["family"] or "humanoid" in row["family"]
    cam = cam_name(vkey)
    moving = is_wrist(cam) or bool(row.get("head_moves"))
    extra = {
        "dataset": {"robocoin": "RoboCOIN (LeRobot v2.1)", "galaxea": "Galaxea Open-World (lerobot_extracted, LeRobot v2.1)",
                    "realsource": "RealSource-World (LeRobot v2.1)", "dexora": "Dexora Real-World (LeRobot v2.1)"}[row["domain"]],
        "episode_key": row["episode_key"], "platform": row["platform"], "embodiment_family": row["family"],
        "config": f"{row['domain']}:{row['platform']}",
        "cameras": [cam_name(c) for c in row["cameras"]], "calibrated_views": [],
        "clip": {"start": int(s), "end": int(s + T), "episode_length": int(T_all), "native_fps": fps,
                 "resized_from": [int(W0), int(H0)]},
        "gripper_channels": [names[i] for i in gi] if gi and names else [],
        "gripper_closed_from": (f"{[names[i] for i in gi] if names else gi} with hysteresis at 35/65 % of the episode "
                                f"range; direction: {spec.direction_doc}"
                                + (f" (flipped arms {flipped})" if spec.open_high is None else ""))
                               if closed is not None else "no usable gripper channel (dexterous hands or static gripper)",
        "gripper_threshold_info": ginfo, "gripper_aperture_from": "unknown metric unit -> NaN" if closed is not None else None,
        "close_events_in_clip": n_events(closed, s, s + T),
        "camera_moving_from": "wrist camera or head camera on a mobile/humanoid body (heuristic)",
        "task_dir": row["task"], "selection_rank": row["rank"],
    }
    return write_extra_source(
        domain=row["domain"], source_id=row["source_id"], frames=frames, fps=fps, gt=gt,
        embodiment=row["platform"], task=row["task"], task_sentence=lang,
        interaction=interaction_type(lang + " " + row["task"].replace("_", " "), bimanual), camera=cam,
        camera_moving=moving, gt_kind="tracker_pseudo", robot_description=row["robot_description"], extra=extra,
        side_files={"robot_state.npz": {"state": state[s:s + T].astype(np.float32), "state_names": np.array(names, dtype=str)}},
        out_root=out_root)
