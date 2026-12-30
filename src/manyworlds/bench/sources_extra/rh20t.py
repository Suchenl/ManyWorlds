"""RH20T real-robot sources (gt_kind = calibrated), all 7 configurations.

Flexiv (cfg1/2), UR5 (cfg3/4), Franka (cfg5), KUKA iiwa (cfg6/7) with AG-95 / WSG-50 / Robotiq /
Franka grippers, 8-10 fixed RealSense cameras per scene. Calibration: cfg1/cfg2 from the local
calib/patch extraction (``RH20T-calib-cfg1-cfg2-extracted`` / ``RH20T-patch-cfg1-cfg2``), cfg3-cfg7
from the ``calib/`` folders shipped inside the RGB tree. Per source: one static (not in-hand)
calibrated camera. Keypoint = TCP, taken from ``transformed/tcp.npy`` (TCP pose already expressed in
each camera's frame by the dataset) and projected with that camera's intrinsics (calibrated at
1280x720, rescaled to the 640x360 video); visibility = in frame only. Gripper opening from
``gripper.npy`` ``gripper_info[0]`` (millimetres on every config) -> aperture (m) and a binary state.
Robot mask / object / contact are left for W1's tracker (``extra.gt_pending``). Scenes are selected
from ``RH20T/meta/trial_index.jsonl`` (no directory enumeration of the 770k-file tree).
"""

from __future__ import annotations
import os

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import in_frame, project, stable_hash
from manyworlds.bench.sources_extra.base import (
    MAX_S, WORK, choose_window, closed_from_opening, decode_video, interaction_type, n_events, pick_round_robin,
    write_extra_source,
)

RGB_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/RH20T/RGB"))
TRIAL_INDEX = Path(os.path.expandvars("${MANYWORLDS_DATA}/RH20T/meta/trial_index.jsonl"))
CALIB_ROOTS = [Path(os.path.expandvars("${MANYWORLDS_DATA}/RH20T-calib-cfg1-cfg2-extracted")),
               Path(os.path.expandvars("${MANYWORLDS_DATA}/RH20T-patch-cfg1-cfg2"))]
CONFIGS_JSON = Path(os.path.expandvars("${MANYWORLDS_DATA}/_rh20t_assets/rh20t_api/configs/configs.json"))
TASK_DESC = WORK / "rh20t_task_desc.json"
CALIB_RES = (1280, 720)
N_PER_CFG = 4
MIN_RATING = 2           # RH20T rating: 0 robot failure, 1 task failure, 2-9 completion quality

ROBOT_DESC = {
    "flexiv": "Flexiv Rizon 7-DoF arm", "ur5": "Universal Robots UR5 6-DoF arm", "franka": "Franka Emika Panda 7-DoF arm",
    "kuka": "KUKA LBR iiwa 14 7-DoF arm",
}


def robot_configs() -> dict[int, dict]:
    return {int(c["conf_num"]): c for c in json.loads(CONFIGS_JSON.read_text())}


def calib_dir(cfg: str, calib: str | int) -> Path | None:
    for root in [RGB_ROOT] + CALIB_ROOTS:
        d = root / f"RH20T_{cfg}" / "calib" / str(calib)
        if (d / "intrinsics.npy").is_file() and (d / "extrinsics.npy").is_file():
            return d
    return None


def calibrated_serials(cd: Path) -> list[str]:
    I = np.load(cd / "intrinsics.npy", allow_pickle=True).item()
    E = np.load(cd / "extrinsics.npy", allow_pickle=True).item()
    return sorted(set(I) & set(E))


def task_descriptions() -> dict[str, str]:
    return json.loads(TASK_DESC.read_text())["tasks"] if TASK_DESC.exists() else {}


def source_id(row: dict) -> str:
    t = row["trial"].replace("task_", "t").replace("_user_", "u").replace("_scene_", "s").replace("_cfg_", "c")
    return f"rh20t-{t}-{row['serial']}"


def select(n_per_cfg: int = N_PER_CFG) -> list[dict]:
    confs = robot_configs()
    desc = task_descriptions()
    by_cfg: dict[str, list[dict]] = defaultdict(list)
    for line in TRIAL_INDEX.read_text().splitlines():
        r = json.loads(line)
        if not r["is_human"]:
            by_cfg[r["cfg"]].append(r)
    rows = []
    for cfg in sorted(by_cfg):
        conf = confs[int(cfg[3:])]
        in_hand = set(conf.get("in_hand", []))
        cands = sorted(by_cfg[cfg], key=lambda r: stable_hash(f"rh20t:{r['trial_name']}"))
        by_task: dict[str, list[dict]] = defaultdict(list)
        checked = 0
        for r in cands:
            if checked > 60 or sum(len(v) for v in by_task.values()) >= 3 * n_per_cfg:
                break
            task = r["trial_name"].split("_user_")[0]
            if by_task.get(task):
                continue
            trial = RGB_ROOT / f"RH20T_{cfg}" / r["trial_name"]
            checked += 1
            try:
                meta = json.loads((trial / "metadata.json").read_text())
            except Exception:
                continue
            if meta.get("rating", 0) < MIN_RATING or meta.get("calib_quality", 0) == 0:
                continue
            cd = calib_dir(cfg, meta["calib"])
            if cd is None or not (trial / "transformed" / "tcp.npy").is_file() or not (trial / "transformed" / "gripper.npy").is_file():
                continue
            calib = calibrated_serials(cd)
            cams = [c.replace("cam_", "") for c in r["cam_serials"]]
            static = [s for s in cams if s in calib and s not in in_hand and (trial / f"cam_{s}" / "color.mp4").is_file()]
            if not static:
                continue
            serial = sorted(static, key=lambda s: stable_hash(f"rh20tcam:{r['trial_name']}:{s}"))[0]
            by_task[task].append({
                "domain": "rh20t", "cfg": cfg, "conf_num": int(cfg[3:]), "trial": r["trial_name"], "task": task,
                "task_sentence": desc.get(task, ""), "serial": serial, "calib_dir": str(cd), "calib_quality": meta.get("calib_quality"),
                "rating": meta.get("rating"), "robot": conf["robot"], "gripper": conf["gripper"],
                "cameras": cams, "in_hand": sorted(in_hand & set(cams)),
                "calibrated_views": [s for s in cams if s in calib and s not in in_hand],
                "platform": f"{conf['robot']}+{conf['gripper'].lower().replace(' ', '-')}",
                "episode_key": f"{cfg}/{r['trial_name']}",
            })
        rows += pick_round_robin(dict(by_task), n_per_cfg, salt=f"rh20t:{cfg}:")
    for i, r in enumerate(rows):
        r["rank"] = i
        r["source_id"] = source_id(r)
    return rows


def _series(payload, serial: str, key: str | None) -> tuple[np.ndarray, np.ndarray]:
    entries = payload[serial]
    if isinstance(entries, dict):
        st = np.array(sorted(entries), dtype=np.int64)
        return st, [entries[int(s)] for s in st]
    entries = sorted(entries, key=lambda e: int(e["timestamp"]))
    st = np.array([int(e["timestamp"]) for e in entries], dtype=np.int64)
    return st, [np.asarray(e[key], np.float64) for e in entries]


def _nearest(keys: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.searchsorted(keys, q), 1, len(keys) - 1)
    return np.where(q - keys[p - 1] <= keys[p] - q, p - 1, p)


def export_episode(row: dict, out_root: Path | None = None) -> str:
    trial = RGB_ROOT / f"RH20T_{row['cfg']}" / row["trial"]
    serial = row["serial"]
    cd = Path(row["calib_dir"])
    stamps = np.asarray(np.load(trial / f"cam_{serial}" / "timestamps.npy", allow_pickle=True).item()["color"], np.int64)
    tcp_st, tcp_v = _series(np.load(trial / "transformed" / "tcp.npy", allow_pickle=True).item(), serial, "tcp")
    g_st, g_v = _series(np.load(trial / "transformed" / "gripper.npy", allow_pickle=True).item(), serial, None)
    opening_mm = np.array([float(np.atleast_1d(np.asarray(v["gripper_info"], dtype=object))[0]) for v in g_v])
    dt = np.diff(stamps)
    fps = float(np.round(1000.0 / np.median(dt), 1)) if len(dt) else 10.0
    closed_all = None
    ap_all = opening_mm[_nearest(g_st, stamps)] / 1000.0
    closed_all, ginfo = closed_from_opening(ap_all, 0.005)
    s, e = choose_window(len(stamps), fps, closed_all, MAX_S)
    frames = decode_video(trial / f"cam_{serial}" / "color.mp4", s, e)
    T = len(frames)
    st = stamps[s:s + T]
    H, W = frames[0].shape[:2]
    K = np.asarray(np.load(cd / "intrinsics.npy", allow_pickle=True).item()[serial], np.float64)[:3, :3].copy()
    K[0] *= W / CALIB_RES[0]
    K[1] *= H / CALIB_RES[1]
    ti = _nearest(tcp_st, st)
    has_tcp = all(np.ndim(tcp_v[i]) == 1 and len(tcp_v[i]) >= 3 for i in ti)
    ap = ap_all[s:s + T].astype(np.float32)
    gt = {"gripper_aperture_m": ap, "object_centroid": np.full((T, 2), np.nan, np.float32)}
    if has_tcp:
        tcp_cam = np.stack([tcp_v[i][:3] for i in ti])
        uv, z = project(tcp_cam[:, None, :], K, np.eye(4))
        vis = in_frame(uv, z, W, H)
        gt.update({"keypoints": uv.astype(np.float32), "keypoint_visible": vis, "keypoint_names": np.array(["tcp"])})
    else:
        tcp_cam = np.full((T, 3), np.nan)
        vis = np.zeros((T, 1), bool)
    if closed_all is not None:
        gt["gripper_closed"] = closed_all[s:s + T]
    skew = float(np.abs(tcp_st[ti] - st).max())
    moving = False
    sentence = row.get("task_sentence") or ""
    extra = {
        "dataset": "RH20T (RGB release, HF Malak-Mansour/RH20T)", "episode_key": row["episode_key"], "config": f"rh20t:{row['cfg']}",
        "rh20t_cfg": row["cfg"], "robot": row["robot"], "gripper": row["gripper"], "rating": row["rating"],
        "calib_dir": row["calib_dir"], "calib_quality_(lower_better)": row["calib_quality"],
        "cameras": row["cameras"], "calibrated_views": row["calibrated_views"], "in_hand_cameras": row["in_hand"],
        "clip": {"start": int(s), "end": int(s + T), "episode_length": int(len(stamps)),
                 "timestamps_ms": [int(st[0]), int(st[-1])], "native_fps_median": fps,
                 "fps_note": "RH20T colour frames are irregularly spaced; video written at the median rate"},
        "keypoints_from": ("transformed/tcp.npy (TCP in this camera's frame) projected with calibrated intrinsics "
                           "rescaled 1280x720 -> video size; visibility = in frame only") if has_tcp else
                          "not emitted: transformed/tcp.npy holds None for this trial (only joints are released); "
                          "calibration is available, keypoints need FK -> pending",
        "tcp_timestamp_skew_ms_max": skew, "keypoint_visible_fraction": float(vis.mean()),
        "gripper_aperture_from": "gripper.npy gripper_info[0] (mm) / 1000",
        "gripper_closed_from": "aperture with hysteresis at 35/65 % of the episode range (None if range < 5 mm)",
        "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed_all, s, s + T),
        "task_sentence_from": "RH20T paper Table 1 (text-extracted)" if sentence else "not available locally",
        "selection_rank": row["rank"],
    }
    return write_extra_source(
        domain="rh20t", source_id=row["source_id"], frames=frames, fps=fps, gt=gt, embodiment=row["platform"],
        task=row["task"], task_sentence=sentence, interaction=interaction_type(sentence), camera=f"cam_{serial}",
        camera_moving=moving, gt_kind="calibrated" if has_tcp else "tracker_pseudo",
        robot_description=f"{ROBOT_DESC.get(row['robot'], row['robot'])} with {row['gripper']} gripper",
        extra=extra,
        side_files={"camera.npz": {"K": np.tile(K, (T, 1, 1)), "T_world_to_cam": np.tile(np.eye(4), (T, 1, 1)),
                                   "tcp_in_cam": tcp_cam.astype(np.float32), "timestamps_ms": st}},
        out_root=out_root)
