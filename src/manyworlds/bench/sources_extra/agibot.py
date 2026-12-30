"""AgiBot World Beta real-robot sources (gt_kind = calibrated), AgiBot G1 with parallel grippers.

Videos are read straight out of the full release's ``observations/<task>/<a>-<b>.tar`` archives via a
header-only member index (no extraction). Camera parameters and proprioception come from the local
``AgiBotWorld-Beta-slice`` copy, which holds ``parameters/`` + ``proprio_stats/`` for 1259 episodes but
videos for only the 96 episodes that W2's realism pool uses; those 96 are excluded here, so every
source is an episode whose video W2 never saw.

Camera = ``head_color`` (RealSense D455, 640x480 @ 30 fps). Keypoints = left/right flange positions
(``state/end/position``, robot base frame) projected with ``head_intrinsic_params`` and the per-frame
``head_extrinsic_params_aligned`` (camera-to-base; inverted here); visibility = in frame only.
Gripper: ``state/effector/position`` rises when the gripper closes (it correlates positively with
``action/effector/position``, documented as 0 = open, 1 = closed), so the closed state is hysteresis on
the negated signal; the README calls the value an "open range in mm" which contradicts this, so no
metric aperture is emitted. Dexterous-hand episodes (12-D effector) are skipped.
"""

from __future__ import annotations
import os

import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import in_frame, project, stable_hash
from manyworlds.bench.sources_extra.base import (
    MAX_S, WORK, choose_window, closed_from_opening, decode_video, index_tar, interaction_type, n_events,
    open_archive, pick_round_robin, read_member, write_extra_source,
)

BETA = Path(os.path.expandvars("${MANYWORLDS_DATA}/agibot_world/AgiBotWorld-Beta"))
SLICE = Path(os.path.expandvars("${MANYWORLDS_DATA}/AgiBotWorld-Beta-slice"))
POOL = Path(__file__).resolve().parents[4] / "configs/bench/realism_pool.json"
N_TARGET = 25
VIEWS = ["head_color", "hand_left_color", "hand_right_color"]
ALL_VIEWS = VIEWS + ["head_center_fisheye_color", "head_left_fisheye_color", "head_right_fisheye_color",
                     "back_left_fisheye_color", "back_right_fisheye_color"]
FPS = 30.0
MIN_RANGE = 20.0          # effector units (~35 open .. ~120 closed)


def pool_episodes() -> set[str]:
    txt = POOL.read_text()
    return set(re.findall(r'"agibot/(\d+/\d+)/', txt))


def _task_info(task: str) -> dict[int, dict]:
    p = BETA / "task_info" / f"task_{task}.json"
    if not p.exists():
        return {}
    return {int(e["episode_id"]): e for e in json.loads(p.read_text())}


def _obs_tar(task: str, ep: int) -> Path | None:
    for p in sorted((BETA / "observations" / task).glob("*.tar")):
        m = re.fullmatch(r"(\d+)-(\d+)\.tar", p.name)
        if m and int(m.group(1)) <= ep <= int(m.group(2)):
            return p
    return None


def _locate(tar: Path, ep: int) -> dict[str, list[int]]:
    """Offsets of the episode's colour videos inside the observations tar (early stop)."""
    cache = WORK / "tar_index" / f"agibot_{tar.parent.name}_{tar.stem}_{ep}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    want = {f"{ep}/videos/{v}.mp4" for v in ALL_VIEWS}
    with open_archive(tar) as f:
        idx = index_tar(f, want=lambda n: n in want, stop=lambda i, m: len(i) == len(want))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx))
    return idx


def _proprio(task: str, ep: int) -> dict[str, np.ndarray]:
    import h5py

    with h5py.File(SLICE / "proprio_stats" / task / str(ep) / "proprio_stats.h5", "r") as h:
        return {"effector": h["state/effector/position"][:], "end_pos": h["state/end/position"][:],
                "end_quat": h["state/end/orientation"][:], "timestamp": h["timestamp"][:]}


def _cam_dir(task: str, ep: int) -> Path:
    return SLICE / "parameters" / task / str(ep) / "parameters" / "camera"


def select(n: int = N_TARGET) -> list[dict]:
    excluded = pool_episodes()
    video_tasks = {p.name for p in (SLICE / "observations").iterdir()}
    groups: dict[str, list[dict]] = defaultdict(list)
    for tdir in sorted((SLICE / "proprio_stats").iterdir(), key=lambda p: stable_hash(f"agibot:{p.name}")):
        task = tdir.name
        info = _task_info(task)
        if not info:
            continue
        eps = sorted((int(p.name) for p in tdir.iterdir() if p.name.isdigit()),
                     key=lambda e: stable_hash(f"agibotep:{task}:{e}"))
        for ep in eps[:4]:
            if f"{task}/{ep}" in excluded or ep not in info:
                continue
            cd = _cam_dir(task, ep)
            if not ((cd / "head_intrinsic_params.json").is_file() and (cd / "head_extrinsic_params_aligned.json").is_file()):
                continue
            try:
                pr = _proprio(task, ep)
            except Exception:
                continue
            eff = pr["effector"]
            if eff.ndim != 2 or eff.shape[1] != 2:
                continue            # dexterous hand
            closed, _ = closed_from_opening(-eff, MIN_RANGE)
            if closed is None:
                continue
            tar = _obs_tar(task, ep)
            if tar is None:
                continue
            groups[task].append({"task_id": task, "episode": ep, "tar": str(tar),
                                 "task_name": info[ep].get("task_name", ""),
                                 "slice_has_video_for_task": task in video_tasks})
            break
    from concurrent.futures import ThreadPoolExecutor

    rows = pick_round_robin(dict(groups), 2 * n, salt="agibot:")
    with ThreadPoolExecutor(8) as ex:        # IO-bound header scans; some episodes are absent from their tar
        idxs = list(ex.map(lambda r: _locate(Path(r["tar"]), r["episode"]), rows))
    out = []
    for r, idx in zip(rows, idxs):
        if f"{r['episode']}/videos/head_color.mp4" not in idx or len(out) >= n:
            continue
        r["members"] = idx
        r["cameras"] = sorted(k.split("/")[-1][:-4] for k in idx)
        r["domain"] = "agibot"
        r["rank"] = len(out)
        r["source_id"] = f"agibot-t{r['task_id']}-ep{r['episode']}-head"
        r["episode_key"] = f"{r['task_id']}/{r['episode']}"
        out.append(r)
    return out


def _R_t(e: dict) -> tuple[np.ndarray, np.ndarray]:
    e = e["extrinsic"]
    return np.asarray(e["rotation_matrix"], np.float64), np.asarray(e["translation_vector"], np.float64)


def world_to_cam(aligned: list[dict]) -> np.ndarray:
    """(T,4,4) base->camera from per-frame camera->base extrinsics."""
    T = np.tile(np.eye(4), (len(aligned), 1, 1))
    for i, e in enumerate(aligned):
        R, t = _R_t(e)
        T[i, :3, :3] = R.T
        T[i, :3, 3] = -R.T @ t
    return T


def intrinsics(j: dict) -> np.ndarray:
    i = j["intrinsic"]
    return np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1]], np.float64)


def export_episode(row: dict, out_root: Path | None = None) -> str:
    task, ep = row["task_id"], int(row["episode"])
    pr = _proprio(task, ep)
    cd = _cam_dir(task, ep)
    K = intrinsics(json.loads((cd / "head_intrinsic_params.json").read_text()))
    aligned = json.loads((cd / "head_extrinsic_params_aligned.json").read_text())
    Tn = min(len(pr["effector"]), len(aligned))
    closed_all, ginfo = closed_from_opening(-pr["effector"][:Tn], MIN_RANGE)
    s, e = choose_window(Tn, FPS, closed_all, MAX_S)
    with open_archive(row["tar"]) as f:
        blob = read_member(f, row["members"][f"{ep}/videos/head_color.mp4"])
    frames = decode_video(blob, s, e)
    T = len(frames)
    H, W = frames[0].shape[:2]
    Tw = world_to_cam(aligned[s:s + T])
    pos = pr["end_pos"][s:s + T]                         # (T,2,3) base frame
    uv = np.zeros((T, 2, 2), np.float32)
    z = np.zeros((T, 2), np.float32)
    for t in range(T):
        u, d = project(pos[t][None], K, Tw[t])
        uv[t], z[t] = u[0], d[0]
    vis = in_frame(uv, z, W, H)
    info = _task_info(task).get(ep, {})
    segs = [a for a in info.get("label_info", {}).get("action_config", [])
            if a["end_frame"] > s and a["start_frame"] < s + T]
    sentence = row.get("task_name") or info.get("task_name", "")
    gt = {"keypoints": uv, "keypoint_visible": vis, "keypoint_names": np.array(["left_flange", "right_flange"]),
          "gripper_aperture_m": np.full((T, 2), np.nan, np.float32),
          "object_centroid": np.full((T, 2), np.nan, np.float32)}
    if closed_all is not None:
        gt["gripper_closed"] = closed_all[s:s + T]
    moving = bool(np.abs(Tw[:, :3, 3] - Tw[:1, :3, 3]).max() > 0.01)
    extra = {
        "dataset": "AgiBot World Beta (observations tar + Beta-slice parameters/proprio)",
        "episode_key": row["episode_key"], "config": "agibot:g1-gripper", "platform": "agibot-g1",
        "task_id": task, "obs_tar": row["tar"], "tar_members": row["members"],
        "cameras": row["cameras"], "calibrated_views": [v for v in VIEWS if (cd / f"{v.replace('_color', '')}_intrinsic_params.json").is_file()],
        "calibration_note": "head: per-frame aligned extrinsic (camera->base); hand cams: extrinsic w.r.t. flange; fisheyes: static",
        "clip": {"start": int(s), "end": int(s + T), "episode_length": int(Tn)},
        "action_segments_in_clip": segs,
        "keypoints_from": "state/end/position (flange, base frame) projected with head intrinsics + per-frame "
                          "head_extrinsic_params_aligned; no distortion correction; visibility = in frame only",
        "keypoint_visible_fraction": float(vis.mean()),
        "gripper_closed_from": "-state/effector/position with hysteresis at 35/65 % of the episode range",
        "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed_all, s, s + T),
        "gripper_aperture_note": "not emitted: effector units undocumented/contradictory (README says open range in mm, "
                                 "signal rises on close)",
        "head_camera_moved_m": float(np.abs(Tw[:, :3, 3] - Tw[:1, :3, 3]).max()),
        "selection_rank": row["rank"],
    }
    return write_extra_source(
        domain="agibot", source_id=row["source_id"], frames=frames, fps=FPS, gt=gt, embodiment="agibot-g1",
        task=f"task_{task}", task_sentence=sentence, interaction=interaction_type(sentence, bimanual=True),
        camera="head_color", camera_moving=moving, gt_kind="calibrated",
        robot_description="AgiBot G1 wheeled humanoid, two 7-DoF arms with parallel grippers",
        extra=extra,
        side_files={"camera.npz": {"K": np.tile(K, (T, 1, 1)), "T_world_to_cam": Tw.astype(np.float32),
                                   "flange_pos_base": pos.astype(np.float32),
                                   "flange_quat_xyzw": pr["end_quat"][s:s + T].astype(np.float32)}},
        out_root=out_root)
