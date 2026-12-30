"""RoboChallenge Table30 real-robot sources (gt_kind = tracker_pseudo; no camera calibration shipped).

30 tasks on 4 embodiments (ARX5, UR5, Franka, ALOHA). Each task is one uncompressed tar split into
``<task>.tar-aa, -ab, ...`` parts; members are read through a seekable concatenation of the parts
plus a cached header-only index (no extraction). Per task one episode; camera = the global view
(every 5th pick a wrist view). Gripper signal per README: ARX5 / ALOHA / Franka ``gripper_width``
(metres, larger = open), UR5 ``gripper`` (0 open .. 255 closed, so negated; no metric aperture).
"""

from __future__ import annotations
import os

import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import stable_hash
from manyworlds.bench.sources_extra.base import (
    MAX_S, MIN_S, WORK, ConcatFile, choose_window, closed_from_opening, decode_video, index_tar, interaction_type,
    n_events, out_size, pick_round_robin, read_member, slug, write_extra_source,
)

ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/keithyc/Table30"))
N_TARGET = 24
GLOBAL = {"arx5": "global_realsense_rgb", "ur5": "global_realsense_rgb", "franka": "main_realsense_rgb", "aloha": "cam_high_rgb"}
WRIST = {"arx5": "arm_realsense_rgb", "ur5": "handeye_realsense_rgb", "franka": "handeye_realsense_rgb", "aloha": "cam_wrist_right_rgb"}
ROBOT_DESC = {
    "arx5": "ARX5 6-DoF single arm with parallel gripper",
    "ur5": "Universal Robots UR5 6-DoF arm with an adaptive gripper",
    "franka": "Franka Emika Panda 7-DoF arm with parallel gripper",
    "aloha": "ALOHA bimanual 6-DoF arms with parallel grippers",
}


def parts(task: str) -> list[Path]:
    return sorted(ROOT.glob(f"{task}.tar-*"))


def tasks() -> list[str]:
    return sorted({re.sub(r"\.tar-[a-z]+$", "", p.name) for p in ROOT.glob("*.tar-aa")})


def task_index(task: str) -> dict[str, list[int]]:
    cache = WORK / "tar_index" / f"table30_{task}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with io.BufferedReader(ConcatFile(parts(task)), buffer_size=1 << 20) as f:
        idx = index_tar(f)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx))
    return idx


def _read(task: str, loc: list[int]) -> bytes:
    with io.BufferedReader(ConcatFile(parts(task)), buffer_size=1 << 20) as f:
        return read_member(f, loc)


def _find(idx: dict, suffix: str) -> str | None:
    for k in idx:
        if k.endswith(suffix):
            return k
    return None


def robot_kind(robot_id: str) -> str:
    r = robot_id.lower()
    for k in ("arx5", "ur5", "franka", "aloha"):
        if k in r:
            return k
    return r


def select(n: int = N_TARGET) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for task in tasks():
        idx = task_index(task)
        ti = _find(idx, "meta/task_info.json")
        if ti is None:
            continue
        info = json.loads(_read(task, idx[ti]))
        kind = robot_kind(info.get("robot_id", ""))
        eps = sorted({m.group(1) for k in idx if (m := re.search(r"data/(episode_\d+)/", k))},
                     key=lambda e: stable_hash(f"table30:{task}:{e}"))
        for ep in eps[:5]:
            meta_k = _find(idx, f"{ep}/meta/episode_meta.json")
            if meta_k is None:
                continue
            meta = json.loads(_read(task, idx[meta_k]))
            fps = float(info.get("video_info", {}).get("fps", 30))
            if not (2 * MIN_S * fps <= int(meta.get("frames", 0)) <= 180 * fps):
                continue
            vids = sorted(k for k in idx if f"/{ep}/videos/" in k and k.endswith(".mp4"))
            states = sorted(k for k in idx if f"/{ep}/states/" in k and k.endswith(".jsonl"))
            if not vids or not states:
                continue
            groups[kind].append({"task": task, "episode": ep, "robot_id": info.get("robot_id"), "kind": kind,
                                 "prompt": info.get("task_desc", {}).get("prompt", ""),
                                 "task_tag": info.get("task_desc", {}).get("task_tag", []), "fps": fps,
                                 "frames": int(meta["frames"]), "videos": {k.split("/")[-1][:-4]: idx[k] for k in vids},
                                 "states": {k.split("/")[-1]: idx[k] for k in states}})
            break
    rows = pick_round_robin(dict(groups), n, salt="table30:")
    for i, r in enumerate(rows):
        cams = list(r["videos"])
        cam = WRIST[r["kind"]] if i % 5 == 4 else GLOBAL[r["kind"]]
        if cam not in cams:
            cam = next((c for c in cams if "global" in c or "main" in c or "high" in c), cams[0])
        r.update({"domain": "table30", "camera": cam, "cameras": cams, "rank": i,
                  "episode_key": f"{r['task']}/{r['episode']}",
                  "source_id": f"t30-{slug(r['task'], 28)}-{r['episode'].replace('episode_', 'ep')}-{slug(cam, 16)}"})
    return rows


def _jsonl(blob: bytes) -> list[dict]:
    return [json.loads(l) for l in blob.decode().splitlines() if l.strip()]


def _gripper(kind: str, states: dict[str, list[dict]]) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """(opening-like signal (T, arms), aperture_m or None, rule)."""
    def col(rows, key):
        return np.array([float(np.atleast_1d(r[key])[0]) for r in rows])

    if kind == "aloha":
        L, R = states.get("left_states.jsonl", []), states.get("right_states.jsonl", [])
        n = min(len(L), len(R))
        g = np.stack([col(L[:n], "gripper"), col(R[:n], "gripper")], 1)
        return g, g, "left/right_states gripper (m, larger = open)"
    rows = states.get("states.jsonl", [])
    if kind == "ur5":
        g = col(rows, "gripper")
        return -g, None, "states gripper (0 open .. 255 closed), negated; no metric aperture"
    g = col(rows, "gripper_width")
    return g, (g if np.nanmax(g) < 0.2 else None), "states gripper_width (larger = open)"


def export_episode(row: dict, out_root: Path | None = None) -> str:
    task, kind, fps = row["task"], row["kind"], float(row["fps"])
    states = {k: _jsonl(_read(task, loc)) for k, loc in row["states"].items()}
    sig, ap_all, rule = _gripper(kind, states)
    min_range = 0.01 if kind != "ur5" else 30.0
    closed_all, ginfo = closed_from_opening(sig, min_range) if sig is not None and len(sig) else (None, {})
    n_state = len(sig) if sig is not None else row["frames"]
    Tn = min(n_state, row["frames"])
    s, e = choose_window(Tn, fps, None if closed_all is None else closed_all[:Tn], MAX_S)
    blob = _read(task, row["videos"][row["camera"]])
    import av

    with av.open(io.BytesIO(blob)) as c:
        W0, H0 = c.streams.video[0].codec_context.width, c.streams.video[0].codec_context.height
    frames = decode_video(blob, s, e, size=out_size(W0, H0))
    T = len(frames)
    arms = 2 if kind == "aloha" else 1
    gt = {"object_centroid": np.full((T, 2), np.nan, np.float32)}
    if ap_all is not None:
        a = np.asarray(ap_all, np.float32).reshape(len(ap_all), -1)[s:s + T]
        gt["gripper_aperture_m"] = a if arms == 2 else a[:, 0]
    else:
        gt["gripper_aperture_m"] = np.full((T, arms) if arms == 2 else (T,), np.nan, np.float32)
    if closed_all is not None:
        gt["gripper_closed"] = np.asarray(closed_all)[s:s + T]
    for k in list(gt):
        if len(gt[k]) != T:
            raise ValueError(f"{row['source_id']}: states ({len(gt[k])}) shorter than video clip ({T})")
    wrist = row["camera"] == WRIST.get(kind)
    extra = {
        "dataset": "RoboChallenge Table30 (split tar parts, member index)", "episode_key": row["episode_key"],
        "config": f"table30:{kind}", "platform": kind, "robot_id": row["robot_id"], "task_tag": row["task_tag"],
        "cameras": row["cameras"], "calibrated_views": [],
        "clip": {"start": int(s), "end": int(s + T), "episode_length": int(row["frames"])},
        "gripper_rule": rule, "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed_all, s, s + T),
        "tar_parts": [str(p) for p in parts(task)], "video_member_loc": row["videos"][row["camera"]],
        "selection_rank": row["rank"],
    }
    return write_extra_source(
        domain="table30", source_id=row["source_id"], frames=frames, fps=fps, gt=gt, embodiment=kind,
        task=task, task_sentence=row["prompt"], interaction=interaction_type(row["prompt"] or task, bimanual=arms == 2),
        camera=row["camera"], camera_moving=wrist, gt_kind="tracker_pseudo",
        robot_description=ROBOT_DESC.get(kind, kind), extra=extra, out_root=out_root)
