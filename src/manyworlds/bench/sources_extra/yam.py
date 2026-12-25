"""MolmoAct2 bimanual YAM sources (allenai/MolmoAct2-BimanualYAM-Dataset, LeRobot v3, Apache-2.0).

Two i2rt YAM 6-DoF arms with parallel grippers on a table; ``top`` is the third-person view (both arms in
frame), ``left`` / ``right`` are wrist cameras. Episodes are long (median ~70 s at 30 fps), so the clip is the
<= MAX_S window around the first gripper close (base.choose_window). No calibration: gt_kind = tracker_pseudo.
Plan reads only meta/episodes/*.parquet and meta/tasks_annotated.parquet (no walk, no decode).
"""

from __future__ import annotations
import os

from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/allenai/MolmoAct2-BimanualYAM-Dataset"))
CAMERA = "top"
FPS = 30.0
GRIPPERS = (6, 13)   # observation.state left_gripper.pos / right_gripper.pos
MAX_S = 10.0
ROBOT = "two i2rt YAM 6-DoF arms with parallel grippers mounted on a table"


def episodes():
    import pandas as pd

    p = f"videos/observation.images.{CAMERA}/"
    cols = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
            p + "chunk_index", p + "file_index", p + "from_timestamp", p + "to_timestamp"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((ROOT / "meta/episodes").glob("chunk-*/file-*.parquet"))])
    ann = pd.read_parquet(ROOT / "meta/tasks_annotated.parquet")
    df["lang"] = df["episode_index"].map(lambda e: str(ann["task"].get(e, "")) if e in ann.index else "")
    return df


def plan(n: int, bk: set[str], round_robin, salt: str = "ds-yam:") -> list[dict]:
    df = episodes()
    df = df[(df["length"] >= int(6 * FPS)) & (df["length"] <= int(180 * FPS))]
    df = df[~df["episode_index"].map(lambda e: f"yam:yam_v3/ep{int(e)}" in bk)]
    sub = df.sample(n=min(len(df), 20000), random_state=1)
    groups: dict[str, list] = defaultdict(list)
    for r in sub.to_dict("records"):
        task = str(r["tasks"][0]).strip() if len(r["tasks"]) else ""
        if len(groups[task]) < 12:
            groups[task].append(r)
    p = f"videos/observation.images.{CAMERA}/"
    out = []
    for i, r in enumerate(round_robin(groups, n, salt=salt)):
        ep = int(r["episode_index"])
        task = str(r["tasks"][0]).strip()
        out.append({"episode_index": ep, "task": task, "lang": r["lang"] or task, "length": int(r["length"]),
                    "domain": "yam", "camera": CAMERA, "cameras": ["top", "left", "right"], "rank": i,
                    "video": str(ROOT / f"videos/observation.images.{CAMERA}/chunk-{int(r[p + 'chunk_index']):03d}/"
                                        f"file-{int(r[p + 'file_index']):03d}.mp4"),
                    "from_ts": float(r[p + "from_timestamp"]), "to_ts": float(r[p + "to_timestamp"]),
                    "data_file": str(ROOT / f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet"),
                    "episode_key": f"yam_v3/ep{ep}", "source_id": f"yam-ep{ep:05d}-top",
                    "kind": "yam", "sim": False, "raw_episode": f"{ROOT}#episode_index={ep}"})
    return out


def export_episode(row: dict, out_root: Path | None = None) -> str:
    import pandas as pd

    from manyworlds.bench.sources_extra.base import (
        choose_window, closed_from_opening, interaction_type, n_events, out_size, write_extra_source,
    )
    from manyworlds.bench.sources_extra.oxe import _decode_segment

    d = pd.read_parquet(row["data_file"], columns=["episode_index", "frame_index", "observation.state"])
    d = d[d["episode_index"] == row["episode_index"]].sort_values("frame_index")
    state = np.stack(d["observation.state"].to_numpy()).astype(np.float64)
    sig = state[:, list(GRIPPERS)]
    closed, ginfo = closed_from_opening(sig, 0.05)
    flipped = []
    if closed is not None:   # direction is undocumented: an arm whose gripper starts "closed" is flipped
        closed = closed.reshape(len(closed), -1)
        head = max(1, len(closed) // 20)
        for j in range(closed.shape[1]):
            if ginfo["thresholds"][j] is not None and closed[:head, j].mean() > 0.5:
                cj, _ = closed_from_opening(-sig[:, j], 0.05)
                closed[:, j] = cj
                flipped.append(j)
    T_all = len(state)
    s, e = choose_window(T_all, FPS, closed, MAX_S)
    t0 = row["from_ts"] + s / FPS
    frames = _decode_segment(row["video"], t0, t0 + (e - s) / FPS, FPS)
    T = min(len(frames), e - s)
    if T < int(3 * FPS):
        raise ValueError(f"{row['source_id']}: only {T} frames decoded")
    h, w = frames[0].shape[:2]
    size = out_size(w, h)
    if size != (w, h):
        import cv2

        frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames[:T]]
    frames = frames[:T]
    gt = {"object_centroid": np.full((T, 2), np.nan, np.float32)}
    if closed is not None:
        gt["gripper_closed"] = closed[s:s + T]
        gt["gripper_aperture_m"] = np.full(gt["gripper_closed"].shape, np.nan, np.float32)
    extra = {"dataset": "MolmoAct2-BimanualYAM (LeRobot v3, allenai)", "episode_key": row["episode_key"],
             "platform": "yam-bimanual", "embodiment_family": "bimanual", "config": "yam:bimanual",
             "cameras": row["cameras"], "calibrated_views": [], "video_file": row["video"],
             "clip": {"start": int(s), "end": int(s + T), "episode_length": int(T_all), "native_fps": FPS},
             "gripper_rule": f"observation.state[{list(GRIPPERS)}] hysteresis 35/65 %, flipped arms {flipped}",
             "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed, s, s + T),
             "license_note": "Apache-2.0 (HF dataset card)", "selection_rank": row["rank"]}
    return write_extra_source(
        domain="yam", source_id=row["source_id"], frames=frames, fps=FPS, gt=gt, embodiment="yam-bimanual",
        task=row["task"], task_sentence=row["lang"], interaction=interaction_type(row["lang"], True),
        camera=row["camera"], camera_moving=False, gt_kind="tracker_pseudo", robot_description=ROBOT, extra=extra,
        side_files={"robot_state.npz": {"state": state[s:s + T].astype(np.float32)}}, out_root=out_root)
