"""RoboMIND 2.0 real-robot sources (gt_kind = tracker_pseudo).

Only the Tianyi mobile bimanual subset is available locally (10 shelf tasks, ``camera_top``
RealSense D435 colour, no camera calibration). Recorded robot quantities give the gripper
state; every image-space field (keypoints, masks, centroid, contact, at-rest) is left for W1's
tracker pseudo-GT (``extra.gt_pending``).
"""

from __future__ import annotations
import os

from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import SourceRecord
from manyworlds.bench.sources.common import STAGING, save_gt, stable_hash, write_source, write_video
from manyworlds.bench.sources.pool import is_reserved_for_eval, pool_rule

ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/RoboMIND2.0/"
            "RoboMIND2.0-Tianyi-mobile/data/tienyi_mobile"))
STAGE = STAGING / "robomind2"
CAMERA = "camera_top"
N_PER_TASK = 10
MIN_LEN, MAX_LEN = 100, 900
OUT_W, OUT_H = 640, 360            # half of the 1280x720 D435 stream
# puppet end_effector_*_position rises at the grasp, holds while carrying, falls at release
GRIP_CLOSED_THRESH = 0.3
EMBODIMENT = "tianyi-mobile-bimanual"
ROBOT_DESCRIPTION = "Tianyi mobile dual-arm robot: wheeled base with two 7-DoF arms and parallel grippers"


def task_type(task: str) -> str:
    if task.startswith("wipe"):
        return "other"
    return "pick_place"


def source_id(task: str, ep_dir: str) -> str:
    return f"rm2-{task.replace('_', '')[:40]}-{ep_dir.replace('_', '')}-top"


def list_episodes() -> dict[str, list[str]]:
    """{task: [episode_dir]} from the two-level directory listing (no recursive walk)."""
    out = {}
    for t in sorted(p.name for p in ROOT.iterdir() if p.is_dir()):
        d = ROOT / t / "success_episodes"
        out[t] = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    return out


def select(n_per_task: int = N_PER_TASK) -> list[dict]:
    import h5py

    rows = []
    for task, eps in list_episodes().items():
        keys = [e for e in eps if is_reserved_for_eval("robomind2", f"{task}/{e}")]
        keys = sorted(keys, key=lambda e: stable_hash(f"robomind2:{task}/{e}"))
        picked = []
        for e in keys:
            f = ROOT / task / "success_episodes" / e / "data" / "trajectory.hdf5"
            try:
                with h5py.File(f, "r") as h:
                    T = len(h[f"camera_observations/color_images/{CAMERA}"])
            except Exception:
                continue
            if MIN_LEN <= T <= MAX_LEN:
                picked.append({"task": task, "episode_dir": e, "length": T, "interaction_type": task_type(task)})
            if len(picked) == n_per_task:
                break
        rows += picked
    for i, r in enumerate(rows):
        r["rank"] = i
    return rows


def export_episode(row: dict, out_root: Path = STAGE) -> str:
    import cv2
    import h5py

    task, e = row["task"], row["episode_dir"]
    with h5py.File(ROOT / task / "success_episodes" / e / "data" / "trajectory.hdf5", "r") as h:
        enc = h[f"camera_observations/color_images/{CAMERA}"][()]
        ts = h["camera_observations/timestamp"][()]
        grip = np.stack([h[f"puppet/end_effector_{a}_position_align/data"][()].reshape(-1) for a in ("left", "right")], 1)
        arms = np.concatenate([h[f"puppet/arm_{a}_position_align/data"][()] for a in ("left", "right")], 1)
        twist = h["puppet/chassis_twist_align/data"][()]
        head = h["puppet/head_position_align/data"][()]
    moving = bool(np.abs(twist).max() > 1e-3 or np.ptp(head, axis=0).max() > 1e-3)
    frames = [cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1], (OUT_W, OUT_H),
                         interpolation=cv2.INTER_AREA) for b in enc]
    T = len(frames)
    dur = float(ts[-1] - ts[0])
    fps = round(T / dur, 1) if dur > 0 else 20.0     # timestamps are whole seconds -> approximate
    sid = source_id(task, e)
    sd = out_root / sid
    sd.mkdir(parents=True, exist_ok=True)
    write_video(frames, sd / "source.mp4", fps)
    save_gt(sd / "gt.npz", gripper_closed=grip[:T] > GRIP_CLOSED_THRESH,
            gripper_aperture_m=np.full((T, 2), np.nan, np.float32),
            object_centroid=np.full((T, 2), np.nan, np.float32))
    np.savez_compressed(sd / "robot_state.npz", gripper_raw=grip[:T], arm_joints=arms[:T])
    sentence = task.replace("_", " ")
    rec = SourceRecord(
        source_id=sid, domain="robomind2", tier="broad", embodiment=EMBODIMENT, task=task,
        interaction_type=row["interaction_type"], camera=CAMERA, camera_moving=moving, scene_condition="real",
        video_path=str((sd / "source.mp4").resolve()), gt_path=str((sd / "gt.npz").resolve()),
        gt_kind="tracker_pseudo", fps=fps, num_frames=T, width=OUT_W, height=OUT_H,
        robot_description=ROBOT_DESCRIPTION, task_sentence=sentence[0].upper() + sentence[1:],
        extra={
            "dataset": "RoboMIND 2.0 Tianyi-mobile", "episode_key": f"{task}/{e}", "pool_rule": pool_rule("robomind2"),
            "camera_model": "RealSense D435if (uncalibrated in this release)", "resized_from": [1280, 720],
            "fps_from": "frame count / whole-second timestamp span (approximate)",
            "gripper_closed_from": f"puppet end_effector_*_position > {GRIP_CLOSED_THRESH} (left, right; "
                                   "high = closed, inferred from grasp/hold/release profile)",
            "gripper_aperture_from": "unknown unit -> NaN",
            "robot_state_file": str((sd / "robot_state.npz").resolve()),
            "camera_moving_from": "puppet chassis twist or head joints change",
            "gt_pending": ["keypoints", "keypoint_visible", "keypoint_names", "robot_mask", "object_mask",
                           "object_centroid", "contact", "object_at_rest"],
            "selection_rank": row["rank"],
        },
    )
    write_source(rec, sd)
    return sid


def strata_counts(rows: list[dict]) -> dict:
    c = defaultdict(int)
    for r in rows:
        c[r["task"]] += 1
    return dict(c)
