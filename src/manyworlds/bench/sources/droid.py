"""DROID real-robot sources (gt_kind = calibrated).

Robot quantities come from recorded joint state + DROID's calibrated exterior extrinsics:
Panda forward kinematics (Franka modified-DH) gives link-origin keypoints, projected with a
nominal ZED 2 intrinsic (DROID's LeRobot export ships no intrinsics; flagged in ``extra``).
Gripper state/aperture come from the Robotiq 2F-85 ``gripper_position`` (0 open .. 1 closed).
Robot mask, object mask/centroid, contact and at-rest are left for W1's tracker pseudo-GT
(``extra.gt_pending``). Only the two exterior cameras are used: the wrist extrinsics in this
export are a single constant, not per frame.
"""

from __future__ import annotations
import os

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import SourceRecord
from manyworlds.bench.sources.common import STAGING, in_frame, project, save_gt, stable_hash, write_source, write_video
from manyworlds.bench.sources.pool import is_reserved_for_eval, pool_rule

ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/droid_1000"))
STAGE = STAGING / "droid"
FPS = 15.0
CAMERAS = ("exterior_1_left", "exterior_2_left")
N_TARGET = 100
MIN_LEN, MAX_LEN = 60, 600
# ZED 2 left, HD720 fx ~= 522 px (DROID raw calibration range 520-535), scaled to the 320x180 export
NOMINAL_K = np.array([[522.0 / 4, 0, 160.0], [0, 522.0 / 4, 90.0], [0, 0, 1]])
ROBOTIQ_MAX_M = 0.085
ROBOT_DESCRIPTION = "Franka Emika Panda 7-DoF arm with Robotiq 2F-85 parallel gripper"

# Franka Panda modified DH: (a_{i-1}, d_i, alpha_{i-1})
PANDA_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
            (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]
FLANGE_D = 0.107
FINGERTIP_OFFSET_M = 0.16          # flange -> Robotiq 2F-85 fingertip centre along the approach axis (nominal)
KEYPOINT_NAMES = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "flange", "fingertip"]


def episode_key(ep: int) -> str:
    return f"episode_{ep:06d}"


def source_id(ep: int, cam: str) -> str:
    return f"droid-ep{ep:06d}-{cam.replace('_left', '').replace('_', '')}"


def _mdh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def panda_fk(q: np.ndarray) -> np.ndarray:
    """(7,) joints -> (10, 3) origins of link0..link7, flange and fingertip in the robot base frame."""
    T, pts = np.eye(4), [np.zeros(3)]
    for (a, d, alpha), th in zip(PANDA_DH, q):
        T = T @ _mdh(a, d, alpha, th)
        pts.append(T[:3, 3].copy())
    T = T @ _mdh(0, FLANGE_D, 0, 0)
    pts.append(T[:3, 3].copy())
    pts.append((T @ np.array([0, 0, FINGERTIP_OFFSET_M, 1]))[:3])
    return np.array(pts)


def euler_xyz(rpy: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", rpy).as_matrix()


def extrinsic_to_T_cw(ext: np.ndarray) -> np.ndarray:
    """DROID camera_extrinsics = camera pose in the robot base frame (xyz + extrinsic xyz Euler)."""
    T_wc = np.eye(4)
    T_wc[:3, :3], T_wc[:3, 3] = euler_xyz(ext[3:]), ext[:3]
    return np.linalg.inv(T_wc)


def verb(sentence: str) -> str:
    w = re.findall(r"[a-z]+", sentence.lower())
    return w[0] if w else ""


VERB_TYPE = {
    "put": "pick_place", "place": "pick_place", "pick": "pick_place", "move": "pick_place", "take": "pick_place",
    "remove": "pick_place", "stack": "pick_place", "open": "articulated", "close": "articulated",
    "push": "fine_contact", "press": "fine_contact", "turn": "fine_contact", "flip": "other", "fold": "other",
    "wipe": "other", "pour": "other", "unfold": "other",
}


def scan(eps: list[int]) -> list[dict]:
    import pandas as pd

    rows = []
    for ep in eps:
        p = ROOT / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["language_instruction", "building", "collector_id", "is_episode_successful"])
        lang = str(df["language_instruction"].iloc[0]).strip()
        rows.append({"episode": ep, "length": len(df), "lang": lang, "building": str(df["building"].iloc[0]),
                     "collector": str(df["collector_id"].iloc[0]), "success": bool(df["is_episode_successful"].iloc[0]),
                     "verb": verb(lang)})
    return rows


def select(rows: list[dict], n: int = N_TARGET) -> list[dict]:
    """Pool-reserved, successful, instructed, moderate-length episodes; round-robin over
    institution (building) then task verb, stable-hash order within a stratum."""
    ok = [r for r in rows if r["success"] and r["lang"] and MIN_LEN <= r["length"] <= MAX_LEN
          and is_reserved_for_eval("droid", episode_key(r["episode"]))]
    by_b = defaultdict(list)
    for r in sorted(ok, key=lambda r: stable_hash(f"droid:{r['episode']}")):
        by_b[r["building"]].append(r)
    for b in by_b:  # within an institution, alternate verbs
        by_v = defaultdict(list)
        for r in by_b[b]:
            by_v[r["verb"]].append(r)
        order, vs = [], sorted(by_v, key=lambda v: -len(by_v[v]))
        while any(by_v[v] for v in vs):
            for v in vs:
                if by_v[v]:
                    order.append(by_v[v].pop(0))
        by_b[b] = order
    picked, bs = [], sorted(by_b, key=lambda b: stable_hash(b))
    while len(picked) < n and any(by_b[b] for b in bs):
        for b in bs:
            if by_b[b] and len(picked) < n:
                picked.append(by_b[b].pop(0))
    for i, r in enumerate(picked):
        r["camera"] = CAMERAS[stable_hash(f"droidcam:{r['episode']}") % 2]
        r["interaction_type"] = VERB_TYPE.get(r["verb"], "other")
        r["rank"] = i
    return picked


def export_episode(row: dict, out_root: Path = STAGE) -> str:
    import imageio.v2 as iio
    import pandas as pd

    ep, cam = row["episode"], row["camera"]
    df = pd.read_parquet(ROOT / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
    reader = iio.get_reader(str(ROOT / "videos" / "chunk-000" / f"observation.images.{cam}" / f"episode_{ep:06d}.mp4"))
    frames = [f for f in reader.iter_data()]   # len(reader) is inf for these AV1 files; list() would fail
    reader.close()
    T = min(len(frames), len(df))
    frames, df = frames[:T], df.iloc[:T]
    H, W = frames[0].shape[:2]
    q = np.stack(df["observation.state.joint_position"].to_numpy()).astype(np.float64)
    tcp = np.stack(df["observation.state.cartesian_position"].to_numpy())[:, :3].astype(np.float64)
    grip = np.stack(df["observation.state.gripper_position"].to_numpy()).reshape(-1).astype(np.float64)
    ext = np.stack(df[f"camera_extrinsics.{cam}"].to_numpy()).astype(np.float64)
    kp_w = np.stack([panda_fk(q[t]) for t in range(T)])
    Tcw = np.stack([extrinsic_to_T_cw(ext[t]) for t in range(T)])
    kp, vis = [], []
    for t in range(T):
        uv, z = project(kp_w[t], NOMINAL_K, Tcw[t])
        kp.append(uv)
        vis.append(in_frame(uv, z, W, H))
    sid = source_id(ep, cam)
    sd = out_root / sid
    sd.mkdir(parents=True, exist_ok=True)
    write_video(frames, sd / "source.mp4", FPS)
    nan2 = np.full((T, 2), np.nan, np.float32)
    save_gt(sd / "gt.npz", keypoints=np.stack(kp).astype(np.float32), keypoint_visible=np.stack(vis),
            keypoint_names=np.array(KEYPOINT_NAMES), gripper_closed=grip > 0.5,
            gripper_aperture_m=((1.0 - np.clip(grip, 0, 1)) * ROBOTIQ_MAX_M).astype(np.float32),
            object_centroid=nan2)
    np.savez_compressed(sd / "camera.npz", K=np.tile(NOMINAL_K, (T, 1, 1)), T_world_to_cam=Tcw, keypoints_world=kp_w)
    fk_tcp = float(np.linalg.norm(kp_w[:, 8] - tcp, axis=1).mean())
    rec = SourceRecord(
        source_id=sid, domain="droid", tier="broad", embodiment="franka-panda+robotiq-2f85", task=row["lang"],
        interaction_type=row["interaction_type"], camera=cam, camera_moving=False, scene_condition="real",
        video_path=str((sd / "source.mp4").resolve()), gt_path=str((sd / "gt.npz").resolve()), gt_kind="calibrated",
        fps=FPS, num_frames=T, width=W, height=H, robot_description=ROBOT_DESCRIPTION, task_sentence=row["lang"],
        extra={
            "dataset": "DROID (droid_1000 LeRobot v2.1)", "episode_key": episode_key(ep), "building": row["building"],
            "collector_id": row["collector"], "verb": row["verb"], "pool_rule": pool_rule("droid"),
            "camera_file": str((sd / "camera.npz").resolve()),
            "intrinsics": "nominal ZED 2 (fx=fy=130.5 px at 320x180); DROID export has no intrinsics",
            "keypoints_from": "Panda modified-DH FK of observation.state.joint_position + camera_extrinsics; "
                              "visibility = in frame only (no occlusion reasoning)",
            "fk_flange_to_tcp_mean_m": fk_tcp,
            "gripper_closed_from": "gripper_position > 0.5", "gripper_aperture_from": "(1 - gripper_position) * 0.085 m",
            "gt_pending": ["robot_mask", "object_mask", "object_centroid", "contact", "object_at_rest"],
            "selection_rank": row["rank"],
        },
    )
    write_source(rec, sd)
    return sid
