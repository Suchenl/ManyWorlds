"""Open X-Embodiment subsets (gt_kind = tracker_pseudo; no calibration in any of them).

* ``oxe_bridge``: BridgeData V2 via the LeRobot v3 conversion (``nv-community/BridgeData2_LeRobot_v3``,
  5 Hz, WidowX). Episodes are segments of shared AV1 files; frames are located by timestamp.
  Gripper = ``observation.state[6]`` (larger = open).
* ``oxe_fractal`` (RT-1 / Google robot, 3 Hz), ``oxe_language_table`` (xArm planar pushing, 10 Hz),
  ``oxe_toto`` (Franka scooping/pouring, 30 Hz): RLDS TFRecords. TensorFlow lives in the ``openx`` env
  and has no video stack, so ``python -m manyworlds.bench.sources_extra.oxe dump <dataset>`` (openx env)
  parses the chosen shards and caches decoded clips + signals under ``outputs/bench/_w4b/oxe_cache/``;
  ``select``/``export_episode`` (robocasa env) read that cache. Shards come from the *end* of each split
  so W2's realism-pool OXE episodes (taken from the start of fractal) are not reused.
"""

from __future__ import annotations
import os

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
WORK = REPO / "outputs/bench/_w4b"
CACHE = WORK / "oxe_cache"
OXE = Path(os.path.expandvars("${MANYWORLDS_DATA}/open_x_embodiment"))
BRIDGE = Path(os.path.expandvars("${MANYWORLDS_DATA}/nv-community/BridgeData2_LeRobot_v3"))

RLDS = {
    "oxe_fractal": {"dir": "fractal20220817_data", "split": "train", "shards": list(range(1023, 1000, -1)), "n": 15,
                    "image": "steps/observation/image", "instr": "steps/observation/natural_language_instruction",
                    "gripper": ("steps/observation/gripper_closed", "closed_high"), "fps": 3.0,
                    "fps_source": "RT-1 paper (3 Hz control); not stored in RLDS",
                    "embodiment": "google-robot", "robot": "Google Robot (Everyday Robots) 7-DoF mobile manipulator"},
    "oxe_language_table": {"dir": "language_table", "split": "train", "shards": list(range(1023, 1000, -1)), "n": 12,
                           "image": "steps/observation/rgb", "instr": "steps/observation/instruction",
                           "gripper": None, "fps": 10.0,
                           "fps_source": "Language-Table / OXE dataset sheet (10 Hz); not stored in RLDS",
                           "embodiment": "xarm-pusher", "robot": "UFactory xArm 6 with a cylindrical pushing end effector"},
    "oxe_toto": {"dir": "toto", "split": "test", "shards": list(range(0, 52)), "n": 12,
                 "image": "steps/observation/image", "instr": "steps/observation/natural_language_instruction",
                 "gripper": ("steps/action/open_gripper", "open_high"), "fps": 30.0,
                 "fps_source": "TOTO paper (30 Hz joint-position control); not stored in RLDS",
                 "embodiment": "franka", "robot": "Franka Emika Panda 7-DoF arm (scooping / pouring tools)"},
}
MIN_S, MAX_S = 3.0, 20.0
BRIDGE_N = 15


def _shard_files(cfg: dict) -> list[Path]:
    d = OXE / cfg["dir"] / "0.1.0"
    out = []
    for i in cfg["shards"]:
        fs = sorted(d.glob(f"*-{cfg['split']}.tfrecord-{i:05d}-of-*"))
        out += fs
    return out


# --------------------------------------------------------------------------- openx env: dump

def dump(ds: str) -> None:
    """Run in the openx env (TensorFlow). Stops once 3x the target of usable episodes is cached."""
    import hashlib

    import tensorflow as tf

    cfg = RLDS[ds]
    out_dir = CACHE / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    lo, hi = int(MIN_S * cfg["fps"]), int(MAX_S * cfg["fps"] * 9)
    for shard in _shard_files(cfg):
        for k, raw in enumerate(tf.data.TFRecordDataset(str(shard))):
            ex = tf.train.Example.FromString(raw.numpy())
            f = ex.features.feature
            imgs = f[cfg["image"]].bytes_list.value
            T = len(imgs)
            if not (lo <= T <= hi):
                continue
            if cfg["instr"].endswith("/instruction"):             # language_table: int32 utf-8 codes, 512 per step
                codes = np.array(f[cfg["instr"]].int64_list.value, np.int64).reshape(T, -1)[0]
                instr = bytes(int(c) for c in codes if c > 0).decode("utf-8", "ignore")
            else:
                instr = f[cfg["instr"]].bytes_list.value[0].decode("utf-8", "ignore") if f[cfg["instr"]].bytes_list.value else ""
            g = None
            if cfg["gripper"]:
                key, _ = cfg["gripper"]
                fl = f[key]
                vals = list(fl.float_list.value) or list(fl.int64_list.value)
                if len(vals) >= T:
                    g = np.asarray(vals, np.float32).reshape(T, -1)[:, 0]
            frames = np.stack([tf.io.decode_image(b, channels=3).numpy() for b in imgs])
            ep_key = f"{shard.name}#{k}"
            sid = f"{ds.replace('_', '-')}-{hashlib.sha1(ep_key.encode()).hexdigest()[:10]}"
            np.savez_compressed(out_dir / f"{sid}.npz", frames=frames, gripper=g if g is not None else np.zeros(0))
            index.append({"source_id": sid, "episode_key": ep_key, "T": T, "instruction": instr,
                          "has_gripper": g is not None, "height": int(frames.shape[1]), "width": int(frames.shape[2])})
            if len(index) >= 3 * cfg["n"]:
                break
        if len(index) >= 3 * cfg["n"]:
            break
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    print(ds, len(index), "cached")


# --------------------------------------------------------------------------- robocasa env

def _bridge_episodes():
    import pandas as pd

    cols = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index", "dataset_from_index",
            "dataset_to_index"]
    for v in range(4):
        p = f"videos/observation.images.image_{v}/"
        cols += [p + "chunk_index", p + "file_index", p + "from_timestamp", p + "to_timestamp"]
    cols += [f"stats/observation.images.image_{v}/max" for v in range(4)]
    return pd.read_parquet(BRIDGE / "meta/episodes/chunk-000/file-000.parquet", columns=cols)


def _nonblank(stat) -> bool:
    try:
        return float(np.max(np.concatenate([np.ravel(np.asarray(x, dtype=object).tolist()) for x in stat]).astype(float))) > 0
    except Exception:
        return False


def select(ds: str) -> list[dict]:
    from manyworlds.bench.sources.common import stable_hash
    from manyworlds.bench.sources_extra.base import pick_round_robin

    if ds == "oxe_bridge":
        df = _bridge_episodes()
        fps = 5.0
        df = df[(df["length"] >= int(2 * MIN_S * fps)) & (df["length"] <= int(MAX_S * fps))]
        df = df[df["tasks"].map(lambda t: len(t) > 0 and len(str(t[0]).strip()) > 3)]
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in df.sample(n=min(len(df), 3000), random_state=0).itertuples(index=False):
            r = r._asdict() if hasattr(r, "_asdict") else dict(r)
            task = str(r["tasks"][0]).strip()
            verb = task.split()[0].lower()
            if len(groups[verb]) >= 3:
                continue
            groups[verb].append({"episode_index": int(r["episode_index"]), "task": task, "length": int(r["length"])})
        rows = pick_round_robin(dict(groups), BRIDGE_N, salt="bridge:")
        full = df.set_index("episode_index")
        out = []
        for i, r in enumerate(rows):
            e = full.loc[r["episode_index"]]
            cams = [f"image_{v}" for v in range(4) if _nonblank(e[f"stats/observation.images.image_{v}/max"])]
            cam = "image_0" if (i % 4 != 3 or len(cams) < 2) else cams[1]
            p = f"videos/observation.images.{cam}/"
            out.append({**r, "domain": ds, "camera": cam, "cameras": cams, "rank": i,
                        "video": str(BRIDGE / f"videos/observation.images.{cam}/chunk-{int(e[p + 'chunk_index']):03d}/file-{int(e[p + 'file_index']):03d}.mp4"),
                        "from_ts": float(e[p + "from_timestamp"]), "to_ts": float(e[p + "to_timestamp"]),
                        "data_file": str(BRIDGE / f"data/chunk-{int(e['data/chunk_index']):03d}/file-{int(e['data/file_index']):03d}.parquet"),
                        "episode_key": f"bridge_lerobot_v3/ep{r['episode_index']}",
                        "source_id": f"oxe-bridge-ep{r['episode_index']:05d}-{cam.replace('_', '')}"})
        return out
    cfg = RLDS[ds]
    idx = json.loads((CACHE / ds / "index.json").read_text())
    groups = defaultdict(list)
    for r in sorted(idx, key=lambda r: stable_hash(f"{ds}:{r['episode_key']}")):
        if cfg["gripper"] and not r["has_gripper"]:
            continue
        key = (r["instruction"] or "?").split()[0].lower() if r["instruction"] else "?"
        groups[key].append(r)
    rows = pick_round_robin(dict(groups), cfg["n"], salt=f"{ds}:")
    for i, r in enumerate(rows):
        r.update({"domain": ds, "rank": i, "camera": cfg["image"].split("/")[-1]})
    return rows


def _decode_segment(path: str, t0: float, t1: float, fps: float) -> list[np.ndarray]:
    import av

    frames = []
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 2.0) / s.time_base), stream=s, any_frame=False, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < t0 - 0.5 / fps:
                continue
            if t > t1 - 0.5 / fps:
                break
            frames.append(f.to_ndarray(format="rgb24"))
    return frames


def export_episode(row: dict, out_root: Path | None = None) -> str:
    from manyworlds.bench.sources_extra.base import (
        choose_window, closed_from_opening, interaction_type, n_events, write_extra_source,
    )

    ds = row["domain"]
    if ds == "oxe_bridge":
        import pandas as pd

        fps = 5.0
        frames = _decode_segment(row["video"], row["from_ts"], row["to_ts"], fps)
        d = pd.read_parquet(row["data_file"], columns=["episode_index", "frame_index", "observation.state"])
        d = d[d["episode_index"] == row["episode_index"]].sort_values("frame_index")
        state = np.stack(d["observation.state"].to_numpy())
        T = min(len(frames), len(state))
        if abs(len(frames) - len(state)) > 1:
            raise ValueError(f"{row['source_id']}: {len(frames)} frames vs {len(state)} states")
        frames, g = frames[:T], state[:T, 6]
        closed, ginfo = closed_from_opening(g, 0.2)
        gt = {"gripper_aperture_m": np.full(T, np.nan, np.float32), "object_centroid": np.full((T, 2), np.nan, np.float32)}
        if closed is not None:
            gt["gripper_closed"] = closed
        extra = {"dataset": "BridgeData V2 (LeRobot v3 conversion, nv-community/BridgeData2_LeRobot_v3)",
                 "episode_key": row["episode_key"], "config": "oxe_bridge:widowx", "platform": "widowx250",
                 "cameras": row["cameras"], "calibrated_views": [], "video_file": row["video"],
                 "video_segment_s": [row["from_ts"], row["to_ts"]],
                 "clip": {"start": 0, "end": T, "episode_length": int(row["length"])},
                 "gripper_rule": "observation.state[6] (larger = open), hysteresis 35/65 %",
                 "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed, 0, T),
                 "license_note": "LeRobot v3 conversion card: openmdw-1.1; upstream BridgeData V2: CC BY 4.0",
                 "pool_overlap_note": "W2 realism pool uses 350 BridgeData-V2 raw-slice trajectories; LeRobot episode ids "
                                      "cannot be mapped to them, so a tiny overlap chance remains",
                 "selection_rank": row["rank"]}
        return write_extra_source(
            domain=ds, source_id=row["source_id"], frames=frames, fps=fps, gt=gt, embodiment="widowx250",
            task=row["task"], task_sentence=row["task"], interaction=interaction_type(row["task"]),
            camera=row["camera"], camera_moving=False, gt_kind="tracker_pseudo",
            robot_description="Trossen WidowX 250 6-DoF arm with parallel gripper", extra=extra, out_root=out_root)

    cfg = RLDS[ds]
    z = np.load(CACHE / ds / f"{row['source_id']}.npz")
    frames_all, g = z["frames"], z["gripper"]
    fps = cfg["fps"]
    closed_all, ginfo = None, {}
    if cfg["gripper"] and len(g):
        sig = g if cfg["gripper"][1] == "open_high" else -g
        closed_all, ginfo = closed_from_opening(sig, 0.5)
    s, e = choose_window(len(frames_all), fps, closed_all, MAX_S)
    frames = list(frames_all[s:e])
    T = len(frames)
    gt = {"gripper_aperture_m": np.full(T, np.nan, np.float32), "object_centroid": np.full((T, 2), np.nan, np.float32)}
    if closed_all is not None:
        gt["gripper_closed"] = closed_all[s:e]
    instr = row["instruction"]
    extra = {"dataset": f"Open X-Embodiment RLDS {cfg['dir']} 0.1.0 ({cfg['split']} split, tail shards)",
             "episode_key": row["episode_key"], "config": f"{ds}:{cfg['embodiment']}", "platform": cfg["embodiment"],
             "cameras": [cfg["image"].split("/")[-1]], "calibrated_views": [],
             "clip": {"start": int(s), "end": int(e), "episode_length": int(len(frames_all))},
             "fps_source": cfg["fps_source"],
             "gripper_rule": (f"{cfg['gripper'][0]} ({cfg['gripper'][1]}), hysteresis" if cfg["gripper"] else "no gripper (pusher)"),
             "gripper_threshold_info": ginfo, "close_events_in_clip": n_events(closed_all, s, e),
             "selection_rank": row["rank"]}
    inter = "fine_contact" if ds == "oxe_language_table" else interaction_type(instr)
    return write_extra_source(
        domain=ds, source_id=row["source_id"], frames=frames, fps=fps, gt=gt, embodiment=cfg["embodiment"],
        task=instr or ds, task_sentence=instr, interaction=inter, camera=row["camera"], camera_moving=False,
        gt_kind="tracker_pseudo", robot_description=cfg["robot"], extra=extra, out_root=out_root)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "dump":
        for d in sys.argv[2:]:
            dump(d)
