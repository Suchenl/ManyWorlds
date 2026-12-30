"""Minimal LeRobot v2.1 dataset writer + structural validator (no ``lerobot`` dependency).

Layout (codebase_version v2.1, what ``lerobot<=0.3.x`` ``LeRobotDataset(repo_id, root=...)`` reads):

  data/chunk-000/episode_000000.parquet
  videos/chunk-000/<video_key>/episode_000000.mp4
  meta/info.json  meta/episodes.jsonl  meta/tasks.jsonl  meta/episodes_stats.jsonl  meta/stats.json
  meta/manyworlds_episodes.jsonl          per-episode provenance / scores (ManyWorlds extension)

One dataset holds one action space: every episode must share fps, state / action dims and video size.
Videos are copied byte-for-byte (no re-encode), so parquet row i is decoded video frame i at
``timestamp = i / fps``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

CODEBASE_VERSION = "v2.1"
CHUNK = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
EXTRA_META = "meta/manyworlds_episodes.jsonl"


def probe_video(path: str | Path) -> dict:
    """Decoded frame count (frames are counted, not read from the header), fps, size, codec."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        info = {"codec": s.codec_context.name, "width": s.codec_context.width, "height": s.codec_context.height,
                "fps": float(s.average_rate) if s.average_rate else None, "pix_fmt": s.codec_context.pix_fmt,
                "has_audio": bool(c.streams.audio)}
        info["frames"] = sum(1 for _ in c.decode(video=0))
    return info


def video_stats(path: str | Path, n_sample: int = 32) -> dict:
    """Per-channel min/max/mean/std of frames in [0, 1], shape (3, 1, 1) like lerobot's image stats."""
    import av

    frames = []
    with av.open(str(path)) as c:
        all_frames = [f for f in c.decode(video=0)]
    pick = np.unique(np.linspace(0, len(all_frames) - 1, min(n_sample, len(all_frames))).round().astype(int))
    for i in pick:
        a = all_frames[i].to_ndarray(format="rgb24")
        frames.append(a[::4, ::4].astype(np.float32) / 255.0)
    x = np.stack(frames)                       # (N, h, w, 3)
    ch = x.reshape(-1, 3)
    shape = lambda v: v.reshape(3, 1, 1).tolist()
    return {"min": shape(ch.min(0)), "max": shape(ch.max(0)), "mean": shape(ch.mean(0)), "std": shape(ch.std(0)),
            "count": [int(len(pick))]}


def array_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    x = x.reshape(len(x), -1)
    return {"min": np.nanmin(x, 0).tolist(), "max": np.nanmax(x, 0).tolist(), "mean": np.nanmean(x, 0).tolist(),
            "std": np.nanstd(x, 0).tolist(), "count": [int(len(x))]}


def aggregate(stats: list[dict]) -> dict:
    out = {}
    for k in stats[0]:
        mean = np.stack([np.asarray(s[k]["mean"], np.float64) for s in stats])
        std = np.stack([np.asarray(s[k]["std"], np.float64) for s in stats])
        cnt = np.array([s[k]["count"][0] for s in stats], np.float64).reshape((-1,) + (1,) * (mean.ndim - 1))
        tot = cnt.sum()
        m = (mean * cnt).sum(0) / tot
        var = (((std ** 2) + (mean - m) ** 2) * cnt).sum(0) / tot
        out[k] = {"min": np.min(np.stack([np.asarray(s[k]["min"]) for s in stats]), 0).tolist(),
                  "max": np.max(np.stack([np.asarray(s[k]["max"]) for s in stats]), 0).tolist(),
                  "mean": m.tolist(), "std": np.sqrt(var).tolist(), "count": [int(tot)]}
    return out


class LeRobotV21Writer:
    def __init__(self, root: str | Path, *, fps: int, robot_type: str, video_key: str, video_info: dict,
                 state_names: list[str], action_names: list[str], extra_float: tuple[str, ...] = ("source_timestamp",),
                 extra_int: tuple[str, ...] = ("source_frame_index",), link_videos: bool = False):
        self.root = Path(root)
        self.fps = int(fps)
        self.robot_type = robot_type
        self.video_key = video_key
        self.vinfo = video_info
        self.state_names, self.action_names = list(state_names), list(action_names)
        self.extra_float, self.extra_int = tuple(extra_float), tuple(extra_int)
        self.link_videos = link_videos
        self.tasks: dict[str, int] = {}
        self.episodes: list[dict] = []
        self.ep_stats: list[dict] = []
        self.extra_meta: list[dict] = []
        self.n_frames = 0
        if (self.root / "meta" / "info.json").exists():
            raise FileExistsError(f"{self.root} already holds a dataset; write to a fresh directory")

    # ------------------------------------------------------------------ features
    def features(self) -> dict:
        v = self.vinfo
        f = {
            self.video_key: {"dtype": "video", "shape": [v["height"], v["width"], 3], "names": ["height", "width", "channels"],
                             "info": {"video.fps": float(self.fps), "video.height": v["height"], "video.width": v["width"],
                                      "video.channels": 3, "video.codec": v.get("codec", "h264"),
                                      "video.pix_fmt": v.get("pix_fmt", "yuv420p"), "video.is_depth_map": False,
                                      "has_audio": bool(v.get("has_audio", False))}},
            "observation.state": {"dtype": "float32", "shape": [len(self.state_names)], "names": self.state_names},
            "action": {"dtype": "float32", "shape": [len(self.action_names)], "names": self.action_names},
        }
        for k in self.extra_float:
            f[k] = {"dtype": "float32", "shape": [1], "names": None}
        for k in self.extra_int:
            f[k] = {"dtype": "int64", "shape": [1], "names": None}
        for k, dt in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                      ("index", "int64"), ("task_index", "int64")):
            f[k] = {"dtype": dt, "shape": [1], "names": None}
        return f

    # ------------------------------------------------------------------ episodes
    def add_episode(self, video: str | Path, state: np.ndarray, action: np.ndarray, task: str,
                    extra_cols: dict[str, np.ndarray] | None = None, meta: dict | None = None,
                    episode_fields: dict | None = None) -> int:
        import pyarrow as pa
        import pyarrow.parquet as pq

        ep = len(self.episodes)
        T = len(state)
        if len(action) != T or state.shape[1] != len(self.state_names) or action.shape[1] != len(self.action_names):
            raise ValueError(f"episode {ep}: state {state.shape} / action {action.shape} do not match the dataset")
        chunk = ep // CHUNK
        ti = self.tasks.setdefault(task, len(self.tasks))
        ts = (np.arange(T) / self.fps).astype(np.float32)
        cols = {
            "observation.state": pa.array(list(np.asarray(state, np.float32)), type=pa.list_(pa.float32(), state.shape[1])),
            "action": pa.array(list(np.asarray(action, np.float32)), type=pa.list_(pa.float32(), action.shape[1])),
        }
        extra_cols = extra_cols or {}
        for k in self.extra_float:
            cols[k] = pa.array(np.asarray(extra_cols[k], np.float32))
        for k in self.extra_int:
            cols[k] = pa.array(np.asarray(extra_cols[k], np.int64))
        cols.update({"timestamp": pa.array(ts), "frame_index": pa.array(np.arange(T, dtype=np.int64)),
                     "episode_index": pa.array(np.full(T, ep, np.int64)),
                     "index": pa.array(np.arange(self.n_frames, self.n_frames + T, dtype=np.int64)),
                     "task_index": pa.array(np.full(T, ti, np.int64))})
        dp = self.root / DATA_PATH.format(episode_chunk=chunk, episode_index=ep)
        dp.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), dp)
        vp = self.root / VIDEO_PATH.format(episode_chunk=chunk, video_key=self.video_key, episode_index=ep)
        vp.parent.mkdir(parents=True, exist_ok=True)
        if self.link_videos:
            vp.symlink_to(Path(video).resolve())
        else:
            shutil.copyfile(video, vp)
        st = {self.video_key: video_stats(vp), "observation.state": array_stats(state), "action": array_stats(action)}
        for k in self.extra_float + self.extra_int:
            st[k] = array_stats(extra_cols[k])
        for k, arr in (("timestamp", ts), ("frame_index", np.arange(T)), ("episode_index", np.full(T, ep)),
                       ("index", np.arange(self.n_frames, self.n_frames + T)), ("task_index", np.full(T, ti))):
            st[k] = array_stats(arr)
        self.ep_stats.append({"episode_index": ep, "stats": st})
        self.episodes.append({"episode_index": ep, "tasks": [task], "length": int(T), **(episode_fields or {})})
        self.extra_meta.append({"episode_index": ep, **(meta or {})})
        self.n_frames += T
        return ep

    def finalize(self, extra_info: dict | None = None) -> Path:
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        n = len(self.episodes)
        info = {
            "codebase_version": CODEBASE_VERSION, "robot_type": self.robot_type, "total_episodes": n,
            "total_frames": self.n_frames, "total_tasks": len(self.tasks), "total_videos": n,
            "total_chunks": (n - 1) // CHUNK + 1 if n else 0, "chunks_size": CHUNK, "fps": self.fps,
            "splits": {"train": f"0:{n}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
            "features": self.features(),
        }
        if extra_info:
            info["manyworlds"] = extra_info
        (meta / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

        def jl(name, rows):
            with open(meta / name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        jl("episodes.jsonl", self.episodes)
        jl("tasks.jsonl", [{"task_index": i, "task": t} for t, i in sorted(self.tasks.items(), key=lambda x: x[1])])
        jl("episodes_stats.jsonl", self.ep_stats)
        jl(Path(EXTRA_META).name, self.extra_meta)
        if self.ep_stats:
            (meta / "stats.json").write_text(json.dumps(aggregate([s["stats"] for s in self.ep_stats]), indent=1))
        return self.root


# --------------------------------------------------------------------------- reading / validation

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def load_episode(root: str | Path, ep: int):
    """(info, parquet DataFrame, video path, ManyWorlds meta) of one episode."""
    import pandas as pd

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    chunk = ep // int(info["chunks_size"])
    df = pd.read_parquet(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep))
    vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    vids = {k: root / info["video_path"].format(episode_chunk=chunk, video_key=k, episode_index=ep) for k in vkeys}
    extra = {}
    if (root / EXTRA_META).exists():
        extra = {m["episode_index"]: m for m in read_jsonl(root / EXTRA_META)}.get(ep, {})
    return info, df, vids, extra


def validate(root: str | Path, decode: bool = True) -> dict:
    """Structural check of a v2.1 dataset: required files, totals, per-episode row count == video
    frames, timestamps == frame_index / fps, contiguous global index, feature dims, stats keys."""
    root = Path(root)
    errors: list[str] = []
    info = json.loads((root / "meta" / "info.json").read_text())
    for f in ("episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl"):
        if not (root / "meta" / f).exists():
            errors.append(f"missing meta/{f}")
    eps = read_jsonl(root / "meta" / "episodes.jsonl")
    stats = {s["episode_index"]: s["stats"] for s in read_jsonl(root / "meta" / "episodes_stats.jsonl")}
    tasks = {t["task_index"] for t in read_jsonl(root / "meta" / "tasks.jsonl")}
    feats = info["features"]
    if info["codebase_version"] != CODEBASE_VERSION:
        errors.append(f"codebase_version {info['codebase_version']}")
    if len(eps) != info["total_episodes"]:
        errors.append(f"episodes.jsonl {len(eps)} != total_episodes {info['total_episodes']}")
    fps = info["fps"]
    nxt = 0
    total = 0
    for e in eps:
        ep = e["episode_index"]
        _, df, vids, _ = load_episode(root, ep)
        T = len(df)
        total += T
        if T != e["length"]:
            errors.append(f"ep {ep}: {T} rows != length {e['length']}")
        if not np.allclose(df["timestamp"].to_numpy(), df["frame_index"].to_numpy() / fps, atol=1e-4):
            errors.append(f"ep {ep}: timestamps != frame_index / fps")
        if df["index"].iloc[0] != nxt or not np.all(np.diff(df["index"].to_numpy()) == 1):
            errors.append(f"ep {ep}: global index not contiguous")
        nxt = int(df["index"].iloc[-1]) + 1
        if not set(df["task_index"].unique()) <= tasks:
            errors.append(f"ep {ep}: unknown task_index")
        for k in ("observation.state", "action"):
            d = len(df[k].iloc[0])
            if d != feats[k]["shape"][0]:
                errors.append(f"ep {ep}: {k} dim {d} != {feats[k]['shape'][0]}")
        if set(stats.get(ep, {})) != set(feats):
            errors.append(f"ep {ep}: episodes_stats keys differ from features")
        for k, vp in vids.items():
            if not vp.exists():
                errors.append(f"ep {ep}: missing video {vp}")
            elif decode:
                v = probe_video(vp)
                if v["frames"] != T:
                    errors.append(f"ep {ep}: video {v['frames']} frames != {T} rows")
                if v["fps"] is None or abs(v["fps"] - fps) > 1e-3:
                    errors.append(f"ep {ep}: video fps {v['fps']} != {fps}")
                if [v["height"], v["width"]] != feats[k]["shape"][:2]:
                    errors.append(f"ep {ep}: video {v['height']}x{v['width']} != feature shape {feats[k]['shape'][:2]}")
    if total != info["total_frames"]:
        errors.append(f"total_frames {info['total_frames']} != {total}")
    return {"root": str(root), "ok": not errors, "episodes": len(eps), "frames": total, "errors": errors}
