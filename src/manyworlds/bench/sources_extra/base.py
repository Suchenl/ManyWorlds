"""Shared helpers for the W4b extra sources: decoding, clip windows, gripper signals, tar access,
record assembly. Builders stage into ``outputs/bench/_staging/<domain>/<source_id>/`` exactly like
W4's builders; ``scripts/bench_sources_extra.py finalize`` publishes them with W4's ``materialize``.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from manyworlds.bench.paths import BENCH_OUT
from manyworlds.bench.schema import GT_KEYS, SourceRecord
from manyworlds.bench.sources.common import STAGING, save_gt, stable_hash, write_source, write_video

SOURCE_SET = "w4b_extra"
WORK = BENCH_OUT / "_w4b"                   # tar indexes, logs (derived data; never the raw dataset dirs)
MAX_SIDE = 640                              # longest output side, same scale as DROID/RoboMIND2 sources
MAX_S, MIN_S = 20.0, 3.0                    # clip length bounds in seconds

# domain -> (license, non-commercial)
LICENSES: dict[str, tuple[str, bool]] = {
    "robocoin": ("Apache-2.0 (gated, application required)", False),
    "agibot": ("CC BY-NC-SA 4.0", True),
    "rh20t": ("RH20T terms (rh20t.github.io; research use, not verified locally)", False),
    "galaxea": ("CC BY-NC-SA 4.0", True),
    "table30": ("RoboChallenge Table30 (no license stated in the local mirror README)", False),
    "oxe_bridge": ("BridgeData V2: CC BY 4.0; LeRobot v3 conversion card: openmdw-1.1", False),
    "oxe_fractal": ("CC BY 4.0", False),
    "oxe_language_table": ("CC BY 4.0", False),
    "oxe_toto": ("CC BY 4.0", False),
    "realsource": ("CC BY-NC-SA 4.0", True),
    "dexora": ("MIT", False),
    "robomind1": ("Apache-2.0", False),
    "libero": ("MIT (code) / CC BY 4.0 (data)", False),
    "yam": ("Apache-2.0", False),
}

VERB_TYPE = {
    "put": "pick_place", "place": "pick_place", "pick": "pick_place", "move": "pick_place", "take": "pick_place",
    "remove": "pick_place", "stack": "pick_place", "grab": "pick_place", "grasp": "pick_place", "insert": "pick_place",
    "hang": "pick_place", "store": "pick_place", "storage": "pick_place", "arrange": "pick_place", "sort": "pick_place",
    "pack": "pick_place", "load": "pick_place", "unload": "pick_place", "transfer": "pick_place", "carry": "pick_place",
    "open": "articulated", "close": "articulated", "pull": "articulated", "drawer": "articulated",
    "push": "fine_contact", "press": "fine_contact", "turn": "fine_contact", "plug": "fine_contact",
    "unplug": "fine_contact", "scan": "fine_contact", "click": "fine_contact", "switch": "fine_contact",
    "wipe": "other", "pour": "other", "fold": "other", "unfold": "other", "flip": "other", "sweep": "other",
    "scoop": "other", "clean": "other", "water": "other", "stir": "other", "cut": "other",
}


def interaction_type(text: str, bimanual: bool = False) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    for w in words[:4]:
        if w in VERB_TYPE:
            return VERB_TYPE[w]
    for w in words:
        if w in VERB_TYPE:
            return VERB_TYPE[w]
    return "bimanual" if bimanual else "other"


def stage_dir(domain: str) -> Path:
    return STAGING / domain


def out_size(w: int, h: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    s = min(1.0, max_side / max(w, h))
    return int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2


def _resize(a: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    if size is None or (a.shape[1], a.shape[0]) == tuple(size):
        return a
    import cv2

    return cv2.resize(a, tuple(size), interpolation=cv2.INTER_AREA)


def decode_video(src: str | Path | bytes, start: int = 0, end: int | None = None, stride: int = 1,
                 size: tuple[int, int] | None = None) -> list[np.ndarray]:
    """Sequential PyAV decode of frames [start, end) every `stride` (seeking can land on the wrong
    frame for AV1/long-GOP files). `src` is a path or the raw container bytes."""
    import av

    frames = []
    handle = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    with av.open(handle) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i < start:
                continue
            if end is not None and i >= end:
                break
            if (i - start) % stride == 0:
                frames.append(_resize(f.to_ndarray(format="rgb24"), size))
    return frames


def video_meta(src: str | Path | bytes) -> dict:
    import av

    handle = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    with av.open(handle) as c:
        s = c.streams.video[0]
        return {"codec": s.codec_context.name, "width": s.codec_context.width, "height": s.codec_context.height,
                "fps": float(s.average_rate) if s.average_rate else None, "frames": int(s.frames or 0)}


# --------------------------------------------------------------------------- gripper / windows

def closed_from_opening(x: np.ndarray, min_range: float) -> tuple[np.ndarray | None, dict]:
    """Per-arm binary closed state from an opening-like signal (larger = more open).
    Hysteresis thresholds at 35 % / 65 % of the episode's 2nd..98th percentile range (closes below
    the lower, reopens above the upper); an arm whose gripper never moves by `min_range` stays
    False and gets threshold None; returns None when no arm moves (state unknown, not guessed)."""
    x = np.asarray(x, np.float64)
    x2 = x.reshape(len(x), -1)
    out = np.zeros(x2.shape, bool)
    info = {"thresholds": [], "ranges": []}
    ok = False
    for j in range(x2.shape[1]):
        lo, hi = np.nanpercentile(x2[:, j], [2, 98])
        info["ranges"].append([float(lo), float(hi)])
        if hi - lo < min_range:
            info["thresholds"].append(None)
            continue
        t_close, t_open = lo + 0.35 * (hi - lo), lo + 0.65 * (hi - lo)
        info["thresholds"].append([float(t_close), float(t_open)])
        state = bool(x2[0, j] < 0.5 * (lo + hi))
        for t in range(len(x2)):
            v = x2[t, j]
            if state and v > t_open:
                state = False
            elif not state and v < t_close:
                state = True
            out[t, j] = state
        ok = True
    if not ok:
        return None, info
    return (out[:, 0] if x.ndim == 1 else out), info


def close_onsets(closed: np.ndarray | None) -> np.ndarray:
    if closed is None:
        return np.zeros(0, int)
    c = np.asarray(closed, bool).reshape(len(closed), -1)
    on = np.zeros(len(c), bool)
    on[1:] = (c[1:] & ~c[:-1]).any(1)
    return np.nonzero(on)[0]


def choose_window(T: int, fps: float, closed: np.ndarray | None = None, max_s: float = MAX_S,
                  lead: float = 0.3) -> tuple[int, int]:
    """<= max_s window. With a gripper signal: start `lead` of the window before the first close
    onset so the approach, grasp and transport are inside; otherwise the episode middle."""
    L = min(T, int(round(max_s * fps)))
    on = close_onsets(closed)
    if len(on):
        s = int(on[0] - lead * L)
    else:
        s = (T - L) // 2
    s = int(min(max(0, s), T - L))
    return s, s + L


def n_events(closed: np.ndarray | None, s: int, e: int) -> int:
    if closed is None:
        return 0
    return int(len(close_onsets(np.asarray(closed)[s:e])))


# --------------------------------------------------------------------------- tar access

class ConcatFile(io.RawIOBase):
    """Read-only seekable view over split archive parts (``x.tar-aa``, ``x.tar-ab`` ...)."""

    def __init__(self, parts: Iterable[str | Path]):
        self.parts = [Path(p) for p in parts]
        self.sizes = [p.stat().st_size for p in self.parts]
        self.starts = np.cumsum([0] + self.sizes[:-1]).tolist()
        self.total = int(sum(self.sizes))
        self.pos = 0
        self._fh: dict[int, Any] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos

    def _handle(self, i: int):
        if i not in self._fh:
            self._fh[i] = open(self.parts[i], "rb")
        return self._fh[i]

    def readinto(self, b) -> int:
        n = 0
        want = len(b)
        while n < want and self.pos < self.total:
            i = int(np.searchsorted(self.starts, self.pos, side="right") - 1)
            fh = self._handle(i)
            fh.seek(self.pos - self.starts[i])
            chunk = fh.read(min(want - n, self.starts[i] + self.sizes[i] - self.pos))
            if not chunk:
                break
            b[n:n + len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()
        super().close()


def open_archive(path_or_parts: str | Path | list) -> io.BufferedReader:
    parts = path_or_parts if isinstance(path_or_parts, list) else [path_or_parts]
    return io.BufferedReader(ConcatFile(parts), buffer_size=1 << 16)


def index_tar(fileobj, want: Callable[[str], bool] = lambda n: True,
              stop: Callable[[dict, tarfile.TarInfo], bool] = lambda idx, m: False) -> dict[str, list[int]]:
    """{member name: [data offset, size]} from headers only (uncompressed tar; data is skipped by
    seeking). `stop(index_so_far, member)` ends the scan early."""
    idx: dict[str, list[int]] = {}
    with tarfile.open(fileobj=fileobj, mode="r:") as tf:
        while True:
            m = tf.next()
            if m is None:
                break
            if m.isfile() and want(m.name):
                idx[m.name] = [int(m.offset_data), int(m.size)]
            if stop(idx, m):
                break
            tf.members = []          # keep memory flat on archives with millions of members
    return idx


def read_member(fileobj, loc: list[int]) -> bytes:
    fileobj.seek(loc[0])
    return fileobj.read(loc[1])


def cached_index(name: str, build: Callable[[], dict]) -> dict:
    p = WORK / "tar_index" / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    idx = build()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(idx))
    return idx


# --------------------------------------------------------------------------- records

PENDING_ALL = [k for k in GT_KEYS]


def pending(present: Iterable[str]) -> list[str]:
    have = set(present)
    return [k for k in GT_KEYS if k not in have]


def write_extra_source(*, domain: str, source_id: str, frames: list[np.ndarray], fps: float, gt: dict[str, np.ndarray],
                       embodiment: str, task: str, task_sentence: str, interaction: str, camera: str,
                       camera_moving: bool, gt_kind: str, robot_description: str, extra: dict,
                       side_files: dict[str, dict[str, np.ndarray]] | None = None,
                       scene_condition: str = "real", out_root: Path | None = None) -> str:
    if len(frames) < 2:
        raise ValueError(f"{source_id}: only {len(frames)} frames decoded")
    T = len(frames)
    for k, v in gt.items():
        if k != "keypoint_names" and len(v) != T:
            raise ValueError(f"{source_id}: gt[{k}] has {len(v)} rows for {T} frames")
    sd = (out_root or stage_dir(domain)) / source_id
    sd.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    write_video(frames, sd / "source.mp4", fps)
    save_gt(sd / "gt.npz", **gt)
    files = {}
    for name, arrays in (side_files or {}).items():
        np.savez_compressed(sd / name, **arrays)
        files[name.replace(".npz", "_file")] = str((sd / name).resolve())
    lic, nc = LICENSES[domain]
    ex = {"source_set": SOURCE_SET, "license": lic, "license_non_commercial": nc,
          "gt_pending": pending(gt), **extra, **files}
    if "camera.npz" in (side_files or {}):
        ex["camera_file"] = str((sd / "camera.npz").resolve())
    rec = SourceRecord(
        source_id=source_id, domain=domain, tier="broad", embodiment=embodiment, task=task,  # type: ignore[arg-type]
        interaction_type=interaction, camera=camera, camera_moving=bool(camera_moving), scene_condition=scene_condition,
        video_path=str((sd / "source.mp4").resolve()), gt_path=str((sd / "gt.npz").resolve()), gt_kind=gt_kind,  # type: ignore[arg-type]
        fps=float(fps), num_frames=T, width=W, height=H, robot_description=robot_description,
        task_sentence=task_sentence, extra=ex)
    write_source(rec, sd)
    return source_id


def slug(text: str, n: int = 32) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())[:n]


def pick_round_robin(groups: dict[str, list[Any]], n: int, salt: str) -> list[Any]:
    """Round-robin over groups (stable-hash group order), taking items in their given order."""
    keys = sorted(groups, key=lambda k: stable_hash(salt + k))
    q = {k: list(groups[k]) for k in keys}
    out: list[Any] = []
    while len(out) < n and any(q.values()):
        for k in keys:
            if q[k] and len(out) < n:
                out.append(q[k].pop(0))
    return out
