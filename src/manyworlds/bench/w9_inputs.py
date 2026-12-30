"""W9 input writer for the W5 adapter contract (outputs/bench/generations/_queue/INPUT_SCHEMA.md).

Per-source files live in ``sources/<sid>/`` (controls/*, robot_only.mp4) and are announced by the marker
``sources/<sid>/inputs_meta.json`` (paths relative to the source dir), rewritten atomically and only after
the files it lists exist. Per-request references live in ``references/<rid>.png`` + ``references/<rid>.json``.
"""
from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from manyworlds.bench.paths import BENCH_OUT

SOURCES = BENCH_OUT / "sources"
REFERENCES = BENCH_OUT / "references"
DEPTH_VIS = "inverse depth, 1-99 percentile per video, near=bright"
NORMAL_FRAME = "OpenGL camera frame (x right, y up, z to camera), rgb=(n+1)/2"


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_mp4_ffmpeg(frames, path: Path, fps: float) -> None:
    """H.264 yuv420p via the ffmpeg binary, for envs whose imageio lacks the ffmpeg plugin (RoboTwin)."""
    import shutil
    import subprocess
    import sys

    frames = np.ascontiguousarray(np.stack(frames), dtype=np.uint8)
    T, H, W = frames.shape[:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.mp4")
    ff = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    if not Path(ff).exists():
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                    "-pix_fmt", "yuv420p", str(tmp)], input=frames.tobytes(), check=True)
    os.replace(tmp, path)


def save_depth_m(path: Path, depth_m: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, depth_m=depth_m.astype(np.float16))
    os.replace(tmp, path)


def depth_vis(depth_m: np.ndarray) -> np.ndarray:
    """(T, H, W) metres -> uint8 inverse depth, 1-99 percentile over the whole video, near = bright."""
    inv = 1.0 / np.clip(depth_m.astype(np.float32), 0.05, None)
    return inv_depth_vis(inv)


def inv_depth_vis(inv: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(inv, 1), np.percentile(inv, 99)
    return (((inv - lo) / (hi - lo + 1e-8)).clip(0, 1) * 255).astype(np.uint8)


def normals_from_depth(depth: np.ndarray, fx: float, fy: float, cx: float | None = None, cy: float | None = None) -> np.ndarray:
    """Per-pixel normals from a metric depth map, OpenGL camera frame (x right, y up, z to camera)."""
    h, w = depth.shape
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    u, v = np.meshgrid(np.arange(w) - cx, np.arange(h) - cy)
    pts = np.stack([u * depth / fx, v * depth / fy, depth], -1)
    n = np.cross(np.gradient(pts, axis=1), np.gradient(pts, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    n[n[..., 2] > 0] *= -1                                  # face the camera (-z in the OpenCV frame)
    return n * np.array([1.0, -1.0, -1.0])


def normal_rgb(n: np.ndarray) -> np.ndarray:
    return ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)


@contextmanager
def _locked(sd: Path) -> Iterator[None]:
    with open(sd / ".inputs_meta.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def update_marker(sid: str, src: dict[str, Any], *, controls: dict[str, dict] | None = None,
                  robot_only: dict | None = None, references: dict[str, dict] | None = None,
                  extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge entries into sources/<sid>/inputs_meta.json. Every listed path must already exist."""
    sd = SOURCES / sid
    for entry in list((controls or {}).values()) + ([robot_only] if robot_only else []) + list((references or {}).values()):
        for p in entry.get("paths") or [entry["path"]]:
            if not (sd / p).exists():
                raise FileNotFoundError(sd / p)
    with _locked(sd):
        mp = sd / "inputs_meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {
            "source_id": sid, "producer": "W9", "frames": int(src["num_frames"]), "fps": float(src["fps"]),
            "size": [int(src["width"]), int(src["height"])]}
        if controls:
            meta.setdefault("controls", {}).update(controls)
        if robot_only:
            meta["robot_only"] = robot_only
        if references:
            meta.setdefault("references", {}).update(references)
        if extra:
            meta.setdefault("w9", {}).update(extra)
        atomic_write_text(mp, json.dumps(meta, indent=2) + "\n")
    return meta


def load_source(sid: str) -> dict[str, Any]:
    return json.loads((SOURCES / sid / "source.json").read_text())


def source_ids(assignments: Path, domains: set[str] | None = None) -> list[str]:
    ids: list[str] = []
    seen = set()
    for line in open(assignments, encoding="utf-8"):
        a = json.loads(line)
        if (domains is None or a.get("domain") in domains) and a["source_id"] not in seen:
            seen.add(a["source_id"])
            ids.append(a["source_id"])
    return ids
