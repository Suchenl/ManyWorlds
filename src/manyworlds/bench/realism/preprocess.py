"""Canonical re-encoding shared by every realism metric (real, sim and generated videos alike).

Every video goes through the same ffmpeg chain so that resolution, frame rate and compression cannot
act as a real/sim/generated cue:
    fps=CANON.fps -> centre square crop -> area downscale to CANON.bottleneck -> bicubic upscale to CANON.size
    -> libx264, constant bitrate CANON.bitrate, fixed GOP, yuv420p, at most CANON.max_seconds.
The bottleneck (176 px) is below the shortest side of every main source (DROID is 320x180), so no
source is sharper than another after canonicalisation. Run on a remote node, never on the dev host.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..paths import BENCH_OUT


@dataclass(frozen=True)
class Canon:
    size: int = 224
    bottleneck: int | None = 176
    fps: int | None = 10
    max_seconds: float = 10.0
    bitrate: str | None = "400k"
    crf: int | None = None
    scaler: str = "bicubic"
    preset: str = "medium"
    gop: int = 20


CANON = Canon()
CACHE = BENCH_OUT / "realism_cache" / "canon"

# Detector-side canonicalisation for p_auth: keeps native frame rate and high-frequency detail (no
# bottleneck, near-lossless CRF 18) but still re-encodes real and generated videos identically.
FORENSIC = Canon(size=256, bottleneck=None, fps=None, max_seconds=4.0, bitrate=None, crf=18, scaler="lanczos")
FORENSIC_CACHE = BENCH_OUT / "realism_cache" / "forensic"
SPECS = {"canon": (CANON, CACHE), "forensic": (FORENSIC, FORENSIC_CACHE)}


# One pinned ffmpeg build (8.1.2, libx264) for every canonical video; override with UBENCH_FFMPEG.
PINNED_FFMPEG = "ffmpeg"


def ffmpeg_exe() -> str:
    exe = os.environ.get("UBENCH_FFMPEG") or (PINNED_FFMPEG if os.path.exists(PINNED_FFMPEG) else shutil.which("ffmpeg"))
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def filter_chain(c: Canon = CANON) -> str:
    parts = [f"fps={c.fps}"] if c.fps else []
    parts.append("crop='min(iw,ih)':'min(iw,ih)'")
    if c.bottleneck:
        parts.append(f"scale={c.bottleneck}:{c.bottleneck}:flags=area")
    parts += [f"scale={c.size}:{c.size}:flags={c.scaler}", "format=yuv420p"]
    return ",".join(parts)


def encoder_args(c: Canon = CANON) -> list[str]:
    rate = ["-crf", str(c.crf)] if c.crf is not None else ["-b:v", c.bitrate, "-maxrate", c.bitrate, "-bufsize", c.bitrate]
    return ["-c:v", "libx264", "-preset", c.preset, *rate,
            "-g", str(c.gop), "-keyint_min", str(c.gop), "-sc_threshold", "0", "-bf", "0",
            "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart"]


def cache_path(entry_id: str, cache: Path = CACHE) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", entry_id)
    return cache / hashlib.sha1(entry_id.encode()).hexdigest()[:2] / f"{safe}.mp4"


def _decode_jpeg(buf: Any) -> np.ndarray:
    import cv2

    arr = np.frombuffer(bytes(buf), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("jpeg decode failed")
    return img[:, :, ::-1]


def iter_frames(locator: dict[str, Any], max_frames: int | None = None) -> Iterator[np.ndarray]:
    """RGB uint8 frames for non-mp4 locators (hdf5 jpeg / hdf5 array / image folder)."""
    kind = locator["kind"]
    if kind == "h5_jpeg":
        import h5py

        with h5py.File(locator["path"], "r") as h:
            ds = h[locator["dataset"]]
            n = len(ds) if max_frames is None else min(len(ds), max_frames)
            for i in range(n):
                yield _decode_jpeg(ds[i])
    elif kind == "h5_array":
        import h5py

        with h5py.File(locator["path"], "r") as h:
            ds = h[locator["dataset"]]
            n = len(ds) if max_frames is None else min(len(ds), max_frames)
            for i in range(n):
                f = np.asarray(ds[i])
                yield np.ascontiguousarray(f[::-1] if locator.get("flip_vertical") else f)
    elif kind == "image_dir":
        import cv2

        files = glob.glob(f"{locator['path']}/{locator.get('pattern', '*.jpg')}")
        files.sort(key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(p).name)])
        for p in files[: max_frames or None]:
            yield cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1]
    else:
        raise ValueError(f"iter_frames does not handle kind={kind}")


def native_fps(locator: dict[str, Any], default: float) -> float:
    if locator["kind"] == "h5_jpeg" and locator.get("timestamps"):
        import h5py

        with h5py.File(locator["path"], "r") as h:
            t = np.asarray(h[locator["timestamps"]][:], dtype=np.float64)
        span = t[-1] - t[0]
        if span > 1e12:
            span /= 1e9      # ns
        elif span > 1e9:
            span /= 1e6      # us
        elif span > 1e6:
            span /= 1e3      # ms
        else:
            span += 1.0      # integer seconds: last second is partially filled
        if span > 0:
            return float(np.clip(len(t) / span, 1.0, 120.0))
    return float(default)


def canonicalize(locator: dict[str, Any], out_path: str | Path, fps_default: float = 15.0,
                 c: Canon = CANON, overwrite: bool = False) -> Path:
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > 0 and not overwrite:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.mp4")
    ff = [ffmpeg_exe(), "-y", "-loglevel", "error", "-nostdin"]
    if locator["kind"] == "mp4":
        pre = []
        dur = c.max_seconds
        if locator.get("start") is not None:
            pre = ["-ss", f"{float(locator['start']):.3f}"]
            if locator.get("end") is not None:
                dur = min(dur, float(locator["end"]) - float(locator["start"]))
        cmd = ff + pre + ["-i", str(locator["path"]), "-t", f"{dur:.3f}", "-vf", filter_chain(c)] + encoder_args(c) + [str(tmp)]
        subprocess.run(cmd, check=True)
    else:
        fps = native_fps(locator, fps_default)
        max_frames = int(np.ceil(c.max_seconds * fps)) + 1
        frames = iter_frames(locator, max_frames)
        first = next(frames)
        h, w = first.shape[:2]
        cmd = ff + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
                    "-t", f"{c.max_seconds:.3f}", "-vf", filter_chain(c)] + encoder_args(c) + [str(tmp)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            proc.stdin.write(np.ascontiguousarray(first).tobytes())
            for f in frames:
                if f.shape[:2] != (h, w):
                    import cv2

                    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(np.ascontiguousarray(f).tobytes())
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {locator}")
    tmp.replace(out_path)
    return out_path


def canonicalize_file(video_path: str | Path, out_path: str | Path, c: Canon = CANON, overwrite: bool = False) -> Path:
    return canonicalize({"kind": "mp4", "path": str(video_path)}, out_path, c=c, overwrite=overwrite)


def decode(path: str | Path, size: int = CANON.size) -> np.ndarray:
    """Decode a canonical (square) video to (T, size, size, 3) uint8; size=0 keeps the stored resolution."""
    if not size:
        import av

        with av.open(str(path)) as c:
            size = c.streams.video[0].codec_context.width
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-nostdin", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-vf", f"scale={size}:{size}", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)


def uniform_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("empty video")
    return np.linspace(0, n - 1, k).round().astype(int)


def central_window(n: int, k: int) -> np.ndarray:
    if n >= k:
        s = (n - k) // 2
        return np.arange(s, s + k)
    return np.minimum(np.arange(k), n - 1)
