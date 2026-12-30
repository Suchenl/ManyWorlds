"""Compare when and where motion occurs on a shared frame grid.

This audit runs independently of the frozen release rule. Positive lags mean
the render is late. See docs/TIMING.md for the two calibration centers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 96, 54
MAX_LAG = 16
WINDOW, STEP, LOCAL_LAG = 32, 8, 12


def motion_energy(frames: np.ndarray) -> np.ndarray:
    """Smoothed frame difference above the video's own flicker floor."""
    d = np.abs(np.diff(frames.astype(np.float32, copy=False), axis=0)).mean(axis=(1, 2))
    return np.convolve(np.maximum(d - np.percentile(d, 20), 0), np.ones(5) / 5, mode="same")


def _maps(frames):
    d = np.abs(np.diff(frames, axis=0))
    # Drop the last two rows so all 4 x 4 cells have equal area.
    h, w = HEIGHT // 4, WIDTH // 4
    cells = d[:, :4*h, :4*w].reshape(len(d), h, 4, w, 4).mean(axis=(2, 4)).reshape(len(d), -1)
    cells -= cells.mean(axis=1, keepdims=True)
    return cells - cells.mean(axis=0, keepdims=True)


def _z(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-6 else x * 0


def _correlation(a, b):
    if a.ndim == 1:
        if a.std() < 1e-6 or b.std() < 1e-6:
            return None
        return float(np.corrcoef(a, b)[0, 1])
    den = np.sqrt((a*a).sum() * (b*b).sum())
    return float((a*b).sum() / den) if den > 1e-6 else 0.0


def peak_lag(source, render, radius=MAX_LAG):
    """Maximize correlation over the overlap, with at least 11 differences."""
    if len(source) != len(render):
        raise ValueError("Timing signals must be sampled on the same frame grid")
    if source.ndim == 1:
        source, render = _z(source), _z(render)
    n = len(source)
    best, peak = None, -2.0
    limit = min(radius, n - 11)
    for lag in range(-limit, limit + 1):
        lo, hi = max(0, -lag), min(n, n - lag)
        score = _correlation(source[lo:hi], render[lo+lag:hi+lag])
        if score is not None and score > peak:
            best, peak = lag, score
    return (best, round(peak, 3)) if best is not None else (None, None)


def _windows(es, eg, ms, mg):
    # Use the most variable quarter of the source cells for both videos.
    keep = np.argsort(ms.std(axis=0))[-round(ms.shape[1] * 0.25):]
    ms, mg = ms[:, keep], mg[:, keep]
    for start in range(0, len(es) - WINDOW + 1, STEP):
        end = start + WINDOW
        a = _z(es[start:end])
        if a.std() < 1e-6:
            continue
        peaks = [-2.0, -2.0]
        lags = [0, 0]
        for lag in range(max(-LOCAL_LAG, -start), min(LOCAL_LAG, len(eg) - end) + 1):
            sl = slice(start + lag, end + lag)
            for j, score in enumerate((_correlation(a, eg[sl]), _correlation(ms[start:end], mg[sl]))):
                if score is not None and score > peaks[j]:
                    lags[j], peaks[j] = lag, score
        yield [start, lags[0], round(peaks[0], 3), lags[1], round(peaks[1], 3)]


def flags(lag, peak, lag_sp, peak_sp, windows, *, center):
    """Apply the audited thresholds to rounded measurements. Never alter labels."""
    if center not in (-1, 0):
        raise ValueError("Use center=-1 for the H3 audit or 0 for a zero-delay reference")

    def agrees(e, m):
        return abs(e - center) >= 4 and abs(m - center) >= 4 and abs(e - m) <= 2

    whole = None
    if None not in (lag, peak, lag_sp, peak_sp):
        whole = peak >= 0 and peak_sp >= 0 and agrees(lag, lag_sp)
    run = best = 0
    for _, e, pe, m, pm in windows:
        hit = pe >= 0.3 and pm >= 0.5 and agrees(e, m)
        run = run + 1 if hit else 0
        best = max(best, run)
    # Only successive scored windows count. Constant source windows are skipped.
    local = best >= 2 if len(windows) >= 2 else None
    return {"whole_clip": whole, "windowed": local,
            "search_boundary": any(abs(x) == MAX_LAG for x in (lag, lag_sp) if x is not None)}


def audit(source: np.ndarray, render: np.ndarray, *, center: int) -> dict:
    """Compare aligned grayscale arrays of shape (frames, 54, 96), intensity 0..255."""
    src, gen = (np.asarray(x, dtype=np.float32) for x in (source, render))
    if src.shape != gen.shape or src.shape[1:] != (HEIGHT, WIDTH):
        raise ValueError("Expected equal (T, 54, 96) arrays on a shared frame grid")
    if not np.isfinite(src).all() or not np.isfinite(gen).all():
        raise ValueError("Non-finite input")
    lag = peak = lag_sp = peak_sp = None
    windows = []
    if len(src) >= 12:
        es, eg = motion_energy(src), motion_energy(gen)
        ms, mg = _maps(src), _maps(gen)
        lag, peak = peak_lag(es, eg)
        if np.any(ms) and np.any(mg):
            lag_sp, peak_sp = peak_lag(ms, mg)
        if lag is not None and lag_sp is not None:
            windows = list(_windows(es, eg, ms, mg))
    return {"frames": len(src), "center": center, "lag": lag, "peak": peak,
            "lag_sp": lag_sp, "peak_sp": peak_sp, "windows": windows,
            **flags(lag, peak, lag_sp, peak_sp, windows, center=center)}


def decode(path: Path) -> np.ndarray:
    """Decode each frame once without interpolating or matching by wall-clock time."""
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path.resolve()),
           "-map", "0:v:0", "-vf", f"scale={WIDTH}:{HEIGHT}", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    if not raw:
        raise ValueError(f"No frames in {path}")
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)


def align_source(source, indices, count):
    """Validate the recorded map. A guessed linear resampling can create a spurious lag."""
    idx = np.asarray(indices)
    if (idx.shape != (count,) or idx.dtype.kind not in "iu" or np.any(idx < 0)
            or np.any(idx >= len(source)) or np.any(idx[1:] < idx[:-1])):
        raise ValueError("Expected one nondecreasing, in-range integer source index per render frame")
    return source[idx]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Model input video, or original clip with --indices")
    parser.add_argument("render", type=Path)
    parser.add_argument("--center", type=int, choices=(-1, 0), required=True,
                        help="Expected lag in render frames (-1 for H3, 0 for reference replays)")
    parser.add_argument("--indices", type=Path, help="JSON array of zero-based source frame indices")
    args = parser.parse_args()
    try:
        source, render = decode(args.source), decode(args.render)
        if args.indices:
            source = align_source(source, json.loads(args.indices.read_text()), len(render))
        print(json.dumps(audit(source, render, center=args.center), allow_nan=False))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
