"""Screen aligned video pairs for a shift in gripper opening or closure.

Uses *measured source aperture*, never the render's state or any target masks.
The score ranks pairs for inspection. It is not a probability or a release rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _tiles(gray):
    """Compare local contrast at a fixed scale. Pool into 8x8 pixel tiles."""
    x = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.subtract(x, cv2.GaussianBlur(x, (9, 9), 2), dtype=cv2.CV_16S)


def _residual(left, right):
    diff = cv2.convertScaleAbs(cv2.absdiff(left, right))
    return cv2.resize(diff, (40, 30), interpolation=cv2.INTER_AREA)


def _activity(tiles):
    # Persistent appearance changes should not vote for a timing error.
    x = np.asarray(tiles, dtype=np.float32).reshape(len(tiles), -1)
    x -= np.median(x, axis=0)
    # Pool the strongest tiles regardless of where the wrist is in this view.
    return np.partition(x, -8, axis=1)[:, -8:].mean(axis=1)


def estimate(activity, aperture, *, max_lag=16):
    """Fit the temporal support of a mismatch, with edge hold and signed lags."""
    y = np.array(activity, dtype=np.float64, copy=True)
    a = np.asarray(aperture, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if y.ndim != 1 or a.ndim != 2 or len(y) != len(a) or not a.shape[1]:
        raise ValueError("Expected one scalar activity and one aperture per arm per frame")
    if not (np.isfinite(a).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite input")
    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError("Expected a positive integer search radius")
    n = len(y)
    out = dict(frames=n, lag=None, score=None, boundary=None)
    if n < 2 * max_lag + 1:
        return dict(out, reason="too_short")
    if np.ptp(a, axis=0).max() == 0:
        return dict(out, reason="no_aperture_change")
    y -= y.mean()
    norm = np.linalg.norm(y)
    if norm < 1e-8:
        return dict(out, reason="constant_residual")
    lags = np.r_[np.arange(-max_lag, 0), np.arange(1, max_lag + 1)]
    shifted = a[np.clip(np.arange(n) - lags[:, None], 0, n - 1)]
    mismatch = np.abs(shifted - a).max(axis=2)
    mismatch -= mismatch.mean(axis=1, keepdims=True)
    den = np.linalg.norm(mismatch, axis=1) * norm
    scores = np.divide(mismatch @ y, den, out=np.full(len(lags), -np.inf), where=den > 0)
    best = int(np.argmax(scores))
    if not np.isfinite(scores[best]):
        return dict(out, reason="no_template_variation")
    score = float(np.clip(scores[best], -1, 1))
    if score <= 0 or np.count_nonzero(np.isclose(scores, scores[best])) > 1:
        return dict(out, score=score, reason="ambiguous")
    lag = int(lags[best])
    return dict(out, lag=lag, score=score, boundary=abs(lag) == max_lag)


def _frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def audit(source, render, aperture, *, max_lag=16):
    """Audit two aligned iterables of uint8 grayscale frames with equal views."""
    from itertools import zip_longest
    tiles = []
    for left, right in zip_longest(source, render):
        if left is None or right is None:
            raise ValueError("Different frame counts")
        if (left.ndim != 2 or left.shape != right.shape or left.dtype != np.uint8
                or right.dtype != np.uint8 or not left.size):
            raise ValueError("Expected equal-size uint8 grayscale frames")
        tiles.append(_residual(_tiles(left), _tiles(right)))
    if not tiles:
        raise ValueError("Empty video")
    return estimate(_activity(tiles), aperture, max_lag=max_lag)


def audit_files(source, render, aperture, *, max_lag=16):
    return audit(_frames(source), _frames(render), aperture, max_lag=max_lag)


def needs_review(result, threshold):
    """Use only with a cutoff fixed on matched controls, keeping abstentions distinct."""
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a correlation cutoff in [0, 1]")
    if result["lag"] is None:
        return None
    return result["score"] > threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("render", type=Path)
    parser.add_argument("aperture", type=Path, help="JSON array of measured source openings on the video grid")
    parser.add_argument("--max-lag", type=int, default=16)
    parser.add_argument("--threshold", type=float, help="Optional correlation cutoff from intact controls")
    args = parser.parse_args()
    try:
        a = json.loads(args.aperture.read_text())
        report = audit_files(args.source, args.render, a, max_lag=args.max_lag)
        if args.threshold is not None:
            report["review"] = needs_review(report, args.threshold)
        print(json.dumps(report, allow_nan=False))
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
