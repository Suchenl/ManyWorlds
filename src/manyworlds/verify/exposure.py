"""Exposure check: mean luma (0-255, BT.601 gray) of K frames spread over a clip.

Catches re-renders that went near-black or washed out, which the preservation checks can still pass because the
trackers lock onto the few bright pixels left.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

K = 8


def mean_luma(mp4: Path) -> float | None:
    c = cv2.VideoCapture(str(mp4))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    vals = []
    for f in np.linspace(0.04, 0.96, K):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(round(f * (n - 1))))
        ok, x = c.read()
        if ok:
            vals.append(float(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else None
