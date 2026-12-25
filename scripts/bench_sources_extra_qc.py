#!/usr/bin/env python
"""Contact sheet per W4b source: 6 frames with projected keypoints (green = visible, red = not)
and the gripper state, for eyeballing calibration/projection. Run remotely (decodes video).

    python scripts/bench_sources_extra_qc.py <staged or published source dir> ... --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.sources.common import load_gt  # noqa: E402
from manyworlds.bench.sources_extra.base import decode_video  # noqa: E402


def sheet(sd: Path, out: Path, n: int = 6) -> Path:
    import cv2

    rec = json.loads((sd / "source.json").read_text())
    gt = load_gt(sd / "gt.npz", rec["width"])
    frames = decode_video(sd / "source.mp4")
    T = len(frames)
    idx = np.linspace(0, T - 1, n).astype(int)
    tiles = []
    for t in idx:
        f = np.ascontiguousarray(frames[t][..., ::-1])
        if "keypoints" in gt:
            for j, (x, y) in enumerate(gt["keypoints"][t]):
                if np.isfinite(x) and np.isfinite(y):
                    ok = bool(gt["keypoint_visible"][t, j])
                    cv2.circle(f, (int(x), int(y)), 4, (0, 255, 0) if ok else (0, 0, 255), -1)
        if "robot_mask" in gt:
            m = gt["robot_mask"][t]
            f[m] = (0.6 * f[m] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
        g = gt.get("gripper_closed")
        txt = f"t={t}" + (f" closed={np.asarray(g[t]).astype(int).tolist()}" if g is not None else "")
        cv2.putText(f, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(f)
    h = max(x.shape[0] for x in tiles)
    img = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0) if n == 6 else np.concatenate(tiles, 1)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{rec['source_id']}.jpg"
    cv2.imwrite(str(p), img)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=str(REPO / "outputs/bench/_w4b/qc"))
    a = ap.parse_args()
    for d in a.dirs:
        print(sheet(Path(d), Path(a.out)))


if __name__ == "__main__":
    main()
