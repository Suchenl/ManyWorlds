#!/usr/bin/env python
"""Side-by-side montages: rows = source + methods, columns = views (run on a remote node, not the dev box).

  python experiments/multiview/montage.py --runs runs_turbo --methods indep,warp --cases rc-OpenDrawer-ep000034__lighting
Writes outputs/multiview/montage/<runs>/<case>.png (mid frame + first/last) and <case>.mp4 (all frames).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.multiview.data import DATA, MV_OUT, load_meta  # noqa: E402

SCALE_H = 240


def read_video(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    try:
        return np.stack([f for f in r])
    finally:
        r.close()


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (8 + 9 * len(text), 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit(frames: np.ndarray, n: int) -> np.ndarray:
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    out = frames[idx]
    w = int(round(out.shape[2] * SCALE_H / out.shape[1]))
    return np.stack([cv2.resize(f, (w, SCALE_H), interpolation=cv2.INTER_AREA) for f in out])


def build(runs: str, methods: list[str], case: str, seed: int, suffix: str = "") -> None:
    ep, edit = case.split("__")
    meta = load_meta(DATA / ep)
    T = meta["num_frames"]
    rows = [("source", {v: DATA / ep / f"source_{v}.mp4" for v in meta["views"]})]
    for m in methods:
        d = MV_OUT / runs / m / f"{case}__seed{seed}"
        if (d / "done.json").exists():
            rows.append((m, {v: d / f"{v}.mp4" for v in meta["views"]}))
    grid = []
    for name, paths in rows:
        cells = [fit(read_video(paths[v]), T) for v in meta["views"]]
        cells = [np.stack([label(f, f"{name} | {v}") for f in c]) for c, v in zip(cells, meta["views"])]
        grid.append(np.concatenate(cells, axis=2))
    width = max(g.shape[2] for g in grid)
    grid = [np.pad(g, ((0, 0), (0, 0), (0, width - g.shape[2]), (0, 0))) for g in grid]
    vid = np.concatenate(grid, axis=1)
    out = MV_OUT / "montage" / runs
    out.mkdir(parents=True, exist_ok=True)
    from manyworlds.bench.sources.common import write_video

    name = case + suffix
    write_video(vid[..., :3], out / f"{name}.mp4", 24)
    picks = [0, T // 2, T - 1]
    png = np.concatenate([vid[t] for t in picks], axis=1) if len(methods) <= 3 else vid[T // 2]
    cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(png, cv2.COLOR_RGB2BGR))
    print("MONTAGE", out / f"{name}.png", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs_turbo")
    p.add_argument("--methods", required=True)
    p.add_argument("--cases", required=True, help="comma list of <episode>__<edit>")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--suffix", default="", help="appended to output file names")
    a = p.parse_args()
    for c in a.cases.split(","):
        build(a.runs, a.methods.split(","), c, a.seed, a.suffix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
