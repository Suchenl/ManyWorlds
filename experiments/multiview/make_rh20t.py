"""Build real multi-camera episodes from RH20T cfg1 (3 static third-person cameras, timestamp-synchronized).

Depth / K / E are left empty here and filled in place by estimate_geometry.py (MapAnything); dyn / robot masks
are empty (same-time cross-view correspondence does not need a static mask when depth is per-frame).
"""
from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from manyworlds.multiview.data import CLIP_FRAMES, DATA, save_episode  # noqa: E402

ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/RH20T/RGB/RH20T_cfg1"))
CAMS = {"front": "cam_035622060973", "left": "cam_038522062547", "right": "cam_038522063145"}
CROP = 4                   # 360 -> 352 rows (H3 needs multiples of 32)


def read_frames(path: Path, idx: np.ndarray) -> np.ndarray:
    import cv2

    cap, out, i, want = cv2.VideoCapture(str(path)), {}, 0, set(int(k) for k in idx)
    while len(out) < len(want):
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)[CROP:-CROP]
        i += 1
    return np.stack([out[int(k)] for k in idx])


def build(task_dir: Path) -> bool:
    ts = {v: np.asarray(np.load(task_dir / c / "timestamps.npy", allow_pickle=True).item()["color"], np.int64)
          for v, c in CAMS.items()}
    ref = ts["front"]
    lo, hi = max(t[0] for t in ts.values()), min(t[-1] for t in ts.values())
    cand = np.where((ref >= lo) & (ref <= hi))[0]
    if len(cand) < CLIP_FRAMES + 20:
        return False
    mid = cand[len(cand) // 2]
    ridx = np.arange(mid - CLIP_FRAMES // 2, mid - CLIP_FRAMES // 2 + CLIP_FRAMES)
    views, skew = {}, 0
    for v, c in CAMS.items():
        idx = np.abs(ts[v][None, :] - ref[ridx][:, None]).argmin(1)
        skew = max(skew, int(np.abs(ts[v][idx] - ref[ridx]).max()))
        rgb = read_frames(task_dir / c / "color.mp4", idx)
        if len(rgb) != CLIP_FRAMES:
            return False
        T, H, W = rgb.shape[:3]
        z = np.zeros((T, H, W), bool)
        views[v] = dict(rgb=rgb, depth=np.zeros((T, H, W), np.float32), dyn=z, robot=z,
                        K=np.zeros((T, 3, 3)), E=np.tile(np.eye(4), (T, 1, 1)))
    if skew > 80:
        return False
    name = "rh-" + task_dir.name.replace("_cfg_0001", "").replace("task_", "t").replace("_user_", "-u") \
        .replace("_scene_", "-s")
    meta = dict(episode_id=name, domain="rh20t", task=task_dir.name, anchor_view="front",
                instruction="The robot arm performs a tabletop manipulation task.",
                robot_description="Flexiv Rizon 7-DoF arm with a parallel gripper",
                embodiment="flexiv", fps=24, source_fps=10.0, sync_skew_ms=skew, source=str(task_dir))
    save_episode(DATA / name, meta, views)
    print("BUILT", name, "skew_ms", skew, flush=True)
    return True


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12)
    a = p.parse_args()
    dirs = sorted(d for d in ROOT.iterdir() if d.is_dir() and not d.name.endswith("human")
                  and "_human" not in d.name)
    by_task: dict[str, list[Path]] = {}
    for d in dirs:
        by_task.setdefault(d.name.split("_user")[0], []).append(d)
    tasks = sorted(by_task)
    picks = [tasks[i] for i in np.linspace(0, len(tasks) - 1, 3 * a.n).astype(int)]
    n = 0
    for t in dict.fromkeys(picks):
        for d in by_task[t][:3]:
            if all((d / c / "color.mp4").exists() for c in CAMS.values()):
                try:
                    if build(d):
                        n += 1
                        break
                except Exception as exc:
                    print("SKIP", d.name, exc, flush=True)
        if n >= a.n:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
