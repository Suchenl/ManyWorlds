#!/usr/bin/env python3
"""W1: occlusion-aware keypoint_visible sidecars for simulator sources.

    python scripts/bench_kp_visibility.py rt                        # RoboTwin, raw W4 depth (F3GS env)
    source outputs/bench/_run/rc_env.sh; $PY scripts/bench_kp_visibility.py rc --shard k --nshard N
                                                                    # RoboCasa, depth re-render (robocasa env)
    python scripts/bench_kp_visibility.py summary

Writes outputs/bench/sources/<id>/keypoint_visible.json (sidecar) and a copy under
outputs/bench/cache/w1/visibility/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.metrics import kp_visibility as V  # noqa: E402

SOURCES = REPO / "outputs/bench/sources"
CACHE = REPO / "outputs/bench/cache/w1/visibility"
RC_RENDER = 240
RC_CAMERA = {"agentview_left": "robot0_agentview_left", "agentview_right": "robot0_agentview_right",
             "eye_in_hand": "robot0_eye_in_hand"}


def records(prefix: str) -> list[dict]:
    out = []
    for s in sorted(os.listdir(SOURCES)):
        p = SOURCES / s / "source.json"
        if s.startswith(prefix) and p.exists():
            out.append(json.loads(p.read_text()))
    return out


def finish(rec: dict, vis: np.ndarray, render_hw, method: str = V.METHOD) -> None:
    sd = SOURCES / rec["source_id"]
    gt = np.load(sd / "gt.npz", allow_pickle=True)
    w4 = gt["keypoint_visible"].astype(bool)
    n = min(len(w4), len(vis))
    extra = {"w4_fraction": float(w4.mean()), "agree_with_w4": float((w4[:n] == vis[:n]).mean())}
    out = V.write_sidecar(sd, vis, gt["keypoint_names"], render_hw, method, extra)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{rec['source_id']}.json").write_text(json.dumps(out))
    print(f"[vis] {rec['source_id']} new {out['fraction']:.3f} w4 {extra['w4_fraction']:.3f}", flush=True)


def cmd_rt(args) -> None:
    by_raw = defaultdict(list)
    for r in records("rt-"):
        by_raw[r["extra"]["raw_frames"]].append(r)
    items = sorted(by_raw.items())[args.shard::args.nshard]
    for raw_path, recs in items:
        todo = [r for r in recs if args.force or not (SOURCES / r["source_id"] / V.SIDECAR).exists()]
        if not todo:
            continue
        raw = np.load(raw_path)
        for r in todo:
            try:
                cam = r["camera"].replace("_camera", "")
                c = np.load(SOURCES / r["source_id"] / "camera.npz")
                depth = raw[f"{cam}_depth"].astype(np.float32)
                vis = V.depth_visibility(c["keypoints_world"], c["K"], c["T_world_to_cam"], depth, (r["height"], r["width"]))
                finish(r, vis, depth.shape[1:3])
            except Exception:
                traceback.print_exc()


def cmd_rc(args) -> None:
    by_ep = defaultdict(list)
    for r in records("rc-"):
        by_ep[r["extra"]["states_file"]].append(r)
    items = sorted(by_ep.items())[args.shard::args.nshard]
    for states_file, recs in items:
        todo = [r for r in recs if args.force or not (SOURCES / r["source_id"] / V.SIDECAR).exists()]
        if not todo:
            continue
        t0 = time.time()
        try:
            from manyworlds.bench.sources.robocasa import KEYPOINT_BODIES

            cams = {}
            for r in todo:
                c = np.load(SOURCES / r["source_id"] / "camera.npz")
                cams[RC_CAMERA[r["camera"]]] = {"K": c["K"], "T_cw": c["T_world_to_cam"], "kp_world": c["keypoints_world"],
                                                "hw": (r["height"], r["width"])}
            vis = V.robocasa_visibility(Path(states_file), cams, KEYPOINT_BODIES, RC_RENDER)
            for r in todo:
                finish(r, vis[RC_CAMERA[r["camera"]]], (RC_RENDER, RC_RENDER), V.SEG_METHOD)
        except Exception:
            traceback.print_exc()
        print(f"[rc] {Path(states_file).parent.name} {len(todo)} cams {time.time() - t0:.0f}s", flush=True)


def cmd_summary(args) -> None:
    rows = defaultdict(list)
    for p in sorted(CACHE.glob("*.json")):
        d = json.loads(p.read_text())
        key = d["source_id"][:2] + ":" + d["source_id"].rsplit("-", 1)[-1]
        rows[key].append((d["fraction"], d["w4_fraction"], d["agree_with_w4"]))
    for k, v in sorted(rows.items()):
        a = np.array(v)
        print(f"{k:10s} n={len(a):4d} visible new {a[:, 0].mean():.3f}  w4 {a[:, 1].mean():.3f}  agree {a[:, 2].mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rt", "rc", "summary"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
