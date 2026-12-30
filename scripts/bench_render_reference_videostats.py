#!/usr/bin/env python3
"""Post-hoc ``background_changed_px_max`` for rows rendered before that statistic existed.

Decodes each selected reference video and its positive (control for edit positives), masks the
dilated robot / object pixels of both ground truths and counts background pixels whose mean |RGB|
difference exceeds gt.BG_PIX_LEVEL (well above CRF-16 codec noise). Writes
outputs/bench/reference/_cache/video_stats.json ({ref_id: {...}}), merged by the collector.

  python scripts/bench_render_reference_videostats.py --kinds edit_clutter --workers 16
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from manyworlds.bench.paths import BENCH_OUT
from manyworlds.bench.reference import gt as G
from manyworlds.bench.reference.perturb import dilate


def kind_of(r: dict) -> str:
    if r["perturbation"] is not None:
        return r["perturbation"]["kind"]
    return "control" if r["edit"] is None else f"edit_{r['edit']['family']}"


def one(job: tuple[str, str, str, str, str]) -> tuple[str, dict]:
    import imageio.v2 as iio

    ref_id, video, gt_path, ref_video, ref_gt = job
    ga, gb = G.load_gt(ref_gt), G.load_gt(gt_path)
    T = min(len(ga["robot_mask"]), len(gb["robot_mask"]))
    px = []
    with iio.get_reader(ref_video, format="ffmpeg") as ra, iio.get_reader(video, format="ffmpeg") as rb:
        for t, (a, b) in enumerate(zip(ra, rb)):
            if t >= T:
                break
            fg = dilate(ga["robot_mask"][t] | ga["object_mask"][t] | gb["robot_mask"][t] | gb["object_mask"][t], 6)
            d = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(-1)
            px.append(int((d[~fg] > G.BG_PIX_LEVEL).sum()))
    return ref_id, {"background_changed_px_max": int(max(px)) if px else 0, "background_changed_px_source": "mp4"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BENCH_OUT / "reference")
    ap.add_argument("--kinds", default="edit_clutter")
    ap.add_argument("--domain", default="robocasa")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(l) for l in (args.out / "manifest.jsonl").read_text().splitlines() if l.strip()]
    by_id = {r["ref_id"]: r for r in rows}
    control = {(r["source_id"], r["camera"]): r for r in rows if r["ref_type"] == "control" and r.get("status", "ok") == "ok"}
    kinds = set(args.kinds.split(","))
    jobs = []
    for r in rows:
        if r.get("status", "ok") != "ok" or r["domain"] != args.domain or kind_of(r) not in kinds:
            continue
        ref = by_id.get(r["positive_id"]) if r.get("positive_id") else control.get((r["source_id"], r["camera"]))
        if ref is None:
            continue
        jobs.append((r["ref_id"], r["video_path"], r.get("realized_gt_path") or r["gt_path"], ref["video_path"], ref["gt_path"]))
    cache = args.out / "_cache" / "video_stats.json"
    out = json.loads(cache.read_text()) if cache.exists() else {}
    with ProcessPoolExecutor(args.workers) as ex:
        for rid, st in ex.map(one, jobs, chunksize=2):
            out[rid] = st
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=0))
    tmp.replace(cache)
    print(json.dumps({"rows": len(jobs), "cached": len(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
