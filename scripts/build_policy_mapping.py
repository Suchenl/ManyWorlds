#!/usr/bin/env python
"""Turn accepted full-length policy generations into injector / split manifests.

For each scored run under --run-root (full-length mg sources), the generated
video is trimmed to the episode's first L frames (the H3 padding tail holds the
last step and is dropped; no frame is interpolated) and recorded in:

  mapping/<Task>.jsonl        rows for inject_singleview_generated_hdf5.py
  split/source.jsonl          every mg trajectory (MimicGen observations)
  split/anchordream.jsonl     mg trajectories with released vanilla_189 obs
  split/ours.jsonl            accepted action-preserving generations
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def trim(src: Path, dst: Path, length: int, fps: int) -> int:
    reader = imageio.get_reader(str(src))
    frames = [f for _, f in zip(range(length), reader)]
    reader.close()
    if len(frames) != length:
        raise ValueError(f"{src}: {len(frames)} frames < episode length {length}")
    writer = imageio.get_writer(str(dst), fps=fps, quality=9, macro_block_size=1)
    for f in frames:
        writer.append_data(np.asarray(f))
    writer.close()
    return length


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--sources", required=True, help="mg source ledger")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--first-per-task", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out_dir)
    (out / "mapping").mkdir(parents=True, exist_ok=True)
    (out / "split").mkdir(parents=True, exist_ok=True)
    sources = [json.loads(x) for x in Path(args.sources).read_text().splitlines() if x.strip()]
    if args.first_per_task:
        # Candidate pool = first K trajectories per task in the pre-registered generation order.
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for s in sources:
            t = s["metadata"]["task"]
            if seen[t] < args.first_per_task:
                kept.append(s)
            seen[t] += 1
        sources = kept
    pool = {s["source_action_id"] for s in sources}

    mapping: dict[str, list[dict]] = defaultdict(list)
    ours = []
    for score_path in sorted(Path(args.run_root).rglob("scores.json")):
        score = json.loads(score_path.read_text())
        if not score.get("accepted"):
            continue
        run = score_path.parent
        job = json.loads((run / "job.json").read_text())
        if job["source_action_id"] not in pool:
            continue
        meta = job["case_metadata"]
        length = int(meta["valid_frames"])
        trimmed = run / "policy_obs.mp4"
        if not trimmed.exists():
            trim(run / "generated.mp4", trimmed, length, args.fps)
        row = {
            "source_action_id": job["source_action_id"],
            "hdf5_path": meta["hdf5"],
            "episode_key": meta["demo"],
            "video_path": str(trimmed.resolve()),
            "task": meta["task"],
            "target_id": job["target_id"],
            "target_family": job["target_family"],
            "route": job["route"],
            "seed": job["seed"],
            "acceptance_version": score.get("acceptance_version"),
        }
        mapping[meta["task"]].append(row)
        ours.append(row)

    for task, rows in mapping.items():
        (out / "mapping" / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    base = [{"source_action_id": s["source_action_id"], "task": s["metadata"]["task"],
             "hdf5_path": s["metadata"]["hdf5"], "episode_key": s["metadata"]["demo"]} for s in sources]
    (out / "split" / "source.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    (out / "split" / "anchordream.jsonl").write_text(
        "".join(json.dumps({**r, "rgb_suffix": "_generated_vanilla_189"}) + "\n" for r in base)
    )
    (out / "split" / "ours.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ours))
    summary = {t: len(r) for t, r in mapping.items()}
    (out / "mapping_summary.json").write_text(json.dumps({"accepted_per_task": summary, "total_sources": len(base)}, indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
