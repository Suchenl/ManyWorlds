#!/usr/bin/env python
"""Register AnchorDream's released generated observations as scoreable runs.

For every source in the ledger (mg demos exported by robocasa_export_sources.py),
the released ``robot0_agentview_left_image_generated_vanilla_189`` frames at the
source's own trajectory indices are upsampled exactly like our motion references
and written as runs/anchordream/<case>/anchordream/seed_000000/, so the same
scorer and analysis apply. AnchorDream's generator is not re-run or modified.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image

KEY = "robot0_agentview_left_image_generated_vanilla_189"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True)
    p.add_argument("--target-id", required=True)
    p.add_argument("--target-family", required=True)
    p.add_argument("--target-prompt", required=True)
    p.add_argument("--out-dir", required=True, help="run root (…/runs)")
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()

    rows = [json.loads(x) for x in Path(args.sources).read_text().splitlines() if x.strip()]
    for row in rows:
        meta = row["metadata"]
        sid = row["source_action_id"]
        case_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{sid}__{args.target_id}")
        run = Path(args.out_dir) / "anchordream" / case_id / "anchordream" / "seed_000000"
        run.mkdir(parents=True, exist_ok=True)
        h, w = meta["export_resolution"]
        with h5py.File(meta["hdf5"], "r") as f:
            gen = f["data"][meta["demo"]]["obs"][KEY][()]
        frames = [Image.fromarray(gen[i]).resize((w, h), Image.Resampling.BICUBIC) for i in meta["frame_indices"]]
        out = run / "generated.mp4"
        writer = imageio.get_writer(str(out), fps=args.fps, quality=9, macro_block_size=1)
        for im in frames:
            writer.append_data(np.asarray(im))
        writer.close()
        job = {
            "experiment_id": "anchordream_released_vanilla_189",
            "backbone": "anchordream",
            "backend": "released_hdf5",
            "case_id": case_id,
            "source_action_id": sid,
            "target_id": args.target_id,
            "target_family": args.target_family,
            "route": "anchordream",
            "seed": 0,
            "motion_reference": None,
            "picture_refs": [],
            "target_prompt": args.target_prompt,
            "source_video": row["source_video"],
            "visual_action": row["visual_action"],
            "case_metadata": meta,
            "released_key": KEY,
        }
        (run / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        (run / "result.json").write_text(json.dumps({"status": "success", **job, "output_path": str(out)}, indent=2) + "\n")
        print(json.dumps({"registered": case_id}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
