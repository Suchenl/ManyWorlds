#!/usr/bin/env python
"""Export a few Open X-Embodiment RLDS episodes (TFRecord) to jpg folders for the realism pool.

Needs TensorFlow + tfds: run with the `openx` conda env on a remote node, e.g.
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'python \
      scripts/bench_realism_export_openx.py'
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO = Path(__file__).resolve().parents[1]
DATASETS = {  # name -> (builder dir, image key, fps)
    "fractal20220817_data": (os.path.expandvars("${MANYWORLDS_DATA}/open-x/0.1.0/fractal20220817_data/0.1.0"), "image", 3),
    "jaco_play": (os.path.expandvars("${MANYWORLDS_DATA}/openx/jaco_play/0.1.0"), "image", 10),
    "viola": (os.path.expandvars("${MANYWORLDS_DATA}/openx/viola/0.1.0"), "agentview_rgb", 20),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "outputs/bench/realism_cache/openx_frames"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--stride", type=int, default=5, help="take every k-th episode to spread over the dataset")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    for name, (bdir, key, fps) in DATASETS.items():
        if args.only and name not in args.only:
            continue
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        builder = tfds.builder_from_directory(bdir)
        ds = builder.as_dataset(split="train", shuffle_files=False)
        done = 0
        for i, ep in enumerate(ds):
            if i % args.stride:
                continue
            ep_dir = out / f"ep{i:06d}"
            if not (ep_dir / "done").exists():
                ep_dir.mkdir(exist_ok=True)
                for t, step in enumerate(ep["steps"]):
                    if t >= args.max_frames:
                        break
                    img = step["observation"][key]
                    tf.io.write_file(str(ep_dir / f"{t:04d}.jpg"), tf.io.encode_jpeg(img, quality=95))
                (ep_dir / "done").write_text("")
            done += 1
            if done >= args.n:
                break
        (out / "meta.json").write_text(json.dumps({"dataset": name, "fps": fps, "image_key": key, "n": done}))
        print(name, done, flush=True)


if __name__ == "__main__":
    main()
