#!/usr/bin/env python
"""Write generated single-view observations into a RoboCasa HDF5 copy.

The mapping JSONL must contain:
  hdf5_path: source RoboCasa HDF5
  episode_key: key under /data, e.g. demo_0
  video_path: generated single-view MP4
Optional:
  source_action_id

This script is deliberately strict: generated frame count must exactly equal the
episode action length and the source RGB observation length. It never
interpolates or pads action-aligned video.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def read_mapping(path: str):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in ("hdf5_path", "episode_key", "video_path") if not row.get(k)]
        if missing:
            raise ValueError(f"{path}:{line_no} missing {missing}")
        rows.append(row)
    return rows


def load_video(path: str, *, height: int, width: int) -> np.ndarray:
    reader = imageio.get_reader(path)
    try:
        frames = [frame for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no frames in generated video: {path}")

    from PIL import Image

    out = []
    for frame in frames:
        rgb = Image.fromarray(frame).convert("RGB")
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        out.append(np.asarray(rgb, dtype=np.uint8))
    return np.stack(out, axis=0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mapping-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--camera", default="robot0_agentview_left_image")
    p.add_argument("--suffix", required=True, help="e.g. _generated_action_preserving")
    p.add_argument("--overwrite-key", action="store_true")
    p.add_argument("--filter-key", default="", help="write a robomimic mask of the injected episodes")
    args = p.parse_args()
    if not args.suffix.startswith("_"):
        raise SystemExit("--suffix must start with '_'")

    rows = read_mapping(args.mapping_jsonl)
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(Path(row["hdf5_path"]).resolve())].append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {"files": [], "episodes_written": 0}

    try:
        import h5py
    except Exception as exc:
        raise SystemExit("h5py is required") from exc

    for src_str, file_rows in sorted(grouped.items()):
        src = Path(src_str)
        if not src.exists():
            raise FileNotFoundError(src)
        dst = out_dir / src.name
        if dst.exists():
            raise FileExistsError(
                f"output HDF5 already exists: {dst}; use a fresh out-dir"
            )
        shutil.copy2(src, dst)
        file_audit = {"source": str(src), "output": str(dst), "episodes": []}

        with h5py.File(dst, "r+") as f:
            data = f["data"]
            for row in file_rows:
                episode_key = str(row["episode_key"])
                if episode_key not in data:
                    raise KeyError(f"{src}: missing /data/{episode_key}")
                ep = data[episode_key]
                obs = ep["obs"]
                if args.camera not in obs:
                    raise KeyError(
                        f"{src}:{episode_key}: missing source camera {args.camera}"
                    )
                action_len = int(ep["actions"].shape[0])
                source_shape = tuple(int(x) for x in obs[args.camera].shape)
                if len(source_shape) != 4 or source_shape[-1] != 3:
                    raise ValueError(
                        f"unexpected source RGB shape {source_shape} for "
                        f"{src}:{episode_key}:{args.camera}"
                    )
                source_len, height, width, _ = source_shape
                if source_len != action_len:
                    raise ValueError(
                        f"source observation/action mismatch before injection: "
                        f"{src}:{episode_key}: obs={source_len}, actions={action_len}"
                    )

                video = load_video(
                    str(row["video_path"]), height=height, width=width
                )
                if int(video.shape[0]) != action_len:
                    raise ValueError(
                        f"generated video/action mismatch: {row['video_path']} has "
                        f"{video.shape[0]} frames but {src}:{episode_key} has "
                        f"{action_len} actions. Do not interpolate silently."
                    )

                # robomimic_dev reads <camera><rgb_suffix>, e.g.
                # robot0_agentview_left_image_generated_vanilla_189 (AnchorDream).
                key = f"{args.camera}{args.suffix}"
                if key in obs:
                    if not args.overwrite_key:
                        raise KeyError(
                            f"{src}:{episode_key}: generated key already exists: {key}"
                        )
                    del obs[key]
                obs.create_dataset(
                    key,
                    data=video,
                    compression="gzip",
                    compression_opts=6,
                    shuffle=True,
                    chunks=True,
                )
                entry = {
                    "episode_key": episode_key,
                    "source_action_id": row.get("source_action_id"),
                    "video_path": str(Path(row["video_path"]).resolve()),
                    "key": key,
                    "frames": action_len,
                    "shape": list(video.shape),
                }
                file_audit["episodes"].append(entry)
                audit["episodes_written"] += 1

            if args.filter_key:
                # Same accepted subset for every synthetic condition that reads this copy.
                demos = sorted({str(r["episode_key"]) for r in file_rows}, key=lambda k: int(k.split("_")[-1]))
                mask = f.require_group("mask")
                if args.filter_key in mask:
                    del mask[args.filter_key]
                mask.create_dataset(args.filter_key, data=np.array(demos, dtype="S"))
                file_audit["filter_key"] = {"name": args.filter_key, "episodes": len(demos)}

        audit["files"].append(file_audit)

    (out_dir / "injection_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
