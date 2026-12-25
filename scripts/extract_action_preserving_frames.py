#!/usr/bin/env python
"""Extract fixed diagnostic frames from generated experiment videos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image


FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def extract(video: Path, out_dir: Path) -> list[str]:
    reader = imageio.get_reader(str(video))
    try:
        frames = [frame for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"video contains no frames: {video}")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    last = len(frames) - 1
    for frac in FRACTIONS:
        idx = int(round(frac * last))
        path = out_dir / f"frame_{int(round(frac * 100)):03d}_idx{idx:04d}.png"
        Image.fromarray(frames[idx]).save(path)
        outputs.append(str(path))
    return outputs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    args = p.parse_args()
    root = Path(args.run_root)
    done = 0
    for result_path in sorted(root.rglob("result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "success":
            continue
        video = result_path.parent / "generated.mp4"
        if not video.exists():
            continue
        outputs = extract(video, result_path.parent / "diagnostic_frames")
        (result_path.parent / "diagnostic_frames.json").write_text(
            json.dumps(outputs, indent=2) + "\n", encoding="utf-8"
        )
        done += 1
    print(json.dumps({"videos_processed": done}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
