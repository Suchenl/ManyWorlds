"""Video/image IO shared by the GPU-side backends (imageio + PIL only)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def read_frames(path: str | Path, indices: Sequence[int] | None = None, size: tuple[int, int] | None = None) -> list[Image.Image]:
    """Read an mp4 (or PNG dir) as RGB PIL frames; ``size`` is (width, height)."""
    path = Path(path)
    if path.is_dir():
        frames = [Image.open(p).convert("RGB") for p in sorted(path.glob("*.png"))]
    else:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path))
        try:
            frames = [Image.fromarray(np.asarray(f)[..., :3]) for f in reader]
        finally:
            reader.close()
    if not frames:
        raise ValueError(f"no frames in {path}")
    if indices is not None:
        frames = [frames[min(int(i), len(frames) - 1)] for i in indices]
    if size is not None:
        frames = [f.resize(size, Image.Resampling.BILINEAR) for f in frames]
    return frames


def video_meta(path: str | Path) -> tuple[int, float, int, int]:
    """(num_frames, fps, width, height)."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        n = reader.count_frames()
        first = reader.get_data(0)
    finally:
        reader.close()
    return int(n), float(meta.get("fps", 0.0)), int(first.shape[1]), int(first.shape[0])


def write_video(frames: Sequence, path: str | Path, fps: float) -> None:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.mp4")
    writer = imageio.get_writer(str(tmp), fps=fps, quality=9, macro_block_size=1)
    try:
        for f in frames:
            writer.append_data(np.asarray(f.convert("RGB") if isinstance(f, Image.Image) else f)[..., :3].astype(np.uint8))
    finally:
        writer.close()
    tmp.replace(path)


def load_image(path: str | Path, size: tuple[int, int] | None = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img.resize(size, Image.Resampling.BICUBIC) if size else img
