"""Helpers shared by the per-domain source builders (video/GT writers, projection, selection)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from manyworlds.bench.paths import BENCH_OUT, REPO
from manyworlds.bench.schema import GT_KEYS, SourceRecord, write_json

SOURCES_OUT = BENCH_OUT / "sources"
CONFIG_DIR = REPO / "configs" / "bench"
MASK_KEYS = ("robot_mask", "object_mask")


def stable_hash(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


def stable_order(items: Iterable[Any], key=str, salt: str = "") -> list[Any]:
    return sorted(items, key=lambda x: stable_hash(salt + key(x)))


def source_dir(source_id: str, root: Path | None = None) -> Path:
    return (root or SOURCES_OUT) / source_id


def write_video(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> int:
    """H.264 yuv420p, constant fps, near-lossless (crf 12). Returns the frame count."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=None, macro_block_size=1,
        pixelformat="yuv420p", ffmpeg_params=["-crf", "12", "-preset", "medium"],
    )
    n = 0
    for f in frames:
        writer.append_data(np.ascontiguousarray(f, dtype=np.uint8))
        n += 1
    writer.close()
    return n


def pack_mask(mask: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(mask, dtype=bool), axis=-1)


def unpack_mask(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.dtype == bool:
        return arr
    return np.unpackbits(arr, axis=-1, count=width).astype(bool)


def save_gt(path: str | Path, **arrays: np.ndarray) -> None:
    """Write gt.npz. Only GT_KEYS are allowed; (T,H,W) masks are bit-packed on the last axis."""
    unknown = set(arrays) - set(GT_KEYS)
    if unknown:
        raise KeyError(f"not in GT_KEYS: {sorted(unknown)}")
    out = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        if k in MASK_KEYS:
            v = pack_mask(v)
        elif k == "keypoint_names":
            v = v.astype(str)
        out[k] = v
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def load_gt(path: str | Path, width: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in MASK_KEYS:
        if k in d:
            d[k] = unpack_mask(d[k], width)
    return d


def mask_centroid(masks: np.ndarray) -> np.ndarray:
    """(T,H,W) bool -> (T,2) float32 (x, y) pixel centroid, NaN where the mask is empty."""
    T = masks.shape[0]
    out = np.full((T, 2), np.nan, np.float32)
    for t in range(T):
        ys, xs = np.nonzero(masks[t])
        if len(xs):
            out[t] = (xs.mean(), ys.mean())
    return out


def at_rest(positions: np.ndarray, thresh_m: float = 1e-3, extra_speed: np.ndarray | None = None,
            extra_thresh: float = np.inf) -> np.ndarray:
    """Per-frame 'object at rest': translational speed < thresh (m/frame) and optional extra speed
    (e.g. joint rate) < extra_thresh. Frame 0 copies frame 1."""
    p = np.asarray(positions, dtype=np.float64)
    v = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    rest = v < thresh_m
    if extra_speed is not None:
        rest &= np.abs(np.diff(np.asarray(extra_speed, np.float64), axis=0)) < extra_thresh
    return np.concatenate([rest[:1], rest]) if len(rest) else np.ones(len(p), bool)


def project(points_w: np.ndarray, K: np.ndarray, T_cw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV convention. points_w (...,3); T_cw world->camera 4x4 (z forward, y down).
    Returns (uv (...,2) float32, depth (...,) float32 camera-z)."""
    P = np.asarray(points_w, np.float64)
    Pc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = Pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * Pc[..., 0] / z + K[0, 2]
        v = K[1, 1] * Pc[..., 1] / z + K[1, 2]
    return np.stack([u, v], -1).astype(np.float32), z.astype(np.float32)


def in_frame(uv: np.ndarray, depth: np.ndarray, width: int, height: int) -> np.ndarray:
    return (depth > 1e-3) & (uv[..., 0] >= 0) & (uv[..., 0] < width) & (uv[..., 1] >= 0) & (uv[..., 1] < height)


def depth_visible(uv: np.ndarray, depth: np.ndarray, depth_map: np.ndarray, robot_mask: np.ndarray,
                  tol_m: float = 0.02, radius: int = 2) -> np.ndarray:
    """Keypoint visibility from simulated depth: in frame and either a robot pixel lies within
    `radius` px (point sits inside its own link) or nothing is closer than depth - tol."""
    H, W = depth_map.shape
    vis = in_frame(uv, depth, W, H)
    out = np.zeros(vis.shape, bool)
    for j in np.nonzero(vis)[0]:
        x, y = int(uv[j, 0]), int(uv[j, 1])
        y0, y1, x0, x1 = max(0, y - radius), min(H, y + radius + 1), max(0, x - radius), min(W, x + radius + 1)
        out[j] = bool(robot_mask[y0:y1, x0:x1].any()) or bool(depth_map[y, x] >= depth[j] - tol_m)
    return out


def write_source(rec: SourceRecord, out_dir: Path) -> None:
    write_json(rec, out_dir / "source.json")


STAGING = BENCH_OUT / "_staging"
MEDIA_FILES = ("source.mp4", "gt.npz", "camera.npz")


def materialize(staged: Path, tier: str, extra: dict | None = None, root: Path | None = None) -> Path:
    """Publish a staged export as outputs/bench/sources/<id>/: media are symlinked to the staged
    files (existing regular files are kept), source.json is rewritten with the final tier/paths."""
    rec = json.loads((staged / "source.json").read_text())
    dst = (root or SOURCES_OUT) / rec["source_id"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in MEDIA_FILES:
        src, link = staged / name, dst / name
        if not src.exists():
            continue
        if link.is_symlink() or not link.exists():
            if not link.exists():
                link.symlink_to(src.resolve())
        else:  # an earlier direct export: refresh its content in place from the staged copy
            import shutil

            shutil.copyfile(src, link)
    rec["tier"] = tier
    rec["video_path"] = str(dst / "source.mp4")
    rec["gt_path"] = str(dst / "gt.npz")
    if (dst / "camera.npz").exists():
        rec.setdefault("extra", {})["camera_file"] = str(dst / "camera.npz")
    rec.setdefault("extra", {}).update(extra or {})
    rec["extra"]["staged_dir"] = str(staged)
    (dst / "source.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return dst


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def dump_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def rel(path: str | Path) -> str:
    """Repo-relative path string when possible (records stay valid if the repo moves)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)
