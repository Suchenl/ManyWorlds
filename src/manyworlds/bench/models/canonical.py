"""Map every generated video back into its source's pixel geometry (one rule for all models).

Rule: each model sees the source through its own official geometric preprocessing; we invert
that preprocessing and nothing else.
  * ``full``        the model output covers the whole source frame (aspect-preserving resize, or the
                    model's own fixed-size stretch such as RoboTransfer 640x384) -> resize the output
                    to the source W x H.
  * ``cover_crop``  the official pipeline resized the conditioning input to cover the model canvas and
                    center-cropped it (Cosmos-Predict2 Video2World, 768x432 from a square source) ->
                    the output covers only the centred source box of aspect ow:oh; resize it to that
                    box, paste into a black W x H canvas and record ``valid_box``.
Metrics must be computed inside ``valid_box`` (x0, y0, x1, y1 in source pixels, end-exclusive).
Frames are not resampled here; ``frame_indices`` in generation.json maps output frames to source frames.

Writes ``output_canonical.mp4`` and ``canonical.json`` next to ``output.mp4``. Run remotely:
    python -m manyworlds.bench.models.canonical --loop 600      # sweep all runs every 10 min
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from manyworlds.bench.paths import BENCH_OUT

from .media import read_frames, write_video

RULE = "invert-official-geometry-v1"


def valid_box(mode: str, src_wh: tuple[int, int], out_wh: tuple[int, int]) -> tuple[int, int, int, int]:
    W, H = src_wh
    if mode == "full":
        return 0, 0, W, H
    if mode == "cover_crop":
        ow, oh = out_wh
        s = max(ow / W, oh / H)
        bw, bh = min(W, round(ow / s)), min(H, round(oh / s))
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        return x0, y0, x0 + bw, y0 + bh
    raise ValueError(f"unknown geometry mode {mode!r}")


def canonicalize_unit(unit: Path, sources_root: Path, overwrite: bool = False) -> dict[str, Any] | None:
    gj = unit / "generation.json"
    out_json = unit / "canonical.json"
    rec = json.loads(gj.read_text(encoding="utf-8"))
    if rec.get("status") != "ok" or not rec.get("output_path") or (out_json.exists() and not overwrite):
        return None
    src = json.loads((sources_root / rec["source_id"] / "source.json").read_text(encoding="utf-8"))
    W, H = int(src["width"]), int(src["height"])
    mode = (rec.get("extra") or {}).get("geometry", {}).get("mode", "full")
    frames = read_frames(rec["output_path"])
    ow, oh = frames[0].size
    x0, y0, x1, y1 = valid_box(mode, (W, H), (ow, oh))
    canvas = np.zeros((H, W, 3), np.uint8)
    out_frames = []
    for f in frames:
        c = canvas.copy()
        c[y0:y1, x0:x1] = np.asarray(f.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC))
        out_frames.append(c)
    fps = float((rec.get("extra") or {}).get("fps") or src["fps"])
    write_video(out_frames, unit / "output_canonical.mp4", fps)
    meta = {"rule": RULE, "mode": mode, "source_wh": [W, H], "output_wh": [ow, oh], "valid_box": [x0, y0, x1, y1],
            "frames": len(out_frames), "fps": fps, "video": str((unit / "output_canonical.mp4").resolve())}
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def ok_units(gen_root: Path, runs: list[str] | None, seen: set[str]) -> list[Path]:
    """Finished units listed in _queue/progress.jsonl (avoids walking ~1e5 unit dirs on KFS)."""
    out = []
    prog = gen_root / "_queue" / "progress.jsonl"
    if not prog.exists():
        return out
    for line in prog.open(encoding="utf-8"):
        d = json.loads(line)
        key = f"{d['run']}/{d['unit']}"
        if d["status"] == "ok" and key not in seen and (not runs or d["run"] in runs):
            seen.add(key)
            out.append(gen_root / d["run"] / d["unit"])
    return out


def sweep(gen_root: Path, sources_root: Path, runs: list[str] | None, seen: set[str], full_scan: bool = False) -> dict[str, int]:
    counts = {"done": 0, "failed": 0}
    if full_scan:
        units = [u for r in sorted(gen_root.iterdir()) if r.is_dir() and not r.name.startswith("_")
                 and (not runs or r.name in runs) for u in sorted(r.iterdir())]
    else:
        units = ok_units(gen_root, runs, seen)
    for unit in units:
        if True:
            if not (unit / "generation.json").exists() or (unit / "canonical.json").exists():
                continue
            try:
                if canonicalize_unit(unit, sources_root):
                    counts["done"] += 1
            except Exception as exc:  # leave the unit for the next sweep
                counts["failed"] += 1
                print(json.dumps({"failed": str(unit), "error": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gen-root", default=str(BENCH_OUT / "generations"))
    p.add_argument("--sources-root", default=str(BENCH_OUT / "sources"))
    p.add_argument("--runs", default=None, help="comma list; default all non-underscore run dirs")
    p.add_argument("--unit", default=None, help="canonicalize one unit dir (overwrites)")
    p.add_argument("--full-scan", action="store_true", help="walk every run dir instead of reading progress.jsonl")
    p.add_argument("--loop", type=float, default=0, help="re-sweep every N seconds until a STOP file appears")
    p.add_argument("--stop-file", default=str(BENCH_OUT / "generations" / "_queue" / "STOP"))
    args = p.parse_args()
    if args.unit:
        print(json.dumps(canonicalize_unit(Path(args.unit), Path(args.sources_root), overwrite=True)))
        return 0
    runs = args.runs.split(",") if args.runs else None
    seen: set[str] = set()
    while True:
        c = sweep(Path(args.gen_root), Path(args.sources_root), runs, seen, full_scan=args.full_scan)
        print(json.dumps({"time": time.strftime("%F %T"), **c}), flush=True)
        if not args.loop or Path(args.stop_file).exists():
            return 0
        time.sleep(args.loop)


if __name__ == "__main__":
    raise SystemExit(main())
