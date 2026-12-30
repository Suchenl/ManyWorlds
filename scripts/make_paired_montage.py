#!/usr/bin/env python
"""Qualitative montage for one matched tuple: source | Visual Action | direct | visual_action.

Rows are labelled with run IDs so figure panels trace back to exact runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

FRACTIONS = (0.0, 1 / 3, 2 / 3, 1.0)


def frames(path: Path, n: int, size: int) -> list[np.ndarray]:
    r = imageio.get_reader(str(path))
    f = [x for x in r]
    r.close()
    idx = [round(q * (len(f) - 1)) for q in np.linspace(0, 1, n)] if len(f) != n else list(range(n))
    return [np.asarray(Image.fromarray(f[i]).resize((size, size), Image.Resampling.BILINEAR)) for i in idx]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--backbone", default="h3")
    p.add_argument("--case", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=200)
    args = p.parse_args()

    base = Path(args.run_root) / args.backbone / args.case
    job = json.loads((base / "direct" / f"seed_{args.seed:06d}" / "job.json").read_text())
    n = len(job["case_metadata"]["frame_indices"])
    pick = [round(q * (n - 1)) for q in FRACTIONS]
    rows = {
        "source": Path(job["source_video"]),
        "visual_action (render)": Path(job["visual_action"]),
    }
    for route in ("direct", "visual_action"):
        rd = base / route / f"seed_{args.seed:06d}"
        s = json.loads((rd / "scores.json").read_text()) if (rd / "scores.json").exists() else {}
        label = f"{route} ac={s.get('action_consistency', 0):.2f} tf={s.get('target_fidelity') or 0:.2f} acc={s.get('accepted')}"
        rows[label] = rd / "generated.mp4"
    lab_w = 260
    canvas = Image.new("RGB", (lab_w + args.size * len(pick), args.size * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (label, path) in enumerate(rows.items()):
        fr = frames(path, n, args.size)
        for c, i in enumerate(pick):
            canvas.paste(Image.fromarray(fr[i]), (lab_w + c * args.size, r * args.size))
        draw.text((6, r * args.size + args.size // 2), label, fill="black")
    draw.text((6, 4), f"{args.backbone} {args.case} seed={args.seed}", fill="black")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
