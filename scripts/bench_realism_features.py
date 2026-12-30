#!/usr/bin/env python
"""DINOv3 CLS (16 frames) + V-JEPA 2.1 clip features for canonical videos. Remote GPU only.
Input: manifest jsonl {id, canon, ok}. Output: npz {ids, dino (N,16,1024) f16, vjepa (N,1024) f32}.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.features import N_FRAMES, DinoV3CLS, VJEPA21  # noqa: E402
from manyworlds.bench.realism.preprocess import central_window, decode, uniform_indices  # noqa: E402


def _load(path: str) -> tuple[np.ndarray, np.ndarray]:
    v = decode(path)
    return v[uniform_indices(len(v), N_FRAMES)], v[central_window(len(v), N_FRAMES)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-vjepa", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("ok", True)]
    dino = DinoV3CLS()
    vj = None if args.no_vjepa else VJEPA21()
    ids, d_all, v_all = [], [], []
    with ThreadPoolExecutor(16) as ex:
        for s in range(0, len(rows), args.batch):
            chunk = rows[s: s + args.batch]
            loaded = list(ex.map(lambda r: _load(r["canon"]), chunk))
            uni = np.stack([u for u, _ in loaded])
            d = dino(uni.reshape(-1, *uni.shape[2:])).reshape(len(chunk), N_FRAMES, -1)
            d_all.append(d.astype(np.float16))
            if vj is not None:
                v_all.append(vj(np.stack([c for _, c in loaded])).astype(np.float32))
            ids += [r["id"] for r in chunk]
            if (s // args.batch) % 20 == 0:
                print(f"{s + len(chunk)}/{len(rows)}", flush=True)
    out = {"ids": np.array(ids), "dino": np.concatenate(d_all)}
    if v_all:
        out["vjepa"] = np.concatenate(v_all)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print("saved", args.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
