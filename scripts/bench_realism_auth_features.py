#!/usr/bin/env python
"""Extract p_auth v2 backbone features (realism/auth.py) for a list of FORENSIC-canonical videos. Remote GPU:
  tgpu ... CUDA_VISIBLE_DEVICES=k $VENV/bin/python scripts/bench_realism_auth_features.py \
      --canon outputs/bench/realism_auth/general.forensic.canon.jsonl --out outputs/bench/realism_auth/feats/general \
      --shard k --num-shards n
Writes <out>.shard{k}.npz with ids + clip/dino/vjepa arrays (float16).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.auth import AuthBackbones, sample  # noqa: E402
from manyworlds.bench.realism.preprocess import decode  # noqa: E402


class _DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            frames, clip16 = sample(decode(r["canon"], 0))
            return r["id"], frames, clip16
        except Exception:  # noqa: BLE001
            return r["id"], None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", nargs="+", required=True, help="canon manifests {id, canon, ok}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    rows = [r for m in args.canon for r in map(json.loads, open(m)) if r.get("ok")]
    rows = sorted({r["id"]: r for r in rows}.values(), key=lambda r: r["id"])[args.shard::args.num_shards]
    bb = AuthBackbones()
    dl = torch.utils.data.DataLoader(_DS(rows), batch_size=None, num_workers=args.workers, prefetch_factor=4)
    acc: dict[str, list] = {"ids": [], "clip": [], "dino": [], "vjepa": []}
    t0 = time.time()
    for i, (vid, frames, clip16) in enumerate(dl):
        if frames is None:
            print("decode failed", vid, flush=True)
            continue
        f = bb(np.asarray(frames), np.asarray(clip16))
        acc["ids"].append(vid)
        for k in ("clip", "dino", "vjepa"):
            acc[k].append(f[k].astype(np.float16))
        if (i + 1) % 500 == 0:
            print(f"[{i + 1}/{len(rows)}] {time.time() - t0:.0f}s", flush=True)
    out = Path(f"{args.out}.shard{args.shard}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(acc["ids"]), **{k: np.stack(acc[k]) for k in ("clip", "dino", "vjepa")})
    print("wrote", out, len(acc["ids"]), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
