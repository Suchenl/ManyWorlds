#!/usr/bin/env python
"""Canonical re-encode of the realism pool (or any list of videos). Remote only:
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd $REPO && $ENV/bin/python scripts/bench_realism_preprocess.py --workers 48'
Writes outputs/bench/realism_cache/canon/**.mp4 and a manifest jsonl {id, canon, ok, error}.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.pool import load_pool  # noqa: E402
from manyworlds.bench.realism.preprocess import CACHE, CANON, FORENSIC, FORENSIC_CACHE, cache_path, canonicalize  # noqa: E402

SPEC = {"canon": (CANON, CACHE), "forensic": (FORENSIC, FORENSIC_CACHE)}
MODE = "canon"


def _job(item: tuple[str, dict, float]) -> dict:
    eid, locator, fps = item
    c, cache = SPEC[MODE]
    out = cache_path(eid, cache)
    try:
        canonicalize(locator, out, fps_default=fps, c=c)
        return {"id": eid, "canon": str(out), "ok": True}
    except Exception as e:  # noqa: BLE001
        return {"id": eid, "canon": str(out), "ok": False, "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-800:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--videos", default=None, help="jsonl of {id, path} to canonicalise instead of the pool")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=sorted(SPEC), default="canon", help="forensic = detector-side spec for p_auth")
    args = ap.parse_args()
    global MODE
    MODE = args.mode
    suffix = "" if MODE == "canon" else f".{MODE}"

    if args.videos:
        rows = [json.loads(line) for line in Path(args.videos).read_text().splitlines() if line.strip()]
        items = [(r["id"], r.get("locator") or {"kind": "mp4", "path": r["path"]}, r.get("native_fps", 16.0)) for r in rows]
        manifest = Path(args.manifest or Path(args.videos).with_suffix(f"{suffix}.canon.jsonl"))
    else:
        entries, _ = load_pool(args.pool)
        items = [(e.id, e.locator, e.native_fps) for e in entries]
        manifest = Path(args.manifest or CACHE.parent / f"pool{suffix}_canon.jsonl")
    if args.limit:
        items = items[: args.limit]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with Pool(args.workers) as pool, manifest.open("w") as f:
        for i, r in enumerate(pool.imap_unordered(_job, items, chunksize=2)):
            n_ok += r["ok"]
            f.write(json.dumps(r) + "\n")
            if not r["ok"] or (i + 1) % 200 == 0:
                print(f"[{i + 1}/{len(items)}] ok={n_ok}", r.get("error", ""), flush=True)
    print(f"done {n_ok}/{len(items)} -> {manifest}")


if __name__ == "__main__":
    main()
