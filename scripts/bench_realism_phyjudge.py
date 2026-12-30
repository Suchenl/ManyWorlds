#!/usr/bin/env python
"""PhyJudge-9B pass (transformers + PEFT backend, see realism/phyjudge.PhyJudgeHF). Remote GPU only.

Needs transformers>=5 (Qwen3.5); kept out of the env in a --target dir:
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd $REPO && CUDA_VISIBLE_DEVICES=k \
      PYTHONPATH=outputs/bench/realism_cache/pydeps_hf $VENV/bin/python scripts/bench_realism_phyjudge.py \
      --model cosmos_transfer2_5 [--shard k --num-shards n]'

--model: merges phyjudge_* into each ScoreRecord (other keys untouched).
--videos x.jsonl ({id, path, caption}): writes <out> jsonl instead (smoke tests, contrast sets).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.paths import resolve  # noqa: E402
from manyworlds.bench.realism.phyjudge import PhyJudgeHF  # noqa: E402
from manyworlds.bench.realism.scoring import merge_metrics  # noqa: E402

DEFAULT_CAPTION = "A robot manipulates objects on a table."


def _collect(model: str) -> list[dict]:
    spec = importlib.util.spec_from_file_location("_score", REPO / "scripts/bench_realism_score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.collect(model, False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--videos", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--enable-thinking", choices=["default", "true", "false"], default="false")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    assert bool(args.model) != bool(args.videos)

    items = _collect(args.model) if args.model else [json.loads(x) for x in open(args.videos) if x.strip()]
    items = items[args.shard::args.num_shards]
    if args.limit:
        items = items[:args.limit]
    think = {"default": None, "true": True, "false": False}[args.enable_thinking]
    judge = PhyJudgeHF(resolve("metrics", "qwen3_5_9b"), resolve("metrics", "phyjudge_9b_lora"),
                       fps=args.fps, max_new_tokens=args.max_new_tokens, enable_thinking=think)
    out = None
    if args.videos:
        out = open(args.out or f"{args.videos}.phyjudge.shard{args.shard}.jsonl", "a")
    for i, it in enumerate(items):
        t0 = time.time()
        pj = judge.score(it["path"], it.get("caption") or DEFAULT_CAPTION)
        if out is not None:
            out.write(json.dumps({"id": it["id"], **pj}, ensure_ascii=False) + "\n")
            out.flush()
        else:
            g = it["rec"]
            merge_metrics(g.model, g.source_id, g.request_id, pj["metrics"], extra={"phyjudge_raw": pj["raw"]})
        print(f"[{i + 1}/{len(items)}] {it['id']} {time.time() - t0:.1f}s {pj['metrics']}", flush=True)


if __name__ == "__main__":
    main()
