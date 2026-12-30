#!/usr/bin/env python3
"""Gate v10/v11 ghost p_arm (outputs/tmp/ghost/ghost_vlm.py, Qwen3.8-27B no-think, as prod) on a separate workspace
W = $MW_POL laid out like prod. Items: every generated attempt of <W>/manifest.jsonl for the given runs that has no
record yet in <W>/ghost/ghost_vlm_rt.jsonl (the file merge_v10_scores.py reads; records carry their run).

    MW_POL=<W> python scripts/dataset/newsrc_ghost.py --urls http://h:p/v1 [--runs h3_sv_turbo h3_sv_turbo_s1]
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ["MW_POL"])
sys.path.insert(0, str(REPO / "outputs/tmp/ghost"))
import common  # noqa: E402

common.W = W
import ghost_vlm  # noqa: E402

ghost_vlm.W = W

ap = argparse.ArgumentParser()
ap.add_argument("--urls", required=True)
ap.add_argument("--runs", nargs="+", default=["h3_sv_turbo"])
ap.add_argument("--workers", default="32")
a = ap.parse_args()
G = W / "ghost"
G.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(W / "manifest.jsonl") if l.strip()]
for run in a.runs:   # ghost_vlm skips done units by unit id only: one output file per run
    items = [{"unit": u, "run": run, "source_id": r["source_id"], "family": r["family"]}
             for r in rows if (u := f"{r['source_id']}__{r['request_id']}")
             and (W / "generations" / run / u / "canonical.json").exists()]
    f = G / f"items_{run}.jsonl"
    f.write_text("".join(json.dumps(i) + "\n" for i in items))
    print(f"ghost {run}: {len(items)} items", flush=True)
    if items:
        sys.argv = ["ghost_vlm.py", "--items", str(f), "--out", str(G / f"ghost_vlm_{run}.jsonl"), "--urls", a.urls,
                    "--qs", "arm", "--no-think", "--workers", a.workers]
        ghost_vlm.main()
# merge_v10_scores.py reads ghost_vlm_rt.jsonl and filters by run
(G / "ghost_vlm_rt.jsonl").write_text("".join(p.read_text() for p in sorted(G.glob("ghost_vlm_h3_*.jsonl"))))
