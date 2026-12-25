#!/usr/bin/env python3
"""Gate v11 leak scores (p_leak) for the policy workspace: items for every generated attempt of the manifest units
(scripts/audit/leak_items.prod_item with W = <W_POL>), scored by the frozen client scripts/audit/leak_vlm.py against a
Qwen3.8-27B ``ubench-judge`` endpoint, as for production (outputs/tmp/v11/REPORT.md). Records land in
<W_POL>/leak/leak_<run>.s<i>.jsonl, read by ``pick_attempts.py --rule v11 --leak-dir <W_POL>/leak``.

    python scripts/policy/policy_leak.py --urls http://<host>:18861/v1 [--runs h3_sv_turbo h3_sv_turbo_s1] [--nsh 4]

Resumable: keys already in any leak_*.jsonl under <W_POL>/leak are skipped. Exit 1 when some item has no score.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = C.W_POL / "leak"


def _leak_items():
    spec = importlib.util.spec_from_file_location("leak_items", REPO / "scripts/audit/leak_items.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.W = C.W_POL
    return m


def scored_keys() -> set[str]:
    keys = set()
    for p in OUT.glob("leak_*.jsonl"):
        for r in C.read_jsonl(p):
            if "error" not in r and r.get("p_leak") is not None:
                keys.add(r["key"])
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urls", required=True)
    ap.add_argument("--runs", nargs="+", default=["h3_sv_turbo"])
    ap.add_argument("--nsh", type=int, default=4, help="client processes (frame decoding is CPU-bound)")
    ap.add_argument("--workers", type=int, default=16, help="threads per client")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    li = _leak_items()
    units = [f"{r['source_id']}__{r['request_id']}" for r in C.read_jsonl(C.W_POL / "manifest.jsonl") if not r.get("skip")]
    py = sys.executable
    missing = 0
    for run in args.runs:
        todo = [(run, u) for u in units if (C.W_POL / "generations" / run / u / "generation.json").exists()]
        with ThreadPoolExecutor(16) as ex:
            items = [i for i in ex.map(lambda x: li._safe(li.prod_item, x), todo) if i]
        f = OUT / f"items_{run}.jsonl"
        f.write_text("".join(json.dumps(i) + "\n" for i in items))
        done = [str(p) for p in OUT.glob("leak_*.jsonl")]
        procs = [subprocess.Popen([py, str(REPO / "scripts/audit/leak_vlm.py"), "--items", str(f),
                                   "--out", str(OUT / f"leak_{run}.s{i}.jsonl"), "--urls", args.urls,
                                   "--workers", str(args.workers), "--shard", f"{i}/{args.nsh}", "--done", *done],
                                  stdout=open(C.W_POL / "logs" / f"leak_{run}.s{i}.log", "a"), stderr=subprocess.STDOUT)
                 for i in range(args.nsh)]
        for p in procs:
            p.wait()
        have = scored_keys()
        miss = [i["key"] for i in items if i["key"] not in have]
        missing += len(miss)
        print(json.dumps({"run": run, "attempts": len(todo), "items": len(items), "scored": len(items) - len(miss),
                          "missing": len(miss)}), flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
