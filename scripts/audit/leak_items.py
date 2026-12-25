#!/usr/bin/env python3
"""Items for leak_vlm.py (goal-state leakage check), one file per set, in the order to score them:

  dev     the 400 model-audited units (outputs/tmp/v10/dev_table.jsonl; threshold choice)
  fresh1  fresh300 (v10 held-out test; diagnostic only)
  main    nr+pf units accepted by gate v10 (picked attempt, <W>/tmp/gate_v10pre_all.jsonl)
  v3      v3 units accepted by gate v10 (<W>/tmp/gate_v10pre_all_v3.jsonl minus main)
  replay  Sec. 4 reference / eye120 videos and the ablation reference records (keys "bench:<root>|<model>|<unit>")
Production keys are "<run>|<unit>".   python scripts/audit/leak_items.py --out-dir <dir> [--sets dev fresh1 ...]
"""

from __future__ import annotations
import os

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from manyworlds.verify.object_edit import edit_text  # noqa: E402

W = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/prod"))
BENCH = REPO / "outputs/bench"
PILOT = BENCH / "cache/w1/pilot"


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def prod_item(run_unit):
    run, unit = run_unit
    d = W / "generations" / run / unit
    gen = next((d / n for n in ("output_canonical.mp4", "output.mp4") if (d / n).exists()), None)
    g = json.loads((d / "generation.json").read_text())
    sid = unit.split("__")[0]
    s = json.loads((W / "sources" / sid / "source.json").read_text())
    return {"key": f"{run}|{unit}", "src_mp4": str(W / "sources" / sid / "source.mp4"), "gen_mp4": str(gen),
            "task": s.get("task_sentence") or s.get("task") or "",
            "edit": edit_text(g.get("prompt") or "", (g.get("extra") or {}).get("fidelity_question") or "") or "(none)"}


def bench_item(x):
    roots = [BENCH / "generations" / x["root"] / "w1root"] if x["root"] else [PILOT / "scope", PILOT / "bench"]
    for r in roots:
        gp = r / "generations" / x["model"] / x["unit"] / "generation.json"
        if gp.exists():
            g = json.loads(gp.read_text())
            s = json.loads((r / "sources" / g["source_id"] / "source.json").read_text())
            return {"key": f"bench:{x['root']}|{x['model']}|{x['unit']}", "src_mp4": s["video_path"],
                    "gen_mp4": g["output_path"], "task": s.get("task_sentence") or s.get("task") or "",
                    "edit": edit_text(g.get("prompt") or "", (g.get("extra") or {}).get("fidelity_question") or "") or "(none)"}
    return None


def sets():
    dev = [(r["run"], r["unit"]) for r in jl(REPO / "outputs/tmp/v10/dev_table.jsonl")]
    fresh = [(r["run"], r["unit"]) for r in jl(REPO / "outputs/tmp/v10/fresh300/sample.jsonl")]
    main = [(r["run"], r["unit"]) for r in jl(W / "tmp/gate_v10pre_all.jsonl") if r["status"] == "accepted"]
    ms = set(main)
    v3 = [(r["run"], r["unit"]) for r in jl(W / "tmp/gate_v10pre_all_v3.jsonl")
          if r["status"] == "accepted" and (r["run"], r["unit"]) not in ms]
    spec = importlib.util.spec_from_file_location("sec4_v8", REPO / "outputs/tmp/v8_paper_numbers/sec4.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rep = m.units() + jl(REPO / "outputs/tmp/ablations/ref_records.jsonl")
    return {"dev": dev, "fresh1": fresh, "main": main, "v3": v3, "replay": rep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev", "fresh1", "main", "v3", "replay"])
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    S, seen = sets(), set()
    for name in a.sets:
        xs = S[name]
        fn = bench_item if name == "replay" else prod_item
        with ThreadPoolExecutor(a.workers) as ex:
            its = list(ex.map(lambda x: _safe(fn, x), xs))
        its = [i for i in its if i and i["key"] not in seen]
        seen.update(i["key"] for i in its)
        (od / f"items_{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in its))
        print(name, len(xs), "->", len(its), "new items", flush=True)
    return 0


def _safe(fn, x):
    try:
        return fn(x)
    except Exception as e:  # noqa: BLE001
        print("skip", x if isinstance(x, tuple) else x.get("unit"), type(e).__name__, e, file=sys.stderr)
        return None


if __name__ == "__main__":
    raise SystemExit(main())
