#!/usr/bin/env python3
"""Choose the render episodes of the compositional arm mwc for each task, at the K of mwv:

  pool  units of the compositional workspace W_COMBO (manifest.jsonl, RQ.COMBOS over the policy demos) whose gate v11
        verdict (W_COMBO/gate_v11.jsonl, pick_attempts.py --rule v11 over the first pass and the retries) is accepted
  K     the task's mwv K (W_POL/arms/select_summary.<tag>.json); fewer released renders -> all of them (K_shortfall)

    python scripts/policy/select_combo.py [--tag v11] [--seed 0]

Writes W_POL/arms/<task>/renders_mwc.<tag>.json (same records as select_renders.py) and
W_POL/arms/select_summary_mwc.<tag>.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v11")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", default=str(C.W_COMBO / "gate_v11.jsonl"))
    args = ap.parse_args()
    ks = json.loads((C.W_POL / "arms" / f"select_summary.{args.tag}.json").read_text())
    gate = {r["unit"]: r for r in C.read_jsonl(Path(args.gate))}
    man = [r for r in C.read_jsonl(C.W_COMBO / "manifest.jsonl") if not r.get("skip")]
    summary = {}
    for t, s in ks.items():
        units = [f"{r['source_id']}__{r['request_id']}" for r in man if C.parse_source(r["source_id"])["task"] == t]
        if not units:
            continue
        released = []
        for u in sorted(units):
            g = gate.get(u)
            d = C.W_COMBO / "generations" / g["run"] / u if g else None
            if g and g["status"] == "accepted" and (d / "generation.json").exists():
                released.append({"unit": u, "run": g["run"], "dir": str(d), "source_id": u.split("__")[0],
                                 "status": "accepted", "attempt": g.get("attempt"), "family": g.get("family"),
                                 "variant": g.get("variant")})
        K = min(s["K"], len(released))
        arm = random.Random(f"{args.seed}:{t}:mwc").sample(released, K)
        p = C.W_POL / "arms" / t / f"renders_mwc.{args.tag}.json"
        if p.exists():
            raise SystemExit(f"{p} exists; pass a new --tag")
        p.write_text(json.dumps(arm, indent=1))
        summary[t] = {"units": len(units), "gated": sum(u in gate for u in units), "released": len(released),
                      "K_mwv": s["K"], "K": K, "K_shortfall": s["K"] - K,
                      "demos_covered": len({x["source_id"] for x in arm}),
                      "family": dict(collections.Counter(x["family"] for x in arm))}
        print(t, json.dumps(summary[t]))
    (C.W_POL / "arms" / f"select_summary_mwc.{args.tag}.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
