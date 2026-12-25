#!/usr/bin/env python3
"""E4 pre-registered Unfiltered-arm selection (docs/e4_preregistration.md).

Both E4 arms draw from the SAME pre-generated candidate pool: the FIRST attempt
(h3_sv_turbo, attempt=0) of every manifest unit. The QC-Passed arm is exactly the
historical mwv_v11 selection (every gate-v11-accepted first attempt, verified in the
preregistration), so only the Unfiltered arm is selected here:

  for every source demo s:  n_s = #(gate-v11-accepted first attempts of s)   [frozen QC yield]
                            sample exactly n_s of s's first attempts uniformly,
                            regardless of the gate verdict (seeded, deterministic).

    python scripts/policy/select_e4_unfiltered.py [--tag e4] [--seed-tag e4]

Writes <W_POL>/arms/<task>/renders_mwu.<tag>.json (same schema as select_renders.py) and
<W_POL>/arms/select_summary.<tag>.json with per-source counts, arm composition and the
QC/Unfiltered overlap. Refuses to overwrite an existing selection file.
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

FIRST_RUN = "h3_sv_turbo"
QC_TAG = "v11"          # the frozen QC-Passed selection (renders_mwv.v11.json)
QC_ARM = "mwv"


def gen_dir(run: str, unit: str) -> Path | None:
    """Same first-attempt validity check as select_renders.py."""
    d = C.W_POL / "generations" / run / unit
    ok = (d / "generation.json").exists() and ((d / "output_canonical.mp4").exists() or (d / "output.mp4").exists())
    return d if ok else None


def gate_map(p: Path) -> dict[str, dict]:
    return {r["unit"]: r for r in C.read_jsonl(p)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--tag", default="e4")
    ap.add_argument("--plan", default=str(C.PLAN))
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    tasks = args.tasks or plan["tasks"]
    gate = gate_map(C.W_POL / "gate_v11.jsonl")
    man = [r for r in C.read_jsonl(C.W_POL / "manifest.jsonl") if not r.get("skip")]
    summary = {}
    for t in tasks:
        sids = sorted({r["source_id"] for r in plan["rows"] if r["task"] == t})
        qc = json.loads((C.W_POL / "arms" / t / f"renders_{QC_ARM}.{QC_TAG}.json").read_text())
        for x in qc:   # hard preregistration checks: QC arm must be accepted FIRST attempts only
            if x.get("status") != "accepted" or x.get("run") != FIRST_RUN or x.get("attempt") not in (0, None):
                raise SystemExit(f"QC selection {t} has non-first-attempt entry: {x['unit']}")
        n_s = collections.Counter(x["source_id"] for x in qc)
        # first-attempt pool per source (same validity rule as select_renders.py `first`)
        pool: dict[str, list] = collections.defaultdict(list)
        for r in man:
            u = f"{r['source_id']}__{r['request_id']}"
            if r["source_id"] not in set(sids):
                continue
            d0 = gen_dir(FIRST_RUN, u)
            if d0 is not None:
                g = gate.get(u)
                pool[r["source_id"]].append({"unit": u, "run": FIRST_RUN, "dir": str(d0),
                                             "source_id": r["source_id"],
                                             "status": g["status"] if g else "no_gate_record",
                                             "family": r.get("family"), "variant": r.get("variant")})
        sel, shortfall = [], {}
        for sid in sids:
            cands = sorted(pool[sid], key=lambda x: x["unit"])
            k = n_s.get(sid, 0)
            if k > len(cands):
                shortfall[sid] = (k, len(cands))
                k = len(cands)
            if k:
                sel.extend(random.Random(f"{args.tag}:{t}:{sid}").sample(cands, k))
        od = C.W_POL / "arms" / t
        out = od / f"renders_mwu.{args.tag}.json"
        if out.exists():
            raise SystemExit(f"{out} exists; pass a new --tag")
        out.write_text(json.dumps(sel, indent=1))
        qc_units = {x["unit"] for x in qc}
        sel_units = {x["unit"] for x in sel}
        summary[t] = {"pool_first_attempts": sum(len(v) for v in pool.values()),
                      "n_mwv_e4_qc": len(qc), "n_mwu_e4": len(sel),
                      "sources": len(sids),
                      "sources_with_quota": sum(1 for s in sids if n_s.get(s, 0) > 0),
                      "shortfall": shortfall,
                      "overlap_units": len(qc_units & sel_units),
                      "mwu_status": dict(collections.Counter(x["status"] for x in sel)),
                      "mwu_family": dict(collections.Counter(x.get("family") for x in sel)),
                      "mwv_family": dict(collections.Counter(x.get("family") for x in qc)),
                      "max_per_source": max((n_s.get(s, 0) for s in sids), default=0)}
        print(t, json.dumps(summary[t]))
    sp = C.W_POL / "arms" / f"select_summary.{args.tag}.json"
    if sp.exists():
        raise SystemExit(f"{sp} exists; pass a new --tag")
    sp.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())