#!/usr/bin/env python3
"""Choose the render episodes of the render arms for each task (mw_policy_common.ARMS), all at the same K:

  pools (policy workspace gate files: gate_v8.jsonl = round 0, gate_v8_s1.jsonl = after the retry round)
    released    units whose final verdict is ``accepted``, at the attempt the gate picked
    first       the first attempt (h3_sv_turbo) of every generated unit, whatever its verdict
    rejected    every attempt with verdict ``rejected``: round-0 attempts rejected by gate_v8.jsonl plus retry attempts
                that are still rejected in gate_v8_s1.jsonl
  K   = min(K_EXTRA, #released) (aug / dr were trained with K_EXTRA before the renders existed)
  mwv = K uniformly from released; mwu = K uniformly from first; mwr = K_r = min(K, #rejected) from rejected;
  if K_r < K: mwvr / mwur = mwv / mwu subsampled to K_r (the mwr comparison is run at K_r)
  mwk1 / mwk3 / mwk6 (renders-per-demo scaling): up to k released renders of every demo, nested

    python scripts/policy/select_renders.py [--plan <W_POL>/plan_v2.json] [--seed 0] [--tag v8]

Writes <W_POL>/arms/<task>/renders_<arm>.<tag>.json (list of {unit, run, dir, source_id, status}) and
<W_POL>/arms/select_summary.<tag>.json.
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


def gen_dir(run: str, unit: str) -> Path | None:
    d = C.W_POL / "generations" / run / unit
    ok = (d / "generation.json").exists() and ((d / "output_canonical.mp4").exists() or (d / "output.mp4").exists())
    return d if ok else None


def gate_map(p: Path) -> dict[str, dict]:
    return {r["unit"]: r for r in C.read_jsonl(p)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(C.PLAN))
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v8")
    ap.add_argument("--k", type=int, default=C.K_EXTRA, help="target K (aug / dr extra episodes)")
    ap.add_argument("--gate0", default=str(C.W_POL / "gate_v8.jsonl"), help="round-0 gate file (pick_attempts)")
    ap.add_argument("--gate1", default=str(C.W_POL / "gate_v8_s1.jsonl"),
                    help="gate file after the retry round; a missing file means no retry round")
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    tasks = args.tasks or plan["tasks"]
    g0 = gate_map(Path(args.gate0))
    g1 = gate_map(Path(args.gate1)) if Path(args.gate1).exists() else {}
    man = [r for r in C.read_jsonl(C.W_POL / "manifest.jsonl") if not r.get("skip")]
    summary = {}
    for t in tasks:
        sids = {r["source_id"] for r in plan["rows"] if r["task"] == t}
        units = sorted(f"{r['source_id']}__{r['request_id']}" for r in man if r["source_id"] in sids)
        released, first, rejected = [], [], []
        for u in units:
            sid = u.split("__")[0]
            r0, rf = g0.get(u), g1.get(u) or g0.get(u)
            d0 = gen_dir(FIRST_RUN, u)
            if d0 is not None:
                first.append({"unit": u, "run": FIRST_RUN, "dir": str(d0), "source_id": sid,
                              "status": r0["status"] if r0 else "no_gate_record"})
                if r0 and r0["status"] == "rejected":
                    rejected.append({**first[-1], "attempt": 0})
            if rf and rf["status"] == "accepted" and gen_dir(rf["run"], u) is not None:
                released.append({"unit": u, "run": rf["run"], "dir": str(gen_dir(rf["run"], u)), "source_id": sid,
                                 "status": "accepted", "attempt": rf.get("attempt"), "family": rf.get("family"),
                                 "variant": rf.get("variant")})
            if rf and rf["status"] == "rejected" and rf.get("attempt", 0) > 0 and gen_dir(rf["run"], u) is not None:
                rejected.append({"unit": u, "run": rf["run"], "dir": str(gen_dir(rf["run"], u)), "source_id": sid,
                                 "status": "rejected", "attempt": rf["attempt"]})
        rng = random.Random(f"{args.seed}:{t}")
        K = min(args.k, len(released))
        Kr = min(K, len(rejected))
        arms = {"mwv": rng.sample(released, K), "mwu": rng.sample(first, min(K, len(first))),
                "mwr": rng.sample(rejected, Kr)}
        if Kr < K:
            arms["mwvr"] = rng.sample(arms["mwv"], Kr)
            arms["mwur"] = rng.sample(arms["mwu"], min(Kr, len(arms["mwu"])))
        # renders-per-demo scaling (mwk<k>): the first k of a fixed per-demo shuffle of its released renders, so
        # mwk1 within mwk3 within mwk6; demos with fewer released renders contribute all they have
        per_demo = collections.defaultdict(list)
        for x in released:
            per_demo[x["source_id"]].append(x)
        for sid in sorted(per_demo):
            random.Random(f"{args.seed}:{sid}:scale").shuffle(per_demo[sid])
        for k in C.SCALE_K:
            arms[f"mwk{k}"] = [x for sid in sorted(per_demo) for x in per_demo[sid][:k]]
        od = C.W_POL / "arms" / t
        od.mkdir(parents=True, exist_ok=True)
        for name, lst in arms.items():
            p = od / f"renders_{name}.{args.tag}.json"
            if p.exists():
                raise SystemExit(f"{p} exists; pass a new --tag")
            p.write_text(json.dumps(lst, indent=1))
        summary[t] = {"demos": len(sids), "units": len(units), "first_attempts": len(first),
                      "released": len(released), "released_after_retry": sum(x["attempt"] != 0 for x in released),
                      "rejected_attempts": len(rejected), "K_target": args.k, "K": K, "K_r": Kr,
                      "K_shortfall": args.k - K, **{f"n_{a}": len(v) for a, v in arms.items()},
                      "mwu_status": dict(collections.Counter(x["status"] for x in arms["mwu"])),
                      "mwv_demos_covered": len({x["source_id"] for x in arms["mwv"]}),
                      "mwv_family": dict(collections.Counter(x["family"] for x in arms["mwv"]))}
        print(t, json.dumps(summary[t]))
    (C.W_POL / "arms" / f"select_summary.{args.tag}.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
