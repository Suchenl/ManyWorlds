#!/usr/bin/env python3
"""Score files carrying the gate v10 keys for the policy workspace, so that
``pick_attempts.py --rule v10 --extra-score-dir <W_POL>/scores_v10`` sees them (gate.DEFAULT_V9/DEFAULT_V10 read the
keys from the score file first; their default jsonl / metrics_v9 dirs only cover the production workspace):

  p_arm          <W_POL>/ghost/ghost_vlm_rt.jsonl (outputs/tmp/ghost/ghost_vlm.py, Qwen3.8-27B no-think, as prod)
  v9_*           <W_POL>/metrics_v9/rt/<run>/<unit>/gen.json "metrics" (scripts/metrics_v9_score.py)
  robot_dr       renders with 8 <= luma < 15 only: outputs/tmp/gatev9/exposure.py features, cached in
                 <W_POL>/exposure/feats_rt.jsonl
A unit without a ghost record / gen.json / needed robot_dr gets no such key (the gate reports it as pending, as in
production).

    python scripts/policy/merge_v10_scores.py [--run h3_sv_turbo] [--workers 8]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = C.W_POL


def _exposure():
    spec = importlib.util.spec_from_file_location("exposure_v9", REPO / "outputs/tmp/gatev9/exposure.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.W = W
    return m


def _robot_dr(item: dict) -> dict:
    rec, _ = _exposure().one(item)
    return {"run": item["run"], "unit": item["unit"], "robot_dr": rec.get("robot_dr"), "error": rec.get("error")}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="h3_sv_turbo")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    scores = sorted((W / "scores" / args.run).glob("*.json"))
    ghost = {}
    gf = W / "ghost" / "ghost_vlm_rt.jsonl"
    for r in C.read_jsonl(gf) if gf.exists() else []:
        if finite(r.get("p_arm")) and r.get("run") == args.run:
            ghost[r["unit"]] = r["p_arm"]
    ef = W / "exposure" / "feats_rt.jsonl"
    expo = {r["unit"]: r["robot_dr"] for r in (C.read_jsonl(ef) if ef.exists() else [])
            if r.get("run") == args.run and finite(r.get("robot_dr"))}
    recs = {p.stem: json.loads(p.read_text()) for p in scores}
    todo = [{"run": args.run, "unit": u, "family": u.split("__")[1].split("_")[0]} for u, r in recs.items()
            if finite((r.get("metrics") or {}).get("luma")) and 8 <= r["metrics"]["luma"] < 15 and u not in expo]
    if todo:
        ef.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as ex, open(ef, "a") as f:
            for r in ex.map(_robot_dr, todo):
                f.write(json.dumps(r) + "\n")
                if finite(r.get("robot_dr")):
                    expo[r["unit"]] = r["robot_dr"]
    out = W / "scores_v10" / args.run
    out.mkdir(parents=True, exist_ok=True)
    n = {"units": 0, "p_arm": 0, "v9": 0, "robot_dr": 0}
    for u, rec in recs.items():
        m = dict(rec.get("metrics") or {})
        if u in ghost:
            m["p_arm"] = ghost[u]
            n["p_arm"] += 1
        gj = W / "metrics_v9" / "rt" / args.run / u / "gen.json"
        if gj.exists():
            # a non-finite v9 key stays as None: the gate skips that key (it does not leave the unit pending)
            v9 = {k: (v if finite(v) else None) for k, v in (json.loads(gj.read_text()).get("metrics") or {}).items()
                  if k.startswith("v9_")}
            m.update(v9)
            n["v9"] += bool(v9)
        if u in expo:
            m["robot_dr"] = expo[u]
            n["robot_dr"] += 1
        (out / f"{u}.json").write_text(json.dumps({**rec, "metrics": m}))
        n["units"] += 1
    print(json.dumps({**n, "robot_dr_computed_now": len(todo)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
