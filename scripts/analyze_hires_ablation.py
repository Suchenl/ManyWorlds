#!/usr/bin/env python
"""High- vs low-resolution input ablation: paired on (source, target, route, seed).

Low-resolution records come from the core run (stored 128 px upsampled); high-
resolution records from native 480 px simulator renders. Reports per-route
means, paired deltas (high - low) with bootstrap CIs, and the E2 route delta
under each input resolution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manyworlds.experiments.analysis import METRICS, _bootstrap_mean_ci, _paired_summary, _route_summary, load_score_records

ROW = (*METRICS, "accepted")


def val(r: dict, m: str) -> float | None:
    if m == "accepted":
        return 1.0 if r["accepted"] else 0.0
    v = r.get(m)
    return None if v is None else float(v)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hires-root", required=True)
    p.add_argument("--lowres-root", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    hi = [r for r in load_score_records(a.hires_root) if r.get("action_consistency") is not None]
    lo = [r for r in load_score_records(a.lowres_root)
          if r.get("action_consistency") is not None and r["backbone"] == "h3" and int(r["seed"]) == a.seed]
    key = lambda r: (r["source_action_id"], r["target_id"], r["route"])
    lo_by = {key(r): r for r in lo}
    report: dict = {"n_hires": len(hi), "routes": {}, "e2": {}}
    for route in ("direct", "visual_action"):
        pairs = [(lo_by[key(r)], r) for r in hi if r["route"] == route and key(r) in lo_by]
        rep = {"n_pairs": len(pairs),
               "lowres": _route_summary([x for x, _ in pairs]), "hires": _route_summary([y for _, y in pairs])}
        for m in ROW:
            d = [val(y, m) - val(x, m) for x, y in pairs if val(x, m) is not None and val(y, m) is not None]
            lo_ci, hi_ci = _bootstrap_mean_ci(d)
            rep[f"delta_hires_minus_lowres/{m}"] = sum(d) / len(d) if d else None
            rep[f"delta_hires_minus_lowres/{m}_ci95"] = [lo_ci, hi_ci]
        report["routes"][route] = rep
    report["e2"]["hires"] = _paired_summary(hi)
    report["e2"]["lowres_seed"] = _paired_summary([r for r in lo if key(r)[:2] in {key(h)[:2] for h in hi}])
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    for route, rep in report["routes"].items():
        print(route, rep["n_pairs"], {m: (round(rep["lowres"].get(m if m != "accepted" else "accepted_rate") or 0, 3),
                                          round(rep["hires"].get(m if m != "accepted" else "accepted_rate") or 0, 3),
                                          None if rep[f"delta_hires_minus_lowres/{m}"] is None else round(rep[f"delta_hires_minus_lowres/{m}"], 3))
                                      for m in ROW})
    for k, v in report["e2"].items():
        print("E2", k, v["n_pairs"], round(v["delta_visual_action_minus_direct/accepted_rate"], 3),
              v["delta_visual_action_minus_direct/accepted_rate_ci95"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
