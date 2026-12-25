#!/usr/bin/env python
"""Aggregate scores.json of every run into outputs/multiview/summary_<runs>.md / .json.

Per method and domain: means over its cases, plus paired deltas vs ``indep`` on the same (episode, edit) cases.
RoboCasa ``material`` (white-marble) runs are stale and excluded (the RoboCasa material edit is ``wood``).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.multiview.data import MV_OUT  # noqa: E402

COLS = ["dE", "dE_x", "dEf_x", "dino_x", "dinof_x", "bg_dE", "ncc", "fid", "clean", "pair", "pair_x", "gpu_s"]
DELTAS = ("dE_x", "dEf_x", "dino_x", "fid", "pair")


def _sub(a, b):
    return None if a is None or b is None else a - b


def row(sc: dict) -> dict:
    anchor = sc.get("anchor")
    pv = sc.get("per_view", {})
    others = [v for v in pv if v != anchor] or list(pv)
    pf, ff = sc.get("pair_free") or {}, sc.get("floor_free") or {}
    r = {
        "dE": sc["pair"]["dE"], "dino": sc["pair"]["dino"],
        "dE_x": _sub(sc["pair"]["dE"], sc["floor"]["dE"]),
        "dino_x": _sub(sc["pair"]["dino"], sc["floor"]["dino"]),
        "dEf_x": _sub(pf.get("dE"), ff.get("dE")),
        "dinof_x": _sub(pf.get("dino"), ff.get("dino")),
        "bg_dE": np.mean([pv[v]["bg_dE"] for v in others if pv[v]["bg_dE"] is not None]) if others else None,
        "ncc": np.mean([pv[v]["robot_ncc"] for v in others if pv[v]["robot_ncc"] is not None]) if others else None,
        "gpu_s": sc.get("gpu_seconds"),
    }
    vlm = sc.get("vlm")
    if vlm:
        f = [x for v, x in vlm["fid"].items() if x is not None]
        c = [x for v, x in vlm.get("clean", {}).items() if x is not None]
        p = [x for x in vlm["pair"].values() if x is not None]
        r["fid"] = float(np.mean(f)) if f else None
        r["clean"] = float(np.mean(c)) if c else None
        r["pair"] = float(np.mean(p)) if p else None
        fl = sc.get("vlm_floor") or {}
        pf = [x for x in (fl.get("pair") or {}).values() if x is not None]
        r["pair_x"] = (r["pair"] - float(np.mean(pf))) if (p and pf) else None
    return r


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return (float(np.mean(xs)), len(xs)) if xs else (None, 0)


def fmt(x, n=None):
    if x is None:
        return "–"
    return f"{x:.3f}" if abs(x) < 1 else f"{x:.2f}"


def seed_table(seeded, out) -> list[str]:
    """Cases that have >=2 extra seeds: mean over cases per seed, then mean ± std across seeds."""
    seeds_of = defaultdict(set)
    for m, rows in seeded.items():
        for case, sd in rows:
            seeds_of[(m, case)].add(sd)
    lines = []
    for m in sorted(seeded):
        cases = sorted({c for (mm, c), sds in seeds_of.items() if mm == m and len(sds) >= 3})
        if not cases:
            continue
        seeds = sorted(set.intersection(*(seeds_of[(m, c)] for c in cases)))
        if len(seeds) < 3:
            continue
        per = {c: [mean([seeded[m][(k, sd)].get(c) for k in cases])[0] for sd in seeds] for c in COLS}
        cell = {c: (f"{np.mean(v):.3g} ± {np.std(v, ddof=1):.2g}" if None not in v else "–") for c, v in per.items()}
        out.setdefault("seeds", {})[m] = {"n_cases": len(cases), "seeds": seeds, **per}
        if not lines:
            lines = ["## seeds (mean ± std over seeds of the per-seed case mean)", "",
                     "| method | cases | seeds | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 3)]
        lines.append(f"| {m} | {len(cases)} | {','.join(map(str, seeds))} | " + " | ".join(cell[c] for c in COLS) + " |")
    return lines + [""]


def main(runs: str) -> None:
    root = MV_OUT / runs
    data = defaultdict(dict)                     # method -> case -> row (seed 42 only)
    seeded = defaultdict(dict)                   # method -> (case, seed) -> row
    for f in sorted(root.glob("*/*/scores.json")):
        try:
            sc = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if sc["domain"] == "robocasa" and sc["edit"] == "material":
            continue
        seed = int(f.parent.name.rsplit("__seed", 1)[1])
        case = (sc["episode"], sc["edit"], sc["domain"])
        seeded[sc["method"]][(case, seed)] = row(sc)
        if seed == 42:
            data[sc["method"]][case] = row(sc)
    out = {"runs": runs, "methods": {}}
    lines = [f"# Multi-view summary: {runs}", "",
             "dE/dino: cross-view reprojection error (lower=consistent); *_x = minus source floor; bg_dE: edit "
             "strength on non-anchor views; ncc: robot-edge preservation (non-anchor); fid/clean/pair: VLM p(yes); "
             "Δ columns = paired difference vs indep on the same cases.", ""]
    for dom in ("robocasa", "robotwin", "all", "rh20t"):
        lines += [f"## {dom}", "", "| method | n | " + " | ".join(COLS) + " | " + " | ".join(f"Δ{c}" for c in DELTAS) + " |",
                  "|" + "---|" * (len(COLS) + len(DELTAS) + 2)]
        base = data.get("indep", {})
        for m in sorted(data):
            cases = {k: v for k, v in data[m].items() if (dom == "all" and k[2] != "rh20t") or k[2] == dom}
            if not cases:
                continue
            stats = {c: mean([r.get(c) for r in cases.values()])[0] for c in COLS}
            common = [k for k in cases if k in base]
            d = {}
            for c in DELTAS:
                diffs = [cases[k].get(c) - base[k].get(c) for k in common
                         if cases[k].get(c) is not None and base[k].get(c) is not None]
                d[c] = float(np.mean(diffs)) if diffs else None
            out["methods"].setdefault(m, {})[dom] = {"n": len(cases), **stats, "delta_vs_indep": d, "n_common": len(common)}
            lines.append(f"| {m} | {len(cases)} | " + " | ".join(fmt(stats[c]) for c in COLS) + " | "
                         + " | ".join(fmt(d[c]) for c in DELTAS) + " |")
        lines.append("")
    lines += seed_table(seeded, out)
    (MV_OUT / f"summary_{runs}.md").write_text("\n".join(lines))
    (MV_OUT / f"summary_{runs}.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    for r in (sys.argv[1:] or ["runs_turbo", "runs_s40"]):
        if (MV_OUT / r).exists():
            main(r)
