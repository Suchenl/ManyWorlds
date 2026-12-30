"""Generation subsets shared by every run (configs/bench/gen_subsets.json).

dense_core      1 strength per edit family per dense source, Latin square over strength x (task, camera):
                280 sources x 5 families = 1400 units, the SAME list for every capped run and contained in H3's.
strength_curve  all 15 requests on a fixed 20% of dense sources, stratified by (task, camera).
Schedule: run_phases maps each run to (phase, groups) pairs in one phase space shared by all runs, so runs
on the same servers interleave by phase (H3: dense_core sv > dense_core act > RoboTwin broad sv > dense_core
svref > other broad sv > strength_curve + dense_rest). Order key (phase, group, sha1(source_id__request_id)),
identical for every model, so finished prefixes are common sets. Groups not listed for a run are not run.

    python -m manyworlds.bench.models.gen_subsets --write     # build once; refuses to overwrite a different list
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from manyworlds.bench.paths import BENCH_OUT, REPO

GEN_SUBSETS = REPO / "configs" / "bench" / "gen_subsets.json"
FAMILIES = ["scene", "lighting", "material", "clutter", "robot_appearance"]
STRENGTHS = ["mild", "moderate", "strong"]
CURVE_FRACTION = 0.2
BROAD_PRIORITY = [("robotwin_articulated", {"domain": "robotwin", "source_set": "w4_articulated"}),
                  ("robotwin", {"domain": "robotwin", "source_set": "w4_core"}), ("droid", {"domain": "droid"}),
                  ("w4b_extra", {"source_set": "w4b_extra"}), ("robomind2", {"domain": "robomind2"})]
GROUPS = ["dense_core", "real_core", "strength_curve", "dense_rest"] + [f"broad:{n}" for n, _ in BROAD_PRIORITY]
REAL_CORE_RUNS = ("h3_sv", "vace_sv", "cosmos_transfer_sv", "robotransfer_sv_system")
REAL_CORE_PHASE = 0.5      # right after the run's sv dense_core (p0), before H3 act core (p1) / strength_curve (p1)
BROAD_RT = ["broad:robotwin_articulated", "broad:robotwin"]
BROAD_REST = ["broad:droid", "broad:w4b_extra", "broad:robomind2"]
SV = [(0, ["dense_core"]), (1, ["strength_curve"]), (2, BROAD_RT), (4, BROAD_REST)]
SVREF = [(3, ["dense_core"])]
CAPPED = [(0, ["dense_core"]), (1, ["strength_curve"])]
RUN_PHASES = {
    "h3_sv": [(0, ["dense_core"]), (2, BROAD_RT), (4, BROAD_REST), (5, ["strength_curve", "dense_rest"])],
    "h3_act": [(1, ["dense_core"]), (5, ["strength_curve", "dense_rest"]), (6, BROAD_RT + BROAD_REST)],
    "h3_svref": SVREF,
    "vace_sv": [(0, ["dense_core"]), (1, ["strength_curve"]), (4, BROAD_RT + BROAD_REST)],   # svref core (p3) first
    "vace_svref": SVREF,
    "cosmos_transfer_sv": SV, "cosmos_transfer_svref": SVREF, "cosmos_transfer_sv_vis": CAPPED,
    "robotransfer_sv_system": SV, "robotransfer_sv": SV, "robotransfer_svref": SVREF,
    "animate2_act": [(0, ["dense_core"])],
    "anchordream_act": CAPPED, "cosmos_predict2_base_act": CAPPED,
    # appendix cross-embodiment negative; units restricted by the run's subset {"list": "p25_negative"}
    "cosmos_predict25_action_act": [(0, ["dense_core"])], "cosmos_predict25_base_act": [(0, ["dense_core"])],
}
for _r in REAL_CORE_RUNS:
    RUN_PHASES[_r] = sorted(RUN_PHASES[_r] + [(REAL_CORE_PHASE, ["real_core"])], key=lambda x: x[0])


def _rebalance(pick, cand, loc, glob, fam_n, cells) -> None:
    """Greedy can leave a stratum cell 2 above another when sources only offer their existing cells; shift
    sources along the shortest chain of existing-candidate moves from a fullest cell to a cell >= 2 below it."""
    while True:
        lo, hi = min(loc[c] for c in cells), max(loc[c] for c in cells)
        if hi - lo <= 1:
            return
        start = [c for c in cells if loc[c] == hi]
        prev: dict[str, tuple[str, str] | None] = {c: None for c in start}
        frontier, end = list(start), None
        while frontier and end is None:
            nxt = []
            for a in frontier:
                for s in sorted(x for x in pick if pick[x] == a):
                    for b in cand[s]:
                        if b not in prev:
                            prev[b] = (a, s)
                            if loc[b] <= hi - 2:
                                end = b
                                break
                            nxt.append(b)
                    if end:
                        break
                if end:
                    break
            frontier = nxt
        if end is None:
            return
        b = end
        while prev[b] is not None:
            a, s = prev[b]
            pick[s] = b
            for d, c in ((1, b), (-1, a)):
                loc[c] += d
                glob[c] += d
                fam_n[c.rsplit("_", 1)[0]] += d
            b = a


def real_core(assignments: list[dict[str, Any]], sources_root: Path) -> dict[str, Any]:
    """One edit per pseudo-GT-scoreable real source (pseudo_gt set, no preservation_exclude), 15 family x strength
    cells balanced inside each (domain, embodiment) stratum and overall.

    Sources are taken stratum by stratum (strata sorted, sources by sha1("real:"+id)); each picks, among its
    existing assignment requests, the cell with the fewest uses in its stratum, then overall, then in its family
    (tie: sha1). A source without assignments would get the same rule over all 15 cells (new assignment row).
    """
    per: dict[str, list[str]] = defaultdict(list)
    tier: dict[str, dict[str, Any]] = {}
    for a in assignments:
        per[a["source_id"]].append(a["request_id"])
        tier[a["source_id"]] = a
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    excluded = []
    for s in sorted(per):
        m = json.loads((sources_root / s / "source.json").read_text(encoding="utf-8"))
        ex = m.get("extra") or {}
        if not ex.get("pseudo_gt"):
            continue
        if ex.get("preservation_exclude"):
            excluded.append(s)
            continue
        strata[(m["domain"], str(m.get("embodiment")))].append(s)
    cells = [f"{f}_{st}" for f in FAMILIES for st in STRENGTHS]
    glob, fam_n = defaultdict(int), defaultdict(int)
    units, new_rows, by_stratum = [], [], {}
    for k in sorted(strata):
        loc: dict[str, int] = defaultdict(int)
        pick: dict[str, str] = {}
        cand = {s: sorted(set(per[s])) or cells for s in strata[k]}
        for s in sorted(strata[k], key=lambda s: sha1("real:" + s)):
            pick[s] = min(cand[s], key=lambda c: (loc[c], glob[c], fam_n[c.rsplit("_", 1)[0]], sha1(f"{s}__{c}")))
            loc[pick[s]] += 1
            glob[pick[s]] += 1
            fam_n[pick[s].rsplit("_", 1)[0]] += 1
        _rebalance(pick, cand, loc, glob, fam_n, cells)
        for s in sorted(strata[k]):
            units.append(unit_key(s, pick[s]))
            if not per[s]:
                new_rows.append({"source_id": s, "request_id": pick[s],
                                 **{x: tier[s][x] for x in ("tier", "domain", "source_set")}})
        by_stratum["/".join(k)] = dict(sorted(loc.items()))
    return {"n": len(units), "n_excluded": len(excluded), "excluded": excluded,
            "definition": real_core.__doc__.strip().split("\n")[0], "cells": dict(sorted(glob.items())),
            "strata": by_stratum, "new_assignment_rows": new_rows, "units": sorted(units)}
P25_CAMERAS = ("left", "right")
P25_PER_CELL = 20          # 5 families x 3 strengths x 20 = 300 units, half per camera


def p25_negative(core: list[str], sources_root: Path, eff_dir: Path) -> dict[str, Any]:
    """Balanced 300-unit dense_core subset for the Predict2.5 pair: left/right cameras, edited first frame present.

    Per (family, strength) cell and camera, round-robin over tasks (each task's units in sha1("p25:"+unit)
    order) until P25_PER_CELL / 2 units are taken.
    """
    cells: dict[tuple[str, str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for u in core:
        sid, rid = u.split("__")
        cam = sid.rsplit("-", 1)[1]
        if cam not in P25_CAMERAS or not (eff_dir / f"{u}.png").exists():
            continue
        fam, st = rid.rsplit("_", 1)
        task = json.loads((sources_root / sid / "source.json").read_text(encoding="utf-8"))["task"]
        cells[(fam, st, cam)][task].append(u)
    units, short = [], {}
    for fam in FAMILIES:
        for st in STRENGTHS:
            for cam in P25_CAMERAS:
                by_task = {t: sorted(v, key=lambda u: sha1("p25:" + u)) for t, v in cells[(fam, st, cam)].items()}
                need, take = P25_PER_CELL // len(P25_CAMERAS), []
                while len(take) < need and any(by_task.values()):
                    for t in sorted(by_task):
                        if by_task[t] and len(take) < need:
                            take.append(by_task[t].pop(0))
                if len(take) < need:
                    short[f"{fam}_{st}_{cam}"] = len(take)
                units += take
    if short:
        raise SystemExit(f"p25_negative: cells short of {P25_PER_CELL // len(P25_CAMERAS)} units: {short}")
    return {"n": len(units), "cameras": list(P25_CAMERAS), "per_cell": P25_PER_CELL,
            "definition": p25_negative.__doc__.strip().split("\n")[0], "units": sorted(units)}


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def unit_key(source_id: str, request_id: str) -> str:
    return f"{source_id}__{request_id}"


def build(assignments: list[dict[str, Any]], sources_root: Path) -> dict[str, Any]:
    dense_ids = sorted({a["source_id"] for a in assignments if a["tier"] == "dense"})
    meta = {s: json.loads((sources_root / s / "source.json").read_text(encoding="utf-8")) for s in dense_ids}
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for s in dense_ids:
        strata[(meta[s]["task"], meta[s]["camera"])].append(s)
    for k in strata:
        strata[k].sort(key=sha1)

    core, g = [], 0
    for k in sorted(strata):
        for s in strata[k]:           # consecutive g inside a stratum -> each family's strengths balanced to +-1
            core += [unit_key(s, f"{fam}_{STRENGTHS[(g + f) % 3]}") for f, fam in enumerate(FAMILIES)]
            g += 1

    n_curve = round(CURVE_FRACTION * len(dense_ids))
    quota = {k: CURVE_FRACTION * len(v) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), k))[: n_curve - sum(take.values())]:
        take[k] += 1                  # largest remainder
    curve_src = sorted(s for k, v in strata.items() for s in sorted(v, key=lambda s: sha1("curve:" + s))[: take[k]])
    curve = [unit_key(s, f"{fam}_{st}") for s in curve_src for fam in FAMILIES for st in STRENGTHS]

    have = {unit_key(a["source_id"], a["request_id"]) for a in assignments}
    missing = [u for u in core + curve if u not in have]
    if missing:
        raise SystemExit(f"{len(missing)} subset units not in assignments, e.g. {missing[:3]}")
    return {
        "version": "gen_subsets_v1",
        "definition": __doc__.split("\n\n")[0].strip(),
        "families": FAMILIES, "strengths": STRENGTHS,
        "strata": "(task, camera) of the dense RoboCasa sources; strength index = (g + family_index) % 3, g = running "
                  "source index over strata sorted by key, sources sorted by sha1(source_id) inside a stratum",
        "dense_core": {"n": len(core), "units": sorted(core)},
        "strength_curve": {"fraction": CURVE_FRACTION, "n_sources": len(curve_src), "sources": curve_src,
                           "n_units": len(curve), "note": "all 15 requests; overlaps dense_core on 1 unit per family",
                           "units": sorted(curve)},
        "capped_dense_units_per_run": len(set(core) | set(curve)),
        "broad_priority": [{"name": n, "match": m} for n, m in BROAD_PRIORITY],
        "order": "(phase, group, sha1(source_id__request_id)) ascending; phases shared across runs, group order "
                 + " > ".join(GROUPS) + "; identical for every model",
        "run_phases": {r: [[p, g] for p, g in ph] for r, ph in RUN_PHASES.items()},
    }


class Subsets:
    def __init__(self, path: str | Path | None = None):
        self.data = json.loads(Path(path or GEN_SUBSETS).read_text(encoding="utf-8"))
        self.core = set(self.data["dense_core"]["units"])
        self.curve = set(self.data["strength_curve"]["units"]) - self.core
        self.broad = [(b["name"], b["match"]) for b in self.data["broad_priority"]]
        self.real = set(self.data.get("real_core", {}).get("units", []))
        self.groups = GROUPS[:4] + [f"broad:{n}" for n, _ in self.broad]

    def group(self, a: dict[str, Any], run: str | None = None) -> str | None:
        """Unit group; real_core units stay in their broad group for runs that do not schedule real_core."""
        key = unit_key(a["source_id"], a["request_id"])
        if a["tier"] == "dense":
            return "dense_core" if key in self.core else "strength_curve" if key in self.curve else "dense_rest"
        if key in self.real and (run is None or "real_core" in self.phases(run)):
            return "real_core"
        for name, match in self.broad:
            if all(str(a.get(k)) == str(v) for k, v in match.items()):
                return f"broad:{name}"
        return None

    def phases(self, run: str) -> dict[str, int]:
        """group -> phase for this run; unlisted runs get the capped dense schedule."""
        return {g: p for p, gs in self.data["run_phases"].get(run, CAPPED) for g in gs}

    def rank(self, a: dict[str, Any], run: str | None = None) -> tuple[float, int, str] | None:
        """(phase, group, sha1) order key; None if the unit is not scheduled for the run."""
        g = self.group(a, run)
        if g is None:
            return None
        phase = 0 if run is None else self.phases(run).get(g)
        if phase is None:
            return None
        return phase, self.groups.index(g), sha1(unit_key(a["source_id"], a["request_id"]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assignments", default=str(BENCH_OUT / "assignments_all.jsonl"))
    p.add_argument("--sources-root", default=str(BENCH_OUT / "sources"))
    p.add_argument("--out", default=str(GEN_SUBSETS))
    p.add_argument("--write", action="store_true")
    p.add_argument("--add-p25", action="store_true",
                   help="add the frozen p25_negative list and run_phases to the existing file (refuses to change it)")
    p.add_argument("--add-real", action="store_true",
                   help="add the frozen real_core list and run_phases to the existing file (refuses to change it)")
    args = p.parse_args()
    if args.add_real:
        out = Path(args.out)
        data = json.loads(out.read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in open(args.assignments, encoding="utf-8") if l.strip()]
        rc = real_core(rows, Path(args.sources_root))
        if "real_core" in data and data["real_core"]["units"] != rc["units"]:
            raise SystemExit("real_core already written with a different unit list; paired comparisons depend on it")
        if rc["new_assignment_rows"]:
            raise SystemExit(f"{len(rc['new_assignment_rows'])} real sources lack assignments; append them first")
        data["real_core"] = rc
        data["run_phases"] = {r: [[ph, g] for ph, g in phs] for r, phs in RUN_PHASES.items()}
        data["order"] = ("(phase, group, sha1(source_id__request_id)) ascending; phases shared across runs, group order "
                         + " > ".join(GROUPS) + "; identical for every model")
        if args.write:
            out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: rc[k] for k in ("n", "n_excluded", "cells")}))
        return 0
    if args.add_p25:
        out = Path(args.out)
        data = json.loads(out.read_text(encoding="utf-8"))
        p25 = p25_negative(data["dense_core"]["units"], Path(args.sources_root),
                           BENCH_OUT / "generations" / "_shared" / "edited_first_frame")
        if "p25_negative" in data and data["p25_negative"]["units"] != p25["units"]:
            p25 = data["p25_negative"]     # frozen once written; later edited frames do not change it
        data["p25_negative"] = p25
        data["run_phases"] = {r: [[ph, g] for ph, g in phs] for r, phs in RUN_PHASES.items()}
        if args.write:
            out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"p25_negative": p25["n"]}))
        return 0
    rows = [json.loads(l) for l in open(args.assignments, encoding="utf-8") if l.strip()]
    data = build(rows, Path(args.sources_root))
    out = Path(args.out)
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if (old["dense_core"]["units"] != data["dense_core"]["units"]
                or old["strength_curve"].get("units", data["strength_curve"]["units"]) != data["strength_curve"]["units"]):
            raise SystemExit(f"{out} exists with a different unit list; paired comparisons depend on it, not overwriting")
    if args.write:
        out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: data[k] for k in ("capped_dense_units_per_run",)} | {
        "dense_core": data["dense_core"]["n"], "curve_sources": data["strength_curve"]["n_sources"],
        "curve_units": data["strength_curve"]["n_units"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
