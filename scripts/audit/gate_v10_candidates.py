#!/usr/bin/env python3
"""Gate v10 candidate changes on the DEVELOPMENT set (the 400 audited units of outputs/tmp/model_audit400) and their
production release cost over the 30,914 main (nr+pf) units, re-derived from stored scores.

The candidate list (CANDS) and grids were registered before any tradeoff number was computed
(outputs/tmp/v10/CANDIDATES.md). Base = gate v9 (6203b08); every candidate only adds reject conditions to a base
accept. Per candidate: weighted FA = P(unusable | accept), FRr = P(usable | reject), retention = P(accept | usable)
under Opus 5.5 (400), GPT-5.6 (150 subset, weight_j2), Opus on that subset and the both-agree consensus; production
released / units; known-answer replay rejection (EE offset, time warp, object negatives; edited positives passed)
from outputs/tmp/ablations/ref_records.jsonl + the ghost bench p_arm. Threshold grids are chosen by leave-one-
collection-out CV (objective: weighted Opus false accepts + 0.5 x weighted usable rejects).

Production frame: <W>/tmp/gate_v9_all.jsonl (final v9 pick per unit) joined with outputs/tmp/coverage/scan_v8r.jsonl
scores of the same attempt; p_arm for every source from the ghost_vlm jsonl files (gate.DEFAULT_V9). The picked
attempt is held fixed (a later attempt that would pass v10 is not searched; pick_attempts --rule v10 does that).
A unit whose candidate key is missing is not released (pending), as in v9.

    python scripts/audit/gate_v10_candidates.py [--dev outputs/tmp/v10/dev_table.jsonl] [--out outputs/tmp/v10]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
GHOST = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/ghost_fix"))
GHOST_FILES = [GHOST / f"ghost_vlm_{n}.jsonl" for n in ("released", "v9", "gf", "hidmulti")]
_spec = importlib.util.spec_from_file_location("aa", Path(__file__).resolve().parent / "analyze_audit.py")
AA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AA)

# ---- pre-registered candidates: name -> list of (check, param)
CANDS = {
    "v9 (base)": [],
    "A1 no rescue": [("norescue", None)],
    "A2 rescue v8-only": [("rescue_v8", None)],
    "B1 obj<=0.20": [("obj", 0.20)],
    "B2 obj<=0.10": [("obj", 0.10)],
    "B3 obj GT missing -> reject": [("objgt", None)],
    "C1 material ghost-all 0.2": [("ghost_mat", 0.2)],
    "C2 material bg<=0.043": [("bg_mat", 0.043)],
    "D1 ghost-all 0.2": [("ghost", 0.2)],
    "D2 ghost-all 0.5": [("ghost", 0.5)],
    "E1 A1+D1": [("norescue", None), ("ghost", 0.2)],
    "E2 A1+D2": [("norescue", None), ("ghost", 0.5)],
    "E3 A1+B1": [("norescue", None), ("obj", 0.20)],
    "E4 A1+D1+B1": [("norescue", None), ("ghost", 0.2), ("obj", 0.20)],
    "E5 A1+D2+B1": [("norescue", None), ("ghost", 0.5), ("obj", 0.20)],
    "E6 A1+C1": [("norescue", None), ("ghost_mat", 0.2)],
    "E7 A1+C2": [("norescue", None), ("bg_mat", 0.043)],
    "E8 A1+D1+C2": [("norescue", None), ("ghost", 0.2), ("bg_mat", 0.043)],
    "E9 A2+D1": [("rescue_v8", None), ("ghost", 0.2)],
}
# added AFTER the first table (post hoc, labelled so in every report): the combination the LOCO folds pick, and two
# checks aimed at the residual false accepts (object identity / appearance changes with a tiny obj_traj_err)
POST_HOC = {
    "E10 A1+D2+C2 (CV picks)": [("norescue", None), ("ghost", 0.5), ("bg_mat", 0.043)],
    "F1 E10+keep_lpips<=0.15 [post hoc]": [("norescue", None), ("ghost", 0.5), ("bg_mat", 0.043), ("keep", 0.15)],
    "F2 E10+bg<=0.043 all [post hoc]": [("norescue", None), ("ghost", 0.5), ("bg", 0.043)],
}
CANDS.update(POST_HOC)
# grids for leave-one-collection-out CV: (fixed part, {check: grid})
CV_FAMILIES = {
    "object bar (on A1+D1)": ([("norescue", None), ("ghost", 0.2)], "obj", [None, 0.20, 0.10]),
    "ghost bar (on A1)": ([("norescue", None)], "ghost", [None, 0.5, 0.2]),
    "material bg bar (on A1+D1)": ([("norescue", None), ("ghost", 0.2)], "bg_mat", [None, 0.043]),
}
FR_COST = 0.5


def fin(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def ghost_index() -> dict:
    out = {}
    for f in GHOST_FILES:
        if f.exists():
            for line in open(f):
                if line.startswith("{"):
                    d = json.loads(line)
                    if "error" not in d and fin(d.get("p_arm")):
                        out[(d.get("run", ""), d["unit"])] = d["p_arm"]
    return out


def apply(u: dict, checks: list) -> str:
    """u: {base, family, rescued, motion, obj, p_arm, bg}; -> accepted | rejected | pending."""
    if u["base"] != "accepted":
        return u["base"]
    pend = False
    for c, p in checks:
        if c == "norescue" and u["rescued"]:
            return "rejected"
        if c == "rescue_v8" and u["rescued"] and u["motion"] != "v8":
            return "rejected"
        if c == "obj" and fin(u["obj"]) and u["obj"] > p:
            return "rejected"
        if c == "objgt" and not fin(u["obj"]):
            return "rejected"
        if c in ("ghost", "ghost_mat") and (c == "ghost" or u["family"] == "material"):
            if not fin(u["p_arm"]):
                pend = True
            elif u["p_arm"] >= p:
                return "rejected"
        if c == "bg_mat" and u["family"] == "material" and fin(u["bg"]) and u["bg"] > p:
            return "rejected"
        if c == "bg" and fin(u["bg"]) and u["bg"] > p:
            return "rejected"
        if c == "keep" and fin(u.get("keep")) and u["keep"] > p:
            return "rejected"
    return "pending" if pend else "accepted"


def dev_units(path: Path, gi: dict) -> list:
    out = []
    for r in map(json.loads, open(path)):
        s = r["scores"]
        pa = s.get("p_arm") if fin(s.get("p_arm")) else gi.get((r["run"], r["unit"]))
        out.append({**r, "base": r["dec_v9"], "rescued": r["motion_rescue"] == "rescued", "obj": s.get("obj_traj_err"),
                    "p_arm": pa, "bg": s.get("v9_warp_bg_rel"), "keep": r["v9m"].get("v9_keep_lpips_black")})
    return out


def judge_rows(D, dec, judge, wkey):
    rows = []
    for u in D:
        if judge == "consensus":
            if not (u["opus"] and u["gpt"]):
                continue
            lab = u["opus"]["usable"] if u["opus"]["usable"] == u["gpt"]["usable"] else "unsure"
        elif judge == "opus_sub":
            if not u["gpt"]:
                continue
            lab = u["opus"]["usable"]
        else:
            if not u[judge]:
                continue
            lab = u[judge]["usable"]
        if lab in ("yes", "no"):
            rows.append({"w": u[wkey], "decision": dec[u["item"]], "usable": lab})
    return rows


def metrics(D, checks) -> dict:
    dec = {u["item"]: apply(u, checks) for u in D}
    out = {}
    for name, judge, wkey in (("opus", "opus", "w"), ("gpt", "gpt", "w_j2"), ("opus_sub", "opus_sub", "w_j2"),
                              ("consensus", "consensus", "w_j2")):
        rows = judge_rows(D, dec, judge, wkey)
        acc = lambda r: r["decision"] == "accepted"  # noqa: E731
        rej = lambda r: r["decision"] != "accepted"  # noqa: E731
        out[name] = {"FA": AA.rate(rows, acc, lambda r: r["usable"] == "no"),
                     "FRr": AA.rate(rows, rej, lambda r: r["usable"] == "yes"),
                     "retention": AA.rate(rows, lambda r: r["usable"] == "yes", acc)}
    out["dev_decisions"] = dict(collections.Counter(dec.values()))
    out["flips_vs_base"] = sum(1 for u in D if u["base"] == "accepted" and dec[u["item"]] != "accepted")
    return out


def prod_units(gi: dict) -> list:
    scan = {}
    for line in open(REPO / "outputs/tmp/coverage/scan_v8r.jsonl"):
        r = json.loads(line)
        scan[r["unit"]] = (r["run"], r["scores"])
    kf = REPO / "outputs/tmp/v10/keep_prod.jsonl"   # outputs/tmp/v10/keep_prod.py (gen.json v9_keep_lpips_black)
    keep = {(d["run"], d["unit"]): d["keep"] for d in map(json.loads, open(kf))} if kf.exists() else {}
    out = []
    for line in open(W / "tmp/gate_v9_all.jsonl"):
        r = json.loads(line)
        run, sc = scan.get(r["unit"], (None, {}))
        sc = sc if run == r["run"] else {}
        out.append({"unit": r["unit"], "run": r["run"], "family": r["family"], "base": r["status"],
                    "rescued": r.get("motion_rescue") == "rescued", "motion": r.get("motion"),
                    "obj": sc.get("obj_traj_err"), "p_arm": gi.get((r["run"], r["unit"])),
                    "bg": r.get("v9_warp_bg_rel"), "keep": keep.get((r["run"], r["unit"]))})
    return out


def prod(P, checks) -> dict:
    c = collections.Counter(apply(u, checks) for u in P)
    fam = collections.defaultdict(collections.Counter)
    for u in P:
        fam[u["family"]][apply(u, checks)] += 1
    return {"units": len(P), "released": c["accepted"], "pct": round(100 * c["accepted"] / len(P), 2),
            "pending": c["pending"], "families": {f: round(100 * v["accepted"] / sum(v.values()), 1)
                                                  for f, v in sorted(fam.items())}}


def replay_units(gi: dict) -> list:
    gb = {}
    gbp = REPO / "outputs/tmp/v9_paper_numbers/ghost_bench.jsonl"
    if gbp.exists():
        for d in map(json.loads, open(gbp)):
            if fin(d.get("p_arm")):
                gb[tuple(d["key"].split("|", 2))] = d["p_arm"]
    out = []
    for r in map(json.loads, open(REPO / "outputs/tmp/ablations/ref_records.jsonl")):
        if r["set"] != "ref" or not r["has_score"]:
            continue
        v = r["v8r"]
        st = v["status"]
        # reference replays have no p_edit / camera: count unscored-without-failure as passing (bench semantics)
        base = "rejected" if st == "rejected" else "accepted"
        out.append({"ref_type": r["ref_type"], "label": r["label"], "family": r["family"], "base": base,
                    "rescued": v.get("rescue") == "rescued", "motion": r.get("motion_src"),
                    "obj": r["m"].get("obj_traj_err"), "p_arm": gb.get((r["root"], r["model"], r["unit"])),
                    "bg": None})
    return out


def replay(R, checks) -> dict:
    grp = {"edit_positive (passed)": lambda r: r["ref_type"] == "edit_positive",
           "ee_offset (rejected)": lambda r: r["ref_type"] == "ee_offset",
           "time_warp (rejected)": lambda r: r["ref_type"] == "time_warp",
           "object negatives (rejected)": lambda r: str(r["ref_type"]).startswith("object_"),
           "unedited controls (rejected)": lambda r: r["ref_type"] == "control"}
    out = {}
    # ghost bar on replays: missing p_arm is treated as not firing (replays are not production units)
    for g, f in grp.items():
        xs = [r for r in R if f(r)]
        d = [apply({**r, "p_arm": r["p_arm"] if fin(r["p_arm"]) else 0.0}, checks) for r in xs]
        k = sum(x == "accepted" for x in d) if "passed" in g else sum(x == "rejected" for x in d)
        out[g] = [k, len(xs)]
    return out


def loco(D, fixed, check, grid) -> dict:
    """Leave-one-collection-out choice of the grid value; returns the per-fold choices and pooled held-out rates."""
    doms = sorted({u["domain"] for u in D})

    def cost(us, p):
        cks = fixed + ([(check, p)] if p is not None else [])
        fa = fr = 0.0
        for u in us:
            if not u["opus"] or u["opus"]["usable"] not in ("yes", "no"):
                continue
            a = apply(u, cks) == "accepted"
            fa += u["w"] * (a and u["opus"]["usable"] == "no")
            fr += u["w"] * ((not a) and u["opus"]["usable"] == "yes")
        return fa + FR_COST * fr

    picks, held = {}, []
    for d in doms:
        tr = [u for u in D if u["domain"] != d]
        te = [u for u in D if u["domain"] == d]
        p = min(grid, key=lambda p: (cost(tr, p), grid.index(p)))
        picks[d] = p
        cks = fixed + ([(check, p)] if p is not None else [])
        held += [{**u, "_dec": apply(u, cks)} for u in te]
    rows = [{"w": u["w"], "decision": u["_dec"], "usable": u["opus"]["usable"]} for u in held
            if u["opus"] and u["opus"]["usable"] in ("yes", "no")]
    full = min(grid, key=lambda p: (cost(D, p), grid.index(p)))
    return {"picks": picks, "pick_counts": dict(collections.Counter(map(str, picks.values()))), "full_data_pick": full,
            "cv_FA": AA.rate(rows, lambda r: r["decision"] == "accepted", lambda r: r["usable"] == "no"),
            "cv_retention": AA.rate(rows, lambda r: r["usable"] == "yes", lambda r: r["decision"] == "accepted")}


def pct(r):
    if not r or r.get("p_w") is None:
        return "–"
    return f"{100 * r['p_w']:.1f} [{100 * r['ci_w'][0]:.0f}, {100 * r['ci_w'][1]:.0f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=str(REPO / "outputs/tmp/v10/dev_table.jsonl"))
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/v10"))
    a = ap.parse_args()
    out = Path(a.out)
    gi = ghost_index()
    D = dev_units(Path(a.dev), gi)
    P = prod_units(gi)
    R = replay_units(gi)
    res = {"note": "DEVELOPMENT set (400 audited units); base gate v9", "cands": {}, "cv": {}}
    for name, cks in CANDS.items():
        res["cands"][name] = {"checks": cks, "dev": metrics(D, cks), "prod": prod(P, cks), "replay": replay(R, cks)}
    for name, (fixed, check, grid) in CV_FAMILIES.items():
        res["cv"][name] = loco(D, fixed, check, grid)
    (out / "candidates.json").write_text(json.dumps(res, indent=1, default=str))

    md = ["# Gate v10 candidates on the DEVELOPMENT set (400 audited units; base v9)", "",
          "Weighted % [95% Wilson CI on the Kish n]. FA = P(unusable | accept); FRr = P(usable | reject); "
          "ret = P(accept | usable). GPT / consensus on the 150-unit subset (weight_j2). Production = main nr+pf "
          "30,914 units, picked attempt fixed.", "",
          "| candidate | FA Opus | FA GPT | FA Opus@sub | FA consensus | FRr Opus | ret Opus | ret GPT | released | % |",
          "|---|---|---|---|---|---|---|---|---:|---:|"]
    for name, c in res["cands"].items():
        d, p = c["dev"], c["prod"]
        md.append(f"| {name} | {pct(d['opus']['FA'])} | {pct(d['gpt']['FA'])} | {pct(d['opus_sub']['FA'])} | "
                  f"{pct(d['consensus']['FA'])} | {pct(d['opus']['FRr'])} | {pct(d['opus']['retention'])} | "
                  f"{pct(d['gpt']['retention'])} | {p['released']:,} | {p['pct']} |")
    md += ["", "## Known-answer replays (k / n; positives passed, negatives rejected)", "",
           "| candidate | " + " | ".join(next(iter(res["cands"].values()))["replay"]) + " |",
           "|---|" + "---|" * len(next(iter(res["cands"].values()))["replay"])]
    for name, c in res["cands"].items():
        md.append(f"| {name} | " + " | ".join(f"{k}/{n} ({100 * k / max(1, n):.1f}%)" for k, n in c["replay"].values())
                  + " |")
    md += ["", "## Per-family production release % (main)", "",
           "| candidate | " + " | ".join(next(iter(res["cands"].values()))["prod"]["families"]) + " | pending |",
           "|---|" + "---|" * (1 + len(next(iter(res["cands"].values()))["prod"]["families"]))]
    for name, c in res["cands"].items():
        md.append(f"| {name} | " + " | ".join(str(v) for v in c["prod"]["families"].values())
                  + f" | {c['prod']['pending']} |")
    md += ["", "## Leave-one-collection-out threshold choice (objective: Opus FA + 0.5 x usable rejects, weighted)", ""]
    for name, v in res["cv"].items():
        md.append(f"- {name}: full-data pick {v['full_data_pick']}; fold picks {v['pick_counts']}; held-out FA "
                  f"{pct(v['cv_FA'])}, retention {pct(v['cv_retention'])}")
    (out / "candidates.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
