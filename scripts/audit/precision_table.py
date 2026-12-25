#!/usr/bin/env python3
"""Precision-coverage table on the two fresh held-out tests (round-2 review, weakness 1 / item (d)).

    nice -n 15 python3 outputs/tmp/precision/precision_table.py     # from projects/ManyWorlds

For each fresh test, each rule in {none, v8r, v9, v10, v11} and each judge in {Opus 5.5 (all), Opus and GPT-5.6 on the overlap, both, either, agree}:
  coverage  = weighted P(accept) over all scored units (judge-free, the full 300 with the N_h/n_h weights);
  unusable  = weighted P(judge says unusable | accept)   (rule "none": over all scored units);
  A         = weighted P(unusable and class A = action-label invalid | accept).
Wilson 95% intervals on the Kish effective n (as analyze_fresh.py); paired rule - none differences by stratified
bootstrap. Judges: opus = Opus on all units; on the overlap (GPT-labelled units where both answered yes/no, GPT
subset weights) opus_ov and gpt marginals, both = both flag it (intersection, lower bound), either = at least one flags
it (union, upper bound), agree = among units whose usable answers agree (A if either says A; not an intersection).
check_sets asserts both <= each overlap marginal <= either. Unsure answers are dropped.

Decisions are on the picked attempt of each unit (fresh 1: the v10k pick, fresh 2: the v11 = v10 pick).
  fresh 1: v10 / v10k from sample.jsonl, v9 / v8r from decisions_<r>.jsonl, v11 = v10 and p_leak < 0.3
           (outputs/tmp/v11/leak/leak_fresh1.jsonl).
  fresh 2: v11 / v10 from sample.jsonl (as analyze_fresh2.py), v9 / v8r re-derived here with release.gate.evaluate
           on the same attempt (cached in outputs/tmp/precision/fresh2_decisions_<r>.jsonl).
Classes: fresh 2 has the split object question on every label (fa_split.klass(lab, lab)); fresh 1 has it only for the
re-asked false accepts (fa_split re-ask), so an unusable unit with object=different and no re-ask is "obj?". It only
occurs among units every gate rejects, so it only enters the no-gate row: reported as a range (obj? not A .. A).
Evidence tier of an accepted unit (Supp. coverage definitions, coverage_matrix.unit_cov): all = camera, motion (v8 or
v7 fallback), object, edit and exposure scored; strict = all + v8 motion + inside the motion applicability domain
(boundary == []); partial = not all. Writes outputs/tmp/precision/{precision.json, REPORT_tables.md, tab_*.tex}.
"""

from __future__ import annotations

import collections
import json
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(os.path.expandvars("${MANYWORLDS_REPO}"))
OUT = REPO / "outputs/tmp/precision"
F1 = REPO / "outputs/tmp/v10/fresh300"
F2 = REPO / "outputs/tmp/v11/fresh2"
LEAK = REPO / "outputs/tmp/v11/leak"
REASK = REPO / "outputs/tmp/v10/fa_split/reask/raw"
sys.path.insert(0, str(REPO / "scripts/audit"))
import analyze_audit as AA  # noqa: E402
from fa_split import klass  # noqa: E402

RULES = ("none", "v8r", "v9", "v10", "v11")
JUDGES = ("opus", "gpt", "opus_ov", "gpt_ov", "both", "either", "agree")
PAIRED_JUDGES = ("opus", "gpt", "opus_ov", "gpt_ov", "both", "either")
TIER_JUDGES = ("opus", "gpt")
QUESTIONS = ("usable", "robot", "camera", "object", "ghost", "edit")
KEEP = "v9_keep_lpips_black"
THETA_LEAK = 0.3
# Production census (outputs/tmp/v10/production_v10.json, v9_paper_numbers, v11/production.json): released / 30,914
CENSUS = {"none": (30619, 30914), "v8r": (23267, 30914), "v9": (22045, 30914), "v10": (20224, 30914),
          "v11": (19010, 30914)}


def jl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def leak_index(paths) -> dict:
    out = {}
    for p in paths:
        for d in jl(p):
            if isinstance(d.get("p_leak"), (int, float)):
                out[d["key"]] = d["p_leak"]
    return out


def tier(s: dict, skipped: list) -> str:
    sk = set(skipped)
    mot = "v8" if s["motion"] == "v8" else "v7" if s["motion"] == "v7_pck_fallback" and "pck_0.05" not in sk else "off"
    allapp = mot != "off" and "obj_traj_err" not in sk and "p_edit" not in sk and "luma" not in sk
    if not allapp:
        return "partial"
    return "strict" if mot == "v8" and s["boundary"] == [] else "all_ns"


def fresh1() -> list:
    S = jl(F1 / "sample.jsonl")
    j2 = {s["item"]: s["weight_j2"] for s in jl(F1 / "j2" / "sample.jsonl")}
    op = {d["item"]: d for d in jl(F1 / "labels_opus55.jsonl")}
    gp = {d["item"]: d for d in jl(F1 / "j2" / "labels_gpt56.jsonl")}
    rk = {a: {d["item"]: d for p in sorted((REASK / a).glob("b*.jsonl")) for d in jl(p)} for a in ("opus55", "gpt56")}
    dec = {r: {d["item"]: d["decision"] for d in jl(F1 / f"decisions_{r}.jsonl")} for r in ("v9", "v8r")}
    lk = leak_index(sorted(LEAK.glob("leak_fresh1*.jsonl")))
    U = []
    for s in S:
        v10 = "accepted" if s["decision_v10"] == "rejected" and s["failed_v10"] == [KEEP] else s["decision_v10"]
        p = lk.get(f"{s['run']}|{s['unit']}")
        v11 = "pending" if p is None else ("accepted" if v10 == "accepted" and p < THETA_LEAK else "rejected")
        U.append({"item": s["item"], "stratum": s["stratum"], "w": s["weight"], "w_j2": j2.get(s["item"]),
                  "real": bool(s["src"]["real"]), "family": s["family"], "tier": tier(s, s["skipped_v10"]),
                  "rerender": s["attempt"] > 0,
                  "dec": {"none": "accepted", "v8r": dec["v8r"][s["item"]], "v9": dec["v9"][s["item"]], "v10": v10,
                          "v11": v11},
                  "lab": {"opus": op.get(s["item"]), "gpt": gp.get(s["item"])},
                  "rk": {"opus": rk["opus55"].get(s["item"]), "gpt": rk["gpt56"].get(s["item"])}})
    return U


def fresh2_old_rules(S: list) -> dict:
    out = {}
    for r in ("v8r", "v9"):
        cache = OUT / f"fresh2_decisions_{r}.jsonl"
        if not cache.exists():
            sys.path.insert(0, str(REPO / "src"))
            from manyworlds.release import gate as G  # noqa: E402
            W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
            rows = []
            for s in S:
                res = G.evaluate(s["run"], s["unit"], s["family"], extra_score_dirs=(W / "scores",), require_view=True,
                                 require_edit=True, motion_dirs=(W / "motion_v8",),
                                 motion_vlm_dirs=(W / "motion_vlm",), rule=r)
                rows.append({"item": s["item"], "unit": s["unit"], "run": s["run"], "rule": r,
                             "decision": res.status, "failed": res.failed})
            cache.write_text("".join(json.dumps(x) + "\n" for x in rows))
        out[r] = {d["item"]: d["decision"] for d in jl(cache)}
    return out


def fresh2() -> list:
    S = jl(F2 / "sample.jsonl")
    j2 = {s["item"]: s["weight_j2"] for s in jl(F2 / "j2" / "sample.jsonl")}
    op = {d["item"]: d for d in jl(F2 / "labels_opus55.jsonl")}
    gp = {d["item"]: d for d in jl(F2 / "j2" / "labels_gpt56.jsonl")}
    old = fresh2_old_rules(S)
    U = []
    for s in S:
        v10 = "accepted" if s["failed_v11"] == ["p_leak"] else s["decision_v11"]
        U.append({"item": s["item"], "stratum": s["stratum"], "w": s["weight"], "w_j2": j2.get(s["item"]),
                  "real": bool(s["src"]["real"]), "family": s["family"], "tier": tier(s, s["skipped_v11"]),
                  "rerender": s["attempt"] > 0,
                  "dec": {"none": "accepted", "v8r": old["v8r"][s["item"]], "v9": old["v9"][s["item"]], "v10": v10,
                          "v11": s["decision_v11"]},
                  "lab": {"opus": op.get(s["item"]), "gpt": gp.get(s["item"])},
                  "rk": {"opus": op.get(s["item"]), "gpt": gp.get(s["item"])}})
    return U


def label(u: dict, judge: str, obj_as_a: bool):
    """(weight, usable, is_A) or None.

    opus / gpt: each judge's marginal on all units it labelled (weights w / w_j2; gpt is the pre-registered GPT
    estimand). The other judges live on the overlap, the GPT-labelled units where both judges answered yes/no, with
    the same weights w_j2: opus_ov / gpt_ov marginals, both = intersection (both flag
    it; lower bound), either = union (upper bound), agree = among units whose usable answers agree (A if either says A).
    """
    def cls(j):
        k = klass(u["lab"][j], u["rk"][j])
        return k == "A" or (obj_as_a and k == "obj?")
    if judge in ("opus", "gpt"):
        lab = u["lab"][judge]
        if lab is None or lab["usable"] not in ("yes", "no"):
            return None
        return (u["w"] if judge == "opus" else u["w_j2"]), lab["usable"], lab["usable"] == "no" and cls(judge)
    o, g = u["lab"]["opus"], u["lab"]["gpt"]
    if not (o and g) or o["usable"] not in ("yes", "no") or g["usable"] not in ("yes", "no"):
        return None
    uo, ug = o["usable"] == "no", g["usable"] == "no"
    ao, ag = uo and cls("opus"), ug and cls("gpt")
    if judge == "agree" and uo != ug:
        return None
    bad, a = {"opus_ov": (uo, ao), "gpt_ov": (ug, ag), "both": (uo and ug, ao and ag),
              "either": (uo or ug, ao or ag), "agree": (uo, ao or ag)}[judge]
    return u["w_j2"], "no" if bad else "yes", a


def rows(U, judge, obj_as_a=False, keep=lambda u: True):
    out = []
    for u in U:
        x = label(u, judge, obj_as_a)
        if x and keep(u):
            out.append({"w": x[0], "usable": x[1], "A": x[2], "u": u})
    return out


def rates(rs, rule) -> dict:
    acc = lambda r: r["u"]["dec"][rule] == "accepted"  # noqa: E731
    return {"unusable": AA.rate(rs, acc, lambda r: r["usable"] == "no"),
            "A": AA.rate(rs, acc, lambda r: r["A"])}


def wrate(rs, rule, key):
    sw = sum(r["w"] for r in rs if r["u"]["dec"][rule] == "accepted")
    bad = sum(r["w"] for r in rs if r["u"]["dec"][rule] == "accepted" and (r["A"] if key == "A" else r["usable"] == "no"))
    return bad / sw if sw else float("nan")


def paired(rs, rule, base, key, judge, reps=4000, seed=0) -> dict:
    by = collections.defaultdict(list)
    for r in rs:
        by[r["u"]["stratum"] if judge == "opus" else r["u"]["stratum"].split("|")[0]].append(r)
    d0 = wrate(rs, rule, key) - wrate(rs, base, key)
    rng, ds = random.Random(seed), []
    for _ in range(reps):
        rr = [v[rng.randrange(len(v))] for v in by.values() for _ in v]
        ds.append(wrate(rr, rule, key) - wrate(rr, base, key))
    ds = sorted(x for x in ds if x == x)
    return {"d": d0, "ci": [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]]}


def kappa(pairs) -> dict:
    """Cohen's kappa over [(w, a, b)] with binary a, b; unweighted and N_h/n_h-weighted."""
    out = {}
    for name, wf in (("unweighted", lambda w: 1.0), ("weighted", lambda w: w)):
        sw = sum(wf(w) for w, _, _ in pairs)
        if not sw:
            continue
        po = sum(wf(w) for w, a, b in pairs if a == b) / sw
        pa = sum(wf(w) for w, a, _ in pairs if a) / sw
        pb = sum(wf(w) for w, _, b in pairs if b) / sw
        pe = pa * pb + (1 - pa) * (1 - pb)
        out[name] = {"agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan")}
    out["n"] = len(pairs)
    return out


def judges(U: list) -> dict:
    """Opus vs GPT on the overlap: agreement / kappa on usable, on the action-invalid flag and per question, and the
    disagreement breakdown by which judge flags and by the flagging judge's failure class."""
    ov = [u for u in U if label(u, "gpt_ov", False)]
    res = {"n_overlap": len(ov), "n_gpt_labelled": sum(u["lab"]["gpt"] is not None for u in U)}
    flag = lambda u, j, obj: label(u, j, obj)  # noqa: E731
    res["usable"] = kappa([(u["w_j2"], flag(u, "opus_ov", False)[1] == "no", flag(u, "gpt_ov", False)[1] == "no")
                           for u in ov])
    res["action_invalid"] = kappa([(u["w_j2"], flag(u, "opus_ov", False)[2], flag(u, "gpt_ov", False)[2]) for u in ov])
    res["questions"] = {}
    for q in QUESTIONS[1:]:
        bad = {"robot": "different", "camera": "different", "object": "different", "ghost": "yes", "edit": "no"}[q]
        pr = [(u["w_j2"], u["lab"]["opus"].get(q) == bad, u["lab"]["gpt"].get(q) == bad) for u in ov
              if u["lab"]["opus"].get(q) and u["lab"]["gpt"].get(q)]
        res["questions"][q] = kappa(pr)
        res["questions"][q]["flag_rate"] = {"opus": sum(a for _, a, _ in pr) / len(pr) if pr else None,
                                            "gpt": sum(b for _, _, b in pr) / len(pr) if pr else None}
    cells = collections.Counter()
    why = collections.Counter()
    for u in ov:
        uo, ug = flag(u, "opus_ov", False)[1] == "no", flag(u, "gpt_ov", False)[1] == "no"
        cells[f"opus_{'no' if uo else 'yes'}|gpt_{'no' if ug else 'yes'}"] += 1
        if uo != ug:
            j = "opus" if uo else "gpt"
            k = klass(u["lab"][j], u["rk"][j])
            why[f"only {j} unusable: class {k}"] += 1
            for q in QUESTIONS[1:]:
                bad = {"robot": "different", "camera": "different", "object": "different", "ghost": "yes",
                       "edit": "no"}[q]
                if u["lab"][j].get(q) == bad:
                    why[f"only {j} unusable: says {q} {bad}"] += 1
        elif uo:
            ko = klass(u["lab"]["opus"], u["rk"]["opus"]) == "A"
            kg = klass(u["lab"]["gpt"], u["rk"]["gpt"]) == "A"
            why[f"both unusable: A by {'both' if ko and kg else 'opus only' if ko else 'gpt only' if kg else 'neither'}"] += 1
    res["cells"], res["disagreement"] = dict(cells), dict(sorted(why.items()))
    return res


def strata(U: list) -> dict:
    """Per stratum N_h (frame), n_h, n_h on the GPT subset, and Kish n_eff of the weighted estimators."""
    by = collections.defaultdict(list)
    for u in U:
        by[u["stratum"]].append(u)
    rows = []
    for h, us in sorted(by.items()):
        rows.append({"stratum": h, "N_h": round(sum(u["w"] for u in us)), "n_h": len(us),
                     "n_h_gpt": sum(u["lab"]["gpt"] is not None for u in us)})
    groups = collections.defaultdict(lambda: {"N_h": 0, "n_h": 0, "n_h_gpt": 0, "w": [], "w_j2": []})
    for u in U:
        g = groups[(u["stratum"].split("|")[0], "real" if u["real"] else "sim")]
        g["N_h"] += u["w"]; g["n_h"] += 1; g["w"].append(u["w"])
        if u["lab"]["gpt"] is not None:
            g["n_h_gpt"] += 1; g["w_j2"].append(u["w_j2"])
    neff = lambda ws: sum(ws) ** 2 / sum(x * x for x in ws) if ws else 0.0  # noqa: E731
    grp = [{"group": k[0], "domain": k[1], "N_h": round(v["N_h"]), "n_h": v["n_h"], "n_h_gpt": v["n_h_gpt"],
            "n_eff": round(neff(v["w"]), 1), "n_eff_gpt": round(neff(v["w_j2"]), 1)}
           for k, v in sorted(groups.items(), key=lambda kv: ({"pass": 0, "leak": 1, "rej": 2}.get(kv[0][0], 3),
                                                             kv[0][1]))]
    tot = {"N_h": round(sum(u["w"] for u in U)), "n_h": len(U), "n_h_gpt": sum(u["lab"]["gpt"] is not None for u in U),
           "n_eff": round(neff([u["w"] for u in U]), 1),
           "n_eff_gpt": round(neff([u["w_j2"] for u in U if u["lab"]["gpt"] is not None]), 1)}
    return {"n_strata": len(rows), "strata": rows, "groups": grp, "total": tot}


def check_sets(res: dict) -> None:
    for r in RULES:
        x = res["rules"][r]
        for key in ("unusable", "A", "A_hi"):
            b, o, g, e = (x[j][key]["p_w"] for j in ("both", "opus_ov", "gpt_ov", "either"))
            assert b <= min(o, g) + 1e-12 and max(o, g) <= e + 1e-12, (r, key, b, o, g, e)


def coverage(U, rule) -> dict:
    rs = [{"w": u["w"], "u": u} for u in U]
    return AA.rate(rs, lambda r: True, lambda r: r["u"]["dec"][rule] == "accepted")


def analyse(name: str, U: list) -> dict:
    res = {"n": len(U), "n_gpt": sum(u["lab"]["gpt"] is not None for u in U),
           "decisions": {r: dict(collections.Counter(u["dec"][r] for u in U)) for r in RULES},
           "rerender_weight_share": sum(u["w"] for u in U if u["rerender"]) / sum(u["w"] for u in U),
           "rules": {}, "paired_vs_none": {}, "paired_v11_vs_v10": {}, "tiers": {}, "domain": {}}
    for r in RULES:
        res["rules"][r] = {"coverage": coverage(U, r), "census": CENSUS[r]}
        for j in JUDGES:
            lo, hi = rates(rows(U, j), r), rates(rows(U, j, obj_as_a=True), r)
            res["rules"][r][j] = {"unusable": lo["unusable"], "A": lo["A"], "A_hi": hi["A"]}
    check_sets(res)
    res["judges"], res["strata"] = judges(U), strata(U)
    for j in PAIRED_JUDGES:
        for key in ("unusable", "A"):
            rs = rows(U, j)
            res["paired_vs_none"].setdefault(j, {})[key] = {r: paired(rs, r, "none", key, j) for r in RULES[1:]}
            res["paired_v11_vs_v10"].setdefault(j, {})[key] = paired(rs, "v11", "v10", key, j)
    for rule in ("v10", "v11"):
        res["tiers"][rule], res["domain"][rule] = {}, {}
        for j in TIER_JUDGES:
            res["tiers"][rule][j] = {t: rates(rows(U, j, keep=lambda u, t=t: u["tier"] == t), rule)
                                     for t in ("strict", "all_ns", "partial")}
            res["domain"][rule][j] = {d: rates(rows(U, j, keep=lambda u, d=d: u["real"] == (d == "real")), rule)
                                      for d in ("sim", "real")}
        acc = [u for u in U if u["dec"][rule] == "accepted"]
        sw = sum(u["w"] for u in acc)
        res["tiers"][rule]["weighted_share"] = {t: sum(u["w"] for u in acc if u["tier"] == t) / sw
                                                for t in ("strict", "all_ns", "partial")}
        res["tiers"][rule]["n_acc"] = dict(collections.Counter(u["tier"] for u in acc))
    return res


def p(x, ci=True, k=False):
    if not x or x.get("p_w") is None:
        return "–"
    s = f"{100 * x['p_w']:.1f}"
    if ci:
        s += f" [{100 * x['ci_w'][0]:.0f}, {100 * x['ci_w'][1]:.0f}]"
    if k:
        s += f" ({x['k']}/{x['n']})"
    return s


def md_tables(R: dict) -> list:
    md = []
    for name, res in R.items():
        md += [f"## {name}: {res['n']} units (GPT {res['n_gpt']}); decisions {json.dumps(res['decisions'])}", "",
               f"Weighted share of units whose picked attempt is a re-render: {100 * res['rerender_weight_share']:.1f}%.",
               "", "| rule | coverage, sample [95%] | census | judge | unusable among released | A among released |",
               "|---|---|---|---|---|---|"]
        for r in RULES:
            c = res["rules"][r]
            for j in JUDGES:
                a, ah = c[j]["A"], c[j]["A_hi"]
                a_s = p(a, k=True) + (f" (obj?→A: {100 * ah['p_w']:.1f})" if abs(ah["p_w"] - a["p_w"]) > 1e-9 else "")
                md.append(f"| {r} | {p(c['coverage'])} | {100 * c['census'][0] / c['census'][1]:.1f} | {j} | "
                          f"{p(c[j]['unusable'], k=True)} | {a_s} |")
        md += ["", "Paired difference rule − no gate, pp [stratified bootstrap 95%]:", "",
               "| judge | quantity | " + " | ".join(RULES[1:]) + " |", "|---|---|" + "---|" * 4]
        for j in PAIRED_JUDGES:
            for key in ("unusable", "A"):
                md.append(f"| {j} | {key} | " + " | ".join(
                    f"{100 * x['d']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"
                    for x in (res["paired_vs_none"][j][key][r] for r in RULES[1:])) + " |")
        md += ["", "v11 − v10 paired: " + "; ".join(
            f"{j} {key} {100 * x['d']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"
            for j in PAIRED_JUDGES for key in ("unusable", "A") for x in [res["paired_v11_vs_v10"][j][key]]), ""]
        for rule in ("v10", "v11"):
            T = res["tiers"][rule]
            md += [f"Evidence tier among {rule} accepts (descriptive): weighted share "
                   + ", ".join(f"{t} {100 * v:.1f}%" for t, v in T["weighted_share"].items())
                   + f"; n {T['n_acc']}", "", "| tier / domain | judge | unusable | A |", "|---|---|---|---|"]
            for j in TIER_JUDGES:
                for t in ("strict", "all_ns", "partial"):
                    x = T[j][t]
                    md.append(f"| {t} | {j} | {p(x['unusable'], k=True)} | {p(x['A'], k=True)} |")
                for d in ("sim", "real"):
                    x = res["domain"][rule][j][d]
                    md.append(f"| {d} | {j} | {p(x['unusable'], k=True)} | {p(x['A'], k=True)} |")
            md.append("")
        J = res["judges"]
        md += [f"Judges on the overlap ({J['n_overlap']} of {J['n_gpt_labelled']} GPT-labelled units with a yes/no "
               "usable answer from both): agreement and Cohen's kappa (unweighted; weighted).", "",
               "| question | agree | kappa | agree (w) | kappa (w) | Opus flags | GPT flags |", "|---|---|---|---|---|---|---|"]
        for q, x in [("usable = no", J["usable"]), ("action-invalid", J["action_invalid"])] + \
                [(f"{q}", v) for q, v in J["questions"].items()]:
            fr = x.get("flag_rate", {})
            pct = lambda v: "" if v is None else f"{100 * v:.0f}%"  # noqa: E731
            md.append(f"| {q} | {100 * x['unweighted']['agree']:.0f}% | {x['unweighted']['kappa']:.2f} | "
                      f"{100 * x['weighted']['agree']:.0f}% | {x['weighted']['kappa']:.2f} | "
                      f"{pct(fr.get('opus'))} | {pct(fr.get('gpt'))} |")
        md += ["", "Usable cells (unweighted counts): " + json.dumps(J["cells"]), "",
               "Disagreement / joint-failure breakdown (counts; a unit can say several questions): "
               + json.dumps(J["disagreement"]), ""]
        S = res["strata"]
        md += [f"Strata: {S['n_strata']}; total {json.dumps(S['total'])}", "",
               "| group | domain | N_h | n_h | n_h GPT | n_eff | n_eff GPT |", "|---|---|---|---|---|---|---|"]
        md += [f"| {g['group']} | {g['domain']} | {g['N_h']} | {g['n_h']} | {g['n_h_gpt']} | {g['n_eff']} | "
               f"{g['n_eff_gpt']} |" for g in S["groups"]]
        md += ["", "| stratum | N_h | n_h | n_h GPT |", "|---|---|---|---|"]
        md += [f"| {x['stratum']} | {x['N_h']} | {x['n_h']} | {x['n_h_gpt']} |" for x in S["strata"]] + [""]
    return md


MAIN_FRESH1 = ()  # main-text table: fresh test 2 only (fresh test 1 in the supplement's full table)


def tex(R: dict) -> dict:
    f1, f2 = R["fresh1"], R["fresh2"]

    def c(x):
        return "--" if not x or x.get("p_w") is None else f"{100 * x['p_w']:.1f}"

    def ci(x):
        return "--" if not x or x.get("p_w") is None else \
            f"{100 * x['p_w']:.1f}\\,{{\\scriptsize[{100 * x['ci_w'][0]:.0f},{100 * x['ci_w'][1]:.0f}]}}"
    def a_cell(x, j, r, f=ci):
        if r == "none" and abs(x[j]["A_hi"]["p_w"] - x[j]["A"]["p_w"]) > 1e-9:
            return f"{c(x[j]['A'])}--{c(x[j]['A_hi'])}"
        return f(x[j]["A"])

    name = {"none": "No gate", "v8r": "v8r", "v9": "v9", "v10": "v10", "v11": r"\textbf{v11}"}
    lab = {"fresh2": r"\emph{Fresh test 2} (pre-registered test of v11)",
           "fresh1": r"\emph{Fresh test 1} (test of v10; v11$^{\dagger}$)"}
    lab_main = {"fresh1": r"\emph{Fresh test 1} (test of v10; v8r, v9 in Supp.)"}
    main = [r"\begin{tabular}{@{}l r cc cc@{}}", r"\toprule",
            r" & & \multicolumn{2}{c}{Unusable} & \multicolumn{2}{c}{Action-label-invalid} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"Rule & Cov. & Opus & GPT & Opus & GPT \\"]
    full = [r"\begin{tabular}{@{}l rr cc cccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{Coverage} & \multicolumn{2}{c}{All labelled units} & "
            r"\multicolumn{4}{c}{Overlap: same units, weights and denominator} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
            r"Rule & census & sample & Opus & GPT & Opus & GPT & both flag & either flags \\"]
    for tn in ("fresh2", "fresh1"):
        res = R[tn]
        if MAIN_FRESH1:
            main += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{{lab_main.get(tn, lab[tn])}}} \\"]
        elif tn == "fresh2":
            main.append(r"\midrule")
        for r in RULES:
            x = res["rules"][r]
            nm = name[r] + (r"$^{\dagger}$" if tn == "fresh1" and r == "v11" else "")
            cen = f"{100 * x['census'][0] / x['census'][1]:.1f}"
            if tn == "fresh2" or r in MAIN_FRESH1:
                main.append(f"{nm} & {cen} & {ci(x['opus']['unusable'])} & {ci(x['gpt']['unusable'])} & "
                            f"{a_cell(x, 'opus', r)} & {a_cell(x, 'gpt', r)} \\\\")
        nov = res["judges"]["n_overlap"]
        for key, what in (("unusable", "unusable among released"), ("A", "action-label-invalid among released")):
            full += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{{lab[tn]}, {what} (overlap: {nov} units)}} \\"]
            for r in RULES:
                x = res["rules"][r]
                nm = name[r] + (r"$^{\dagger}$" if tn == "fresh1" and r == "v11" else "")
                cen = f"{100 * x['census'][0] / x['census'][1]:.1f}" if key == "unusable" else ""
                cov = ci(x["coverage"]) if key == "unusable" else ""
                cells = [ci(x[j]["unusable"]) if key == "unusable" else a_cell(x, j, r)
                         for j in ("opus", "gpt", "opus_ov", "gpt_ov", "both", "either")]
                full.append(f"{nm} & {cen} & {cov} & " + " & ".join(cells) + r" \\")
    main += [r"\bottomrule", r"\end{tabular}"]
    full += [r"\bottomrule", r"\end{tabular}"]

    sup = [r"\begin{tabular}{@{}ll r cc cc@{}}", r"\toprule",
           r"Test & Group & Share & Unus.\ Opus & Unus.\ GPT & A Opus & A GPT \\", r"\midrule"]
    lab = {"strict": "strict tier", "all_ns": "all checks, non-strict", "partial": "partial evidence"}
    for tn, res, rule in (("Fresh 2", f2, "v11"), ("Fresh 1", f1, "v11")):
        T, D = res["tiers"][rule], res["domain"][rule]
        for t in ("strict", "all_ns", "partial"):
            sup.append(f"{tn} & {lab[t]} & {100 * T['weighted_share'][t]:.0f}\\% & {ci(T['opus'][t]['unusable'])} & "
                       f"{ci(T['gpt'][t]['unusable'])} & {ci(T['opus'][t]['A'])} & {ci(T['gpt'][t]['A'])} \\\\")
        for d in ("sim", "real"):
            sup.append(f"{tn} & {d} & & {ci(D['opus'][d]['unusable'])} & {ci(D['gpt'][d]['unusable'])} & "
                       f"{ci(D['opus'][d]['A'])} & {ci(D['gpt'][d]['A'])} \\\\")
        sup.append(r"\midrule")
    sup[-1] = r"\bottomrule"
    sup.append(r"\end{tabular}")
    jt = [r"\begin{tabular}{@{}l cc cc cc@{}}", r"\toprule",
          r" & \multicolumn{4}{c}{Fresh test 2} & \multicolumn{2}{c}{Fresh test 1} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
          r"Question (flag) & agree & $\kappa$ & Opus & GPT & agree & $\kappa$ \\", r"\midrule"]
    qn = {"usable": "unusable", "action_invalid": "action-label-invalid", "robot": "robot different",
          "camera": "camera different", "object": "object different", "ghost": "ghost part", "edit": "edit not done"}
    for q in ("usable", "action_invalid", "robot", "camera", "object", "ghost", "edit"):
        x2 = f2["judges"][q] if q in ("usable", "action_invalid") else f2["judges"]["questions"][q]
        x1 = f1["judges"][q] if q in ("usable", "action_invalid") else f1["judges"]["questions"][q]
        if "flag_rate" in x2:
            fo, fg = (f"{100 * x2['flag_rate'][j]:.0f}" for j in ("opus", "gpt"))
        else:
            fo = fg = ""
        jt.append(f"{qn[q]} & {100 * x2['unweighted']['agree']:.0f}\\% & {x2['unweighted']['kappa']:.2f} & {fo} & {fg} & "
                  f"{100 * x1['unweighted']['agree']:.0f}\\% & {x1['unweighted']['kappa']:.2f} \\\\")
    jt += [r"\bottomrule", r"\end{tabular}"]
    gname = {"pass": "v11 accept", "leak": "start-state-only reject", "rej": "other reject"}
    st = [r"\begin{tabular}{@{}ll rrr rr@{}}", r"\toprule",
          r"Group & Domain & $N_h$ & $n_h$ & $n_h^{\mathrm{GPT}}$ & $n_{\mathrm{eff}}$ & $n_{\mathrm{eff}}^{\mathrm{GPT}}$ \\",
          r"\midrule"]
    S2 = f2["strata"]
    for g in S2["groups"]:
        st.append(f"{gname.get(g['group'], g['group'])} & {g['domain']} & {g['N_h']:,} & {g['n_h']} & {g['n_h_gpt']} & "
                  f"{g['n_eff']:.1f} & {g['n_eff_gpt']:.1f} \\\\".replace(",", "{,}"))
    t = S2["total"]
    st += [r"\midrule", f"All ({S2['n_strata']} strata) & & {t['N_h']:,} & {t['n_h']} & {t['n_h_gpt']} & "
           f"{t['n_eff']:.1f} & {t['n_eff_gpt']:.1f} \\\\".replace(",", "{,}"), r"\bottomrule", r"\end{tabular}"]
    return {"tab_precision_main.tex": "\n".join(main) + "\n", "tab_precision_full.tex": "\n".join(full) + "\n",
            "tab_precision_tiers.tex": "\n".join(sup) + "\n", "tab_judges.tex": "\n".join(jt) + "\n",
            "tab_strata.tex": "\n".join(st) + "\n"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    R = {"fresh1": analyse("fresh1", fresh1()), "fresh2": analyse("fresh2", fresh2())}
    (OUT / "precision.json").write_text(json.dumps(R, indent=1, default=str))
    md = ["# Precision-coverage tables (generated by precision_table.py)", "",
          "Weighted %, [Wilson 95% on Kish n_eff] (k/n). Coverage: sample estimate over scored units, and the "
          "production census of main (released / 30,914).", ""] + md_tables(R)
    (OUT / "REPORT_tables.md").write_text("\n".join(md) + "\n")
    for k, v in tex(R).items():
        (OUT / k).write_text(v)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
