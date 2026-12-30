#!/usr/bin/env python3
"""Analysis of the human audit of the release gate.

    python scripts/audit/analyze_audit.py --annotators A1 A2                       # v8r decisions from sample.jsonl
    python scripts/audit/analyze_audit.py --annotators A1 A2 --decisions outputs/tmp/audit/decisions_v9.jsonl
        [--adjudication outputs/tmp/audit/adjudication.jsonl]   # {"item", "usable": "yes"|"no"} for disputed items

Consensus label of an item (question 6, "usable"): both annotators yes -> usable, both no -> unusable, anything else
(disagreement or an "unsure") -> the adjudication file if it has the item, else DISPUTED. Disputed items are left out
of the main rates and reported with two sensitivity bounds (all disputed unusable / all usable). A second, stricter
target "faithful" = robot, camera and object same (object may be n/a) and no ghost part, by both annotators.

Reports (written to <audit>/analysis_<decision>.{json,md}):
  * Cohen's kappa (with bootstrap 95% CI) and raw agreement per question, between the two annotators;
  * against the consensus, unweighted (Wilson 95% CI on counts) and design-weighted (Horvitz-Thompson ratio with
    weight = N_h / n_h over the FULL release; Wilson interval on the Kish effective sample size):
      FA  = P(unusable | gate accept)      false-accept rate among released pairs
      FRr = P(usable   | gate reject)      share of rejected videos that were usable
      ret = P(accept   | usable)           usable retention;  miss = P(accept | unusable)
  * the same FA / FRr per stratum dimension (sim/real, family, collection, motion domain, evidence group, VLM rescue,
    disabled-check pattern), and per failure type among gate accepts (which human question failed);
  * the expected number of unusable pairs in the release (= weighted FA x released units) with its interval; with
    --decisions of a new rule, also the share of that rule's release that the sampled frame does not cover;
  * annotation time (median / p90 seconds per item, total hours).
Unscored decisions (e.g. a v9 key missing) are reported separately and excluded from the accept/reject rates.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
QUESTIONS = ("robot", "camera", "object", "ghost", "edit", "usable")
BAD = {"robot": {"different"}, "camera": {"different"}, "object": {"different"}, "ghost": {"yes"}, "edit": {"no"}}
Z = 1.959963984540054


def wilson(k: float, n: float) -> tuple[float | None, float | None, float | None]:
    if n <= 0:
        return None, None, None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(a: list, b: list, reps: int = 2000, seed: int = 0) -> tuple:
    rng = random.Random(seed)
    n, ks = len(a), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        k = kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            ks.append(k)
    ks.sort()
    return (ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]) if ks else (None, None)


def rate(rows: list, cond, target) -> dict:
    """P(target | cond) unweighted and weighted over rows [(item, weight, decision, label)]."""
    sel = [r for r in rows if cond(r)]
    k = sum(1 for r in sel if target(r))
    p, lo, hi = wilson(k, len(sel))
    sw = sum(r["w"] for r in sel)
    out = {"k": k, "n": len(sel), "p": p, "ci": [lo, hi]}
    if sw > 0:
        pw = sum(r["w"] for r in sel if target(r)) / sw
        neff = sw * sw / sum(r["w"] ** 2 for r in sel)
        _, wlo, whi = wilson(pw * neff, neff)
        out.update(p_w=pw, ci_w=[wlo, whi], n_eff=round(neff, 1), w_sum=round(sw, 1))
    return out


def load_labels(audit: Path, names: list[str]) -> dict:
    out = {}
    for a in names:
        lab = {}
        p = audit / "labels" / f"{a}.jsonl"
        for line in p.read_text().splitlines():
            d = json.loads(line)
            lab[d["item"]] = d
        out[a] = {k: v for k, v in lab.items() if v.get("complete")}
    return out


def fmt(r: dict, weighted=True) -> str:
    if not r or r.get("n", 0) == 0:
        return "–"
    s = f"{r['k']}/{r['n']} = {100 * r['p']:.1f}% [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]"
    if weighted and r.get("p_w") is not None:
        s += f"; weighted {100 * r['p_w']:.1f}% [{100 * r['ci_w'][0]:.1f}, {100 * r['ci_w'][1]:.1f}]"
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=str(REPO / "outputs/tmp/audit"))
    ap.add_argument("--annotators", nargs=2, required=True)
    ap.add_argument("--decisions", default=None, help="rederive_gate.py output; default: the v8r decisions in sample.jsonl")
    ap.add_argument("--adjudication", default=None)
    ap.add_argument("--release-accepted", type=int, default=None,
                    help="released units of the rule (default: v8r count from strata.json / decisions meta)")
    args = ap.parse_args()
    audit = Path(args.audit_dir)
    sample = {s["item"]: s for s in map(json.loads, open(audit / "sample.jsonl"))}
    tag = "v8r"
    dec = {i: {"decision": s["decision_v8r"], "released": s["decision_v8r"] == "accepted"} for i, s in sample.items()}
    meta = {}
    if args.decisions:
        tag = Path(args.decisions).stem.replace("decisions_", "")
        for d in map(json.loads, open(args.decisions)):
            rel = d.get("is_released_video")
            dec[d["item"]] = {"decision": d["decision"], "released": d["decision"] == "accepted" if rel is None else rel}
        mp = Path(args.decisions).with_suffix(".meta.json")
        meta = json.loads(mp.read_text()) if mp.exists() else {}
    adj = {}
    if args.adjudication:
        adj = {d["item"]: d["usable"] for d in map(json.loads, open(args.adjudication))}

    a1, a2 = args.annotators
    L = load_labels(audit, [a1, a2])
    both = sorted(set(L[a1]) & set(L[a2]) & set(sample))
    res = {"decisions": tag, "annotators": [a1, a2], "labelled_by_both": len(both),
           "labelled": {a: len(L[a]) for a in (a1, a2)}, "items": len(sample)}

    agree = {}
    for q in QUESTIONS:
        x = [L[a1][i]["answers"].get(q) for i in both]
        y = [L[a2][i]["answers"].get(q) for i in both]
        lo, hi = kappa_ci(x, y) if both else (None, None)
        agree[q] = {"kappa": kappa(x, y), "kappa_ci": [lo, hi], "agreement": sum(u == v for u, v in zip(x, y)) / max(1, len(x))}
    xb = [L[a1][i]["answers"]["usable"] == "yes" for i in both]
    yb = [L[a2][i]["answers"]["usable"] == "yes" for i in both]
    agree["usable_binary"] = {"kappa": kappa(xb, yb), "kappa_ci": list(kappa_ci(xb, yb)) if both else [None, None],
                              "agreement": sum(u == v for u, v in zip(xb, yb)) / max(1, len(xb))}
    res["inter_annotator"] = agree

    rows, disputed = [], []
    for i in both:
        u1, u2 = L[a1][i]["answers"]["usable"], L[a2][i]["answers"]["usable"]
        lab = u1 if u1 == u2 and u1 in ("yes", "no") else adj.get(i)
        f1, f2 = (all(L[a][i]["answers"].get(q) not in BAD[q] and L[a][i]["answers"].get(q) != "unsure"
                      for q in ("robot", "camera", "object", "ghost")) for a in (a1, a2))
        s, d = sample[i], dec[i]
        r = {"item": i, "w": s["weight"], "decision": d["decision"], "released": d["released"], "usable": lab,
             "faithful": f1 and f2, "faithful_any": f1 or f2, "s": s,
             "fails": {q: L[a1][i]["answers"].get(q) in BAD[q] and L[a2][i]["answers"].get(q) in BAD[q] for q in BAD}}
        (rows if lab in ("yes", "no") else disputed).append(r)
    res["consensus"] = {"usable": sum(r["usable"] == "yes" for r in rows), "unusable": sum(r["usable"] == "no" for r in rows),
                        "disputed": len(disputed), "adjudicated": sum(1 for i in both if i in adj)}
    unsc = [r for r in rows + disputed if r["decision"] not in ("accepted", "rejected")]
    res["unscored_items"] = len(unsc)

    acc = lambda r: r["decision"] == "accepted"  # noqa: E731
    rej = lambda r: r["decision"] == "rejected"  # noqa: E731
    bad = lambda r: r["usable"] == "no"  # noqa: E731
    good = lambda r: r["usable"] == "yes"  # noqa: E731
    main_rates = {"FA": rate(rows, acc, bad), "FRr": rate(rows, rej, good), "retention": rate(rows, good, acc),
                  "miss": rate(rows, bad, acc), "agreement": rate(rows, lambda r: r["decision"] in ("accepted", "rejected"),
                                                                 lambda r: acc(r) == good(r)),
                  "FA_faithful": rate([r for r in rows + disputed], acc, lambda r: not r["faithful"]),
                  "FA_faithful_any": rate([r for r in rows + disputed], acc, lambda r: not r["faithful_any"])}
    sens = {}
    for name, val in (("disputed_as_unusable", "no"), ("disputed_as_usable", "yes")):
        rr = rows + [dict(r, usable=val) for r in disputed]
        sens[name] = {"FA": rate(rr, acc, bad), "FRr": rate(rr, rej, good)}
    res["rates"], res["sensitivity"] = main_rates, sens

    st = json.loads((audit / "strata.json").read_text())
    n_rel = args.release_accepted or meta.get("final_release_units") or sum(
        v["N_release"] for k, v in st["strata"].items() if k.startswith("pass"))
    fa = main_rates["FA"]
    if fa.get("p_w") is not None:
        res["expected_unusable_in_release"] = {"released_units": n_rel, "estimate": round(fa["p_w"] * n_rel),
                                               "ci": [round(fa["ci_w"][0] * n_rel), round(fa["ci_w"][1] * n_rel)]}
    if meta.get("final_release_units") and meta.get("final_release_same_video_as_v8r_pick") is not None:
        res["frame_coverage_of_release"] = meta["final_release_same_video_as_v8r_pick"] / meta["final_release_units"]

    dims = {"source type": lambda s: "real" if s["src"].get("real") else "sim", "family": lambda s: s["family"],
            "collection": lambda s: s["src"].get("domain"),
            "motion domain": lambda s: "in" if s.get("boundary") == [] else "out",
            "evidence group": lambda s: s["evidence_group"], "VLM rescue": lambda s: s["motion_rescue"],
            "motion source": lambda s: s["motion"],
            "disabled checks": lambda s: "+".join(sorted(s["skipped_v8r"])) or "none",
            "any check disabled": lambda s: "partial" if s["skipped_v8r"] else "all applicable"}
    res["by"] = {}
    for dn, key in dims.items():
        vals = sorted({str(key(r["s"])) for r in rows})
        res["by"][dn] = {v: {"FA": rate([r for r in rows if str(key(r["s"])) == v], acc, bad),
                             "FRr": rate([r for r in rows if str(key(r["s"])) == v], rej, good)} for v in vals}
    res["failure_types_among_accepts"] = {q: rate(rows + disputed, acc, lambda r, q=q: r["fails"][q]) for q in BAD}

    ts = sorted(L[a][i].get("elapsed_s") or 0 for a in (a1, a2) for i in L[a] if (L[a][i].get("elapsed_s") or 0) > 0)
    if ts:
        res["time"] = {"median_s": ts[len(ts) // 2], "p90_s": ts[int(0.9 * len(ts)) - 1],
                       "projected_hours_per_annotator": round(ts[len(ts) // 2] * len(sample) / 3600, 1)}

    for r in rows + disputed:
        r.pop("s")
    res["items_detail"] = rows + disputed
    out = audit / f"analysis_{tag}"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))

    ia = res["inter_annotator"]
    md = [f"# Human audit vs gate ({tag})", "",
          f"Annotators {a1}, {a2}: {len(both)} of {len(sample)} items labelled by both. Consensus: "
          f"{res['consensus']['usable']} usable, {res['consensus']['unusable']} unusable, {res['consensus']['disputed']} disputed"
          f" ({res['consensus']['adjudicated']} adjudicated); {len(unsc)} unscored by the gate.", "",
          "## Inter-annotator agreement", "", "| question | Cohen's kappa [95% CI] | raw agreement |", "|---|---|---:|"]
    for q, v in ia.items():
        if v["kappa"] is None:
            continue
        ci = v["kappa_ci"]
        md.append(f"| {q} | {v['kappa']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {100 * v['agreement']:.1f}% |" if ci[0] is not None
                  else f"| {q} | {v['kappa']:.2f} | {100 * v['agreement']:.1f}% |")
    md += ["", "## Gate vs consensus (Wilson 95% CI; weighted = design-weighted onto the full release)", ""]
    for k, lab in (("FA", "false accept P(unusable | accept)"), ("FRr", "P(usable | reject)"),
                   ("retention", "usable retention P(accept | usable)"), ("miss", "P(accept | unusable)"),
                   ("agreement", "agreement"), ("FA_faithful", "accept, robot/camera/object/ghost problem flagged by either annotator"),
                   ("FA_faithful_any", "accept, problem flagged by both annotators")):
        md.append(f"- {lab}: {fmt(main_rates[k])}")
    for k, v in sens.items():
        md.append(f"- sensitivity, {k}: FA {fmt(v['FA'])}; P(usable|reject) {fmt(v['FRr'])}")
    if "expected_unusable_in_release" in res:
        e = res["expected_unusable_in_release"]
        md.append(f"- expected unusable among {e['released_units']} released pairs: {e['estimate']} [{e['ci'][0]}, {e['ci'][1]}]")
    if "frame_coverage_of_release" in res:
        md.append(f"- share of this rule's release covered by the sampled frame (same video as the v8r pick): "
                  f"{100 * res['frame_coverage_of_release']:.1f}%")
    md += ["", "## Failure types among gate accepts (both annotators flag it)", ""]
    md += [f"- {q}: {fmt(v, False)}" for q, v in res["failure_types_among_accepts"].items()]
    for dn, d in res["by"].items():
        md += ["", f"## By {dn}", "", "| value | FA (unusable among accepts) | usable among rejects |", "|---|---|---|"]
        md += [f"| {v} | {fmt(x['FA'])} | {fmt(x['FRr'])} |" for v, x in d.items()]
    if "time" in res:
        t = res["time"]
        md += ["", f"Annotation time: median {t['median_s']} s, p90 {t['p90_s']} s per item; "
                   f"{t['projected_hours_per_annotator']} h per annotator for {len(sample)} items."]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
