#!/usr/bin/env python3
"""Fresh held-out test of a frozen gate rule from model-judge labels (sample from build_fresh_sample.py).

    python scripts/audit/analyze_fresh.py --audit-dir outputs/tmp/v10/fresh300 [--j1 opus55 --j2 gpt56]

Judges: <audit>/labels_<j1>.jsonl on every item (weight), <audit>/j2/labels_<j2>.jsonl on the j2 subset
(weight_j2); consensus = both judges give the same yes/no on a j2 item. Main rates drop "unsure" (as on the dev
set, gate_v10_candidates.py); the strict / lenient bounds count unsure as unusable / usable.
Rules: v10k (decision_v10 in sample.jsonl: the sample was drawn under the rule now called v10k), the pre-registered
v10 = v10k without the keep check (v10k rejects whose only failed check is v9_keep_lpips_black become accepts), and
v9 / v8r decisions on the same
videos (decisions_<r>.jsonl). Weights are N_h/n_h of the v10 strata, so v9 / v8r rates are on the v10-picked
attempt of each unit and over the v10 sampling frame. Writes <audit>/fresh_analysis.{json,md}.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_audit as AA  # noqa: E402

KEEP = "v9_keep_lpips_black"


def jl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def decisions(audit: Path, S: list) -> dict:
    out = {"v10": {s["item"]: ("accepted" if s["decision_v10"] == "rejected" and s["failed_v10"] == [KEEP]
                               else s["decision_v10"]) for s in S},
           "v10k": {s["item"]: s["decision_v10"] for s in S}}
    for r in ("v9", "v8r"):
        p = audit / f"decisions_{r}.jsonl"
        if p.exists():
            out[r] = {d["item"]: d["decision"] for d in jl(p)}
    return out


def rows_for(S, dec, lab, wkey, mode):
    rows = []
    for s in S:
        u = lab.get(s["item"])
        if u is None or s.get(wkey) is None:
            continue
        if u == "unsure":
            if mode == "main":
                continue
            u = "no" if mode == "strict" else "yes"
        rows.append({"w": s[wkey], "decision": dec[s["item"]], "usable": u})
    return rows


def block(rows) -> dict:
    acc = lambda r: r["decision"] == "accepted"  # noqa: E731
    return {"FA": AA.rate(rows, acc, lambda r: r["usable"] == "no"),
            "FRr": AA.rate(rows, lambda r: not acc(r), lambda r: r["usable"] == "yes"),
            "retention": AA.rate(rows, lambda r: r["usable"] == "yes", acc)}


def wfa(rows, dec):
    sw = sum(w for i, w, u in rows if dec[i] == "accepted")
    return sum(w for i, w, u in rows if dec[i] == "accepted" and u == "no") / sw if sw else float("nan")


def paired(S, da, db, lab, wkey, reps=2000, seed=0) -> dict:
    """Weighted FA(da) - FA(db) on the same items, stratified bootstrap 95% CI and P(diff >= 0)."""
    by = collections.defaultdict(list)
    for s in S:
        if lab.get(s["item"]) in ("yes", "no") and s.get(wkey) is not None:
            by[s["stratum"] if wkey == "weight" else s["stratum"].split("|")[0]].append((s["item"], s[wkey], lab[s["item"]]))
    allr = [r for v in by.values() for r in v]
    d0 = wfa(allr, da) - wfa(allr, db)
    rng, ds = random.Random(seed), []
    for _ in range(reps):
        rr = [v[rng.randrange(len(v))] for v in by.values() for _ in v]
        ds.append(wfa(rr, da) - wfa(rr, db))
    ds = sorted(x for x in ds if x == x)
    return {"dFA": d0, "ci": [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]],
            "p_ge0": sum(x >= 0 for x in ds) / len(ds)}


def pc(r, key="FA"):
    x = r[key]
    if x.get("p_w") is None:
        return "–"
    return f"{100 * x['p_w']:.1f} [{100 * x['ci_w'][0]:.0f}, {100 * x['ci_w'][1]:.0f}] ({x['k']}/{x['n']})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--j1", default="opus55")
    ap.add_argument("--j2", default="gpt56")
    ap.add_argument("--released", type=int, default=19612, help="units released by the frozen rule (main)")
    a = ap.parse_args()
    audit = Path(a.audit_dir)
    S = jl(audit / "sample.jsonl")
    j2s = {s["item"]: s for s in jl(audit / "j2" / "sample.jsonl")}
    for s in S:
        s["weight_j2"] = j2s[s["item"]]["weight_j2"] if s["item"] in j2s else None
    L1 = {d["item"]: d["usable"] for d in jl(audit / f"labels_{a.j1}.jsonl")}
    L2 = {d["item"]: d["usable"] for d in jl(audit / "j2" / f"labels_{a.j2}.jsonl")}
    L1s = {k: v for k, v in L1.items() if k in L2}
    LC = {k: (v if v == L2[k] else "unsure") for k, v in L1s.items()}
    judges = {a.j1: (L1, "weight"), a.j2: (L2, "weight_j2"), f"{a.j1}_on_j2": (L1s, "weight_j2"),
              "consensus": (LC, "weight_j2")}
    D = decisions(audit, S)
    res = {"audit_dir": str(audit), "n_items": len(S), "n_j2": len(L2),
           "label_counts": {a.j1: dict(collections.Counter(L1.values())), a.j2: dict(collections.Counter(L2.values()))},
           "agreement_j2": {"agree": sum(L1[k] == L2[k] for k in L2), "n": len(L2)},
           "decisions": {r: dict(collections.Counter(d.values())) for r, d in D.items()}, "rules": {}}
    for r, dec in D.items():
        res["rules"][r] = {j: {m: block(rows_for(S, dec, lab, wk, m)) for m in ("main", "strict", "lenient")}
                           for j, (lab, wk) in judges.items()}
    # failure modes among v10 accepts judged unusable by j1
    bad = [s for s in S if D["v10"][s["item"]] == "accepted" and L1.get(s["item"]) == "no"]
    lab_full = {d["item"]: d for d in jl(audit / f"labels_{a.j1}.jsonl")}
    fm = collections.Counter()
    for s in bad:
        d = lab_full[s["item"]]
        fm["|".join(q for q in ("robot", "camera", "object", "ghost", "edit") if d.get(q) in AA.BAD[q]) or "other"] += 1
    res["v10_FA_failure_modes_" + a.j1] = dict(fm.most_common())
    res["v10_FA_by_family_" + a.j1] = {}
    for fam in sorted({s["family"] for s in S}):
        rows = [{"w": s["weight"], "decision": D["v10"][s["item"]], "usable": L1[s["item"]]} for s in S
                if s["family"] == fam and L1.get(s["item"]) in ("yes", "no")]
        res["v10_FA_by_family_" + a.j1][fam] = block(rows)["FA"]
    res["paired_dFA_bootstrap"] = {j: {r: paired(S, D["v10"], D[r], lab, wk) for r in D if r != "v10"}
                                   for j, (lab, wk) in judges.items()}
    fa = res["rules"]["v10"][a.j1]["main"]["FA"]
    res["expected_unusable_in_release_" + a.j1] = [round(a.released * x) for x in (fa["p_w"], *fa["ci_w"])]
    (audit / "fresh_analysis.json").write_text(json.dumps(res, indent=1))

    md = [f"# Fresh held-out test ({audit.name})", "",
          f"{len(S)} units ({res['decisions']['v10']}), {len(L2)} also judged by {a.j2}. Model judges, frozen prompt v3; "
          "weighted = design-weighted onto the v10 release (Wilson CI on Kish n_eff). Unsure dropped in main rates.", "",
          f"Labels: {res['label_counts']}; {a.j1}/{a.j2} usable agreement {res['agreement_j2']['agree']}/{len(L2)}.", "",
          "## Weighted FA = P(unusable | accept), % [95% CI] (k/n)", "",
          "| rule | " + " | ".join(judges) + f" | {a.j1} strict–lenient |", "|---" * (len(judges) + 2) + "|"]
    for r in D:
        R = res["rules"][r]
        st, le = R[a.j1]["strict"]["FA"], R[a.j1]["lenient"]["FA"]
        md.append(f"| {r} | " + " | ".join(pc(R[j]["main"]) for j in judges) +
                  f" | {100 * le['p_w']:.1f}–{100 * st['p_w']:.1f} |")
    md += ["", "Paired weighted FA difference v10 − rule, pp [stratified bootstrap 95% CI] (P(diff ≥ 0)):", "",
           "| vs | " + " | ".join(judges) + " |", "|---" * (len(judges) + 1) + "|"]
    for r in D:
        if r != "v10":
            md.append(f"| {r} | " + " | ".join(
                "{:+.1f} [{:+.1f}, {:+.1f}] ({:.2f})".format(100 * x["dFA"], 100 * x["ci"][0], 100 * x["ci"][1],
                                                         x["p_ge0"])
                for x in (res["paired_dFA_bootstrap"][j][r] for j in judges)) + " |")
    md += ["", "## Weighted FRr = P(usable | reject) and retention = P(accept | usable)", "",
           "| rule | judge | FRr | retention |", "|---|---|---|---|"]
    for r in D:
        for j in judges:
            R = res["rules"][r][j]["main"]
            md.append(f"| {r} | {j} | {pc(R, 'FRr')} | {pc(R, 'retention')} |")
    md += ["", f"v10 accepts judged unusable by {a.j1}, by failed question: {res['v10_FA_failure_modes_' + a.j1]}", "",
           f"Expected unusable units in the v10 release ({a.released}) under {a.j1}: "
           f"{res['expected_unusable_in_release_' + a.j1][0]} [{res['expected_unusable_in_release_' + a.j1][1]}, "
           f"{res['expected_unusable_in_release_' + a.j1][2]}]", "",
           f"v10 FA by family ({a.j1}): " + "; ".join(f"{f} {pc({'FA': x})}" for f, x in
                                                     res["v10_FA_by_family_" + a.j1].items())]
    (audit / "fresh_analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
