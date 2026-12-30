#!/usr/bin/env python3
"""FRESH held-out test sample for a frozen gate (default v10): drawn AFTER the rule was frozen, from the final release
pick file of that rule, excluding every unit whose SOURCE trajectory appears in any development / reporting set —
build_audit_sample.EXCLUDE_FILES / EXCLUDE_TREES (eye120 + pck24 + production labels, ghost and exposure labels, Sec. 4
references, ghost bench, hero / gallery picks, paper and project page) plus every model-audit / human-calibration draw
(EXTRA_EXCLUDE: the 400 development units of the v10 design, the 1,000-unit draw they came from, the calibration sets).

Design (fixed seed): accepted strata = sim/real x family x motion domain (in/out of the motion-check applicability
domain, from the coverage scan); rejected strata = sim/real x family. n_h ~ sqrt(N_h) (build_audit_sample.allocate),
systematic within stratum (collection, skipped pattern, motion source spread). weight = N_h / n_h with N_h over the
FULL release of the rule (excluded sources included). Second judge: a random subset per decision (j2_pass / j2_rej),
weight_j2 = weight x n_decision / n_decision_j2.

    python scripts/audit/build_fresh_sample.py --pick <W>/tmp/gate_v10_all.jsonl --out outputs/tmp/v10/fresh300

Writes <out>/{sample.jsonl, items_public.json, strata.json, exclusions.json, composition.md} and <out>/j2/ (same
layout; sheets symlinked) so build_contact_sheets.py and model_audit.py work on either directory.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bas", HERE / "build_audit_sample.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
T = B.T
EXTRA_EXCLUDE = [T / "model_audit400/sample.jsonl", T / "model_audit/sample.jsonl", T / "human_calib400/sample.jsonl",
                 T / "human_calib/sample.jsonl", T / "audit/sample.jsonl", T / "v10/dev_table.jsonl"]


def stratum(r: dict, src: dict, boundary, leak_key=None) -> str:
    st = "real" if src.get("real") else "sim"
    if r["status"] == "accepted":
        return f"pass|{st}|{r['family']}|{'in' if boundary == [] else 'out'}"
    if leak_key and r.get("failed") == [leak_key]:
        return f"leak|{st}|{r['family']}"
    return f"rej|{st}|{r['family']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", default=str(B.W / "tmp/gate_v10_all.jsonl"))
    ap.add_argument("--rule", default="v10")
    ap.add_argument("--scan", default=str(T / "coverage/scan_v8r.jsonl"))
    ap.add_argument("--out", default=str(T / "v10/fresh300"))
    ap.add_argument("--n-pass", type=int, default=225)
    ap.add_argument("--n-rej", type=int, default=75)
    ap.add_argument("--j2-pass", type=int, default=67)
    ap.add_argument("--j2-rej", type=int, default=33)
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--leak-key", default=None,
                    help="rejects whose only failed check is this key form their own 'leak' strata (oversampled)")
    ap.add_argument("--n-leak", type=int, default=0)
    ap.add_argument("--j2-leak", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[], help="more label-set files whose source trajectories are excluded")
    ap.add_argument("--prefix", default="f", help="item id prefix")
    a = ap.parse_args()
    out = Path(a.out).absolute()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    scan = {}
    for line in open(a.scan):
        r = json.loads(line)
        scan[r["unit"]] = {"src": r["src"], "boundary": r.get("boundary"), "domain": r["src"].get("domain")}
    pick = [json.loads(x) for x in open(a.pick)]
    scored = [r for r in pick if r["status"] in ("accepted", "rejected") and r["unit"] in scan]
    ex_units, per_file = B.excluded_units()
    for f in EXTRA_EXCLUDE + [Path(x).absolute() for x in a.exclude]:
        if f.exists():
            found = {m.group(0) for m in B.UNIT_RE.finditer(f.read_text(errors="ignore"))}
            per_file[str(f.relative_to(B.REPO) if f.is_relative_to(B.REPO) else f)] = len(found)
            ex_units |= found
    ex_src = {B.src_id(u) for u in ex_units}
    for r in scored:
        s = scan[r["unit"]]
        r["src"], r["boundary"] = s["src"], s["boundary"]
        r["_stratum"] = stratum(r, s["src"], s["boundary"], a.leak_key)
    frame = [r for r in scored if B.src_id(r["unit"]) not in ex_src]
    N_rel = collections.Counter(r["_stratum"] for r in scored)
    by = collections.defaultdict(list)
    for r in frame:
        by[r["_stratum"]].append(r)
    alloc = {**B.allocate({k: len(v) for k, v in by.items() if k.startswith("pass")}, a.n_pass),
             **B.allocate({k: len(v) for k, v in by.items() if k.startswith("rej")}, a.n_rej),
             **(B.allocate({k: len(v) for k, v in by.items() if k.startswith("leak")}, a.n_leak) if a.n_leak else {})}
    texts = B.edit_texts()
    sample = []
    for k in sorted(alloc):
        for r in B.systematic(by[k], alloc[k], rng, a.seed):
            sample.append({
                "item": a.prefix + B.h(a.seed, r["run"], r["unit"])[:10], "unit": r["unit"], "run": r["run"],
                "attempt": r["attempt"], "family": r["family"], "variant": r["variant"],
                "request_source": r.get("request_source"), "stratum": k, "evidence_group": k.split("|")[-1],
                "N_h_release": N_rel[k], "N_h_frame": len(by[k]), "n_h": alloc[k], "weight": N_rel[k] / alloc[k],
                f"decision_{a.rule}": r["status"], f"failed_{a.rule}": r.get("failed"),
                f"skipped_{a.rule}": r.get("skipped"), "motion": r.get("motion"),
                "motion_rescue": r.get("motion_rescue"), "boundary": r["boundary"], "src": r["src"],
                **texts.get(r["unit"], {}), "gen_dir": str(B.W / "generations" / r["run"] / r["unit"])})
    assert len({s["item"] for s in sample}) == len(sample)
    # second judge: random subset per decision
    j2 = set()
    j2_n = {}
    for g, n in (("pass", a.j2_pass), ("rej", a.j2_rej), ("leak", a.j2_leak)):
        pool = sorted((s for s in sample if s["stratum"].startswith(g + "|")), key=lambda s: s["item"])
        take = random.Random(f"{a.seed}:j2:{g}").sample(pool, min(n, len(pool)))
        j2_n[g] = (len(pool), len(take))
        j2 |= {s["item"] for s in take}
    for s in sample:
        N, n = j2_n[s["stratum"].split("|")[0]]
        s["in_j2"] = s["item"] in j2
        s["weight_j2"] = s["weight"] * N / n if s["in_j2"] else None

    def write(d: Path, rows: list, title: str):
        d.mkdir(parents=True, exist_ok=True)
        (d / "sample.jsonl").write_text("".join(json.dumps(s) + "\n" for s in rows))
        pub = [{"item": s["item"], "edit": s.get("edit") or "", "task": s["src"].get("task_sentence") or ""} for s in rows]
        (d / "items_public.json").write_text(json.dumps(sorted(pub, key=lambda x: x["item"]), indent=0,
                                                        ensure_ascii=False))
        c = collections.Counter
        md = [f"# {title} (seed {a.seed}; rule {a.rule}; pick {a.pick})", "",
              f"Frame: {len(frame)} of {len(scored)} scored units after excluding {len(ex_src)} source trajectories.",
              f"Sample: {sum(s['stratum'].startswith('pass') for s in rows)} accepted + "
              f"{sum(s['stratum'].startswith('rej') for s in rows)} rejected"
              + (f" + {sum(s['stratum'].startswith('leak') for s in rows)} leak-only rejected" if a.n_leak else "")
              + f" = {len(rows)} videos, "
              f"{len({B.src_id(s['unit']) for s in rows})} distinct source trajectories.", "",
              f"- real/sim: {dict(c('real' if s['src'].get('real') else 'sim' for s in rows))}",
              f"- family: {dict(c(s['family'] for s in rows).most_common())}",
              f"- collection: {dict(c(s['src'].get('domain') for s in rows).most_common())}",
              f"- motion domain (accepts): {dict(c(s['evidence_group'] for s in rows if s['stratum'].startswith('pass')))}"]
        (d / "composition.md").write_text("\n".join(md) + "\n")

    write(out, sample, "Fresh held-out test sample")
    write(out / "j2", [s for s in sample if s["in_j2"]], "Fresh held-out test, second-judge subset")
    if not (out / "j2" / "sheets").exists():
        os.symlink(out / "sheets", out / "j2" / "sheets")
    (out / "strata.json").write_text(json.dumps(
        {"seed": a.seed, "rule": a.rule, "pick": a.pick, "n_pass": a.n_pass, "n_rej": a.n_rej, "n_leak": a.n_leak,
         "leak_key": a.leak_key, "exclude_extra": a.exclude,
         "release_scored": len(scored), "frame": len(frame), "j2_cells": {g: {"N": N, "n": n} for g, (N, n) in j2_n.items()},
         "strata": {k: {"N_release": N_rel[k], "N_frame": len(by.get(k, [])), "n": alloc.get(k, 0)}
                    for k in sorted(set(N_rel) | set(by))}}, indent=1))
    (out / "exclusions.json").write_text(json.dumps(
        {"rule": "exclude every unit whose source trajectory appears in any listed file", "units_found": len(ex_units),
         "sources_excluded": len(ex_src), "release_units_excluded": len(scored) - len(frame), "files": per_file,
         "sources": sorted(ex_src)}, indent=1))
    print(json.dumps({"sample": len(sample), "j2": len(j2), "frame": len(frame), "scored": len(scored),
                      "sources_excluded": len(ex_src), "strata": len(alloc)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
