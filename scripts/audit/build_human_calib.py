#!/usr/bin/env python3
"""Small human set that validates the model auditor: ~100 units drawn from the model-audit sample, stratified to
over-weight likely failures and motion cases (cells below, assigned in priority order, from gate information only;
the auditor's own answers are NOT used, so the calibration is not selected on auditor errors). One annotator labels
all of them; a stratified ~40 are double-labelled for inter-annotator kappa.

  cells (priority order)      n    why
  v9_flag   passed v8r, v9 preview rejects (ghost / temporal)    10  likely ghost-arm / temporal failures
  rej_motion  rejected, the motion check failed                  20  motion: the VLM-weak question
  rej_other   rejected by other checks                           10
  pass_rescued  passed after the VLM motion rescue               15  motion outside the applicability domain
  pass_out    passed, outside the domain or v7 fallback          20
  pass_partial  passed with a disabled check, inside             10
  pass_clean  passed, all checks applicable, inside              15

With --judges J1 J2 (after the model audit) two cells come first: judge_disagree (the judges disagree on usable or on
any failure answer; J2 only covers its subset) and j1_flags_accept (gate accepted, J1 says not usable: the likely
false accepts); the gate-only cells are scaled down to fill the rest.

weight = model-audit weight x (cell size in the model-audit sample / cell n), so weighted per-question
auditor-vs-human agreement projects onto the release.

    python scripts/audit/build_human_calib.py [--model-audit outputs/tmp/model_audit] [--out outputs/tmp/human_calib]
    # then clips: python scripts/audit/build_media.py --sample outputs/tmp/human_calib/sample.jsonl  (remote)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CELLS = [("v9_flag", 10), ("rej_motion", 20), ("rej_other", 10), ("pass_rescued", 15), ("pass_out", 20),
         ("pass_partial", 10), ("pass_clean", 15)]
MOTION_KEYS = {"motion_sym_pck03", "pck_0.05"}


FAIL = {"robot": {"different"}, "camera": {"different"}, "object": {"different"}, "ghost": {"yes"}, "edit": {"no"},
        "usable": {"no"}}


def judges_disagree(m1: dict, m2: dict) -> bool:
    """The two model judges disagree on usable, or on whether any question shows a failure."""
    if m1.get("usable") != m2.get("usable"):
        return True
    return any((m1.get(q) in f) != (m2.get(q) in f) for q, f in FAIL.items())


def cell(s: dict, disagree: set = frozenset(), flagged: set = frozenset()) -> str:
    if s["item"] in disagree:
        return "judge_disagree"
    if s["item"] in flagged and s["decision_v8r"] == "accepted":
        return "j1_flags_accept"
    v9 = s.get("v9_preview") or {}
    if s["decision_v8r"] == "accepted":
        if v9.get("status") == "rejected":
            return "v9_flag"
        if s["motion_rescue"] == "rescued":
            return "pass_rescued"
        if s.get("boundary") != [] or s["motion"] != "v8":
            return "pass_out"
        return "pass_partial" if s["skipped_v8r"] else "pass_clean"
    return "rej_motion" if MOTION_KEYS & set(s["failed_v8r"]) else "rej_other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-audit", default=str(REPO / "outputs/tmp/model_audit"))
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/human_calib"))
    ap.add_argument("--n-double", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--judges", nargs=2, default=None, metavar=("J1", "J2"),
                    help="model-audit label sets (labels_<J>.jsonl); their disagreements become the first cell")
    ap.add_argument("--judge2-dir", default=None, help="directory holding labels_<J2>.jsonl (default: --model-audit)")
    ap.add_argument("--n-disagree", type=int, default=35)
    ap.add_argument("--n-flagged", type=int, default=15)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    ma = [json.loads(x) for x in open(Path(args.model_audit) / "sample.jsonl")]
    v9 = Path(args.model_audit) / "decisions_v9.jsonl"
    if v9.exists():
        dec = {d["item"]: d["decision"] for d in map(json.loads, open(v9))}
        ma = [dict(s, v9_preview={"status": dec[s["item"]]}) if s["item"] in dec else s for s in ma]
    disagree, flagged, cells = set(), set(), list(CELLS)
    if args.judges:
        dirs = [Path(args.model_audit), Path(args.judge2_dir or args.model_audit)]
        L = [{d["item"]: d for d in map(json.loads, open(d / f"labels_{j}.jsonl"))} for d, j in zip(dirs, args.judges)]
        disagree = {i for i in L[0] if i in L[1] and judges_disagree(L[0][i], L[1][i])}
        flagged = {i for i, d in L[0].items() if d.get("usable") == "no"}
        rest = sum(n for _, n in CELLS)
        scale = (rest - args.n_disagree - args.n_flagged) / rest
        cells = [("judge_disagree", args.n_disagree), ("j1_flags_accept", args.n_flagged)] + \
                [(c, max(3, round(n * scale))) for c, n in CELLS]
    by = collections.defaultdict(list)
    for s in ma:
        by[cell(s, disagree, flagged)].append(s)
    picked = []
    for c, n in cells:
        pool = sorted(by[c], key=lambda s: hashlib.sha1(f"{args.seed}|{s['item']}".encode()).hexdigest())
        take = pool[:min(n, len(pool))]
        for s in take:
            picked.append(dict(s, calib_cell=c, calib_N=len(pool), calib_n=len(take),
                               calib_weight=s["weight"] * len(pool) / len(take)))
    # double-labelled subset: proportional per cell, at least 2 per cell
    tot = len(picked)
    dbl = set()
    for c, _ in cells:
        cs = [s["item"] for s in picked if s["calib_cell"] == c]
        k = min(len(cs), max(2, round(args.n_double * len(cs) / tot)))
        dbl |= set(rng.sample(cs, k))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in picked:
        s["double"] = s["item"] in dbl
    (out / "sample.jsonl").write_text("".join(json.dumps(s) + "\n" for s in picked))
    pub = [{"item": s["item"], "edit": s.get("edit") or "", "task": s["src"].get("task_sentence") or "",
            "media": f"media/{s['item']}.mp4", "double": s["double"]} for s in picked]
    (out / "items_public.json").write_text(json.dumps(sorted(pub, key=lambda x: x["item"]), indent=0, ensure_ascii=False))
    (out / "assignments.json").write_text(json.dumps(
        {"note": "annotator id -> 'all' | 'double'; ids not listed get 'default'", "default": "double", "A1": "all"}, indent=1))
    (out / "strata.json").write_text(json.dumps(
        {"seed": args.seed, "cells": {c: {"N_in_model_audit": len(by[c]), "n": sum(s['calib_cell'] == c for s in picked),
                                          "double": sum(s['calib_cell'] == c and s['double'] for s in picked)} for c, _ in cells},
         "total": len(picked), "double": len(dbl)}, indent=1))
    print(json.dumps(json.loads((out / "strata.json").read_text())["cells"]), len(picked), len(dbl))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
