#!/usr/bin/env python3
"""Held-out stratified sample for the human audit of the release gate (paper Supp. F; review weaknesses 1 and 3).

Frame: the units of the v8r release pick file that the gate scored (accepted or rejected), minus every unit whose
SOURCE trajectory appears in any development / reporting set (EXCLUDE_FILES: the 120 eye-labelled videos, the
pck24 / production-sample / flip labels, ghost and exposure labels, Sec. 4 reference and ghost-bench units, hero /
gallery candidates, and every unit named in the paper sources or on the project page). Excluding whole source
trajectories, not just units, keeps the audit out-of-sample even for other edits of the same clip.

Design (fixed seed):
  passed   strata = sim/real x edit family x evidence group, evidence group =
           in_clean | in_partial | out_clean | out_partial | out_rescued
           (in/out = motion applicability domain, release/gate._rescue boundary; partial = at least one gate check
           skipped / disabled; rescued = motion reject overturned by the VLM rescue)
  rejected strata = sim/real x edit family x in/out domain
  allocation n_h ~ sqrt(N_h) (min 1 per non-empty stratum, largest remainder), which over-samples the rare
  strata; inside a stratum, systematic sampling over units sorted by (collection, skipped pattern, motion source,
  hashed unit), so collections and disabled-check patterns are spread. weight = N_h / n_h with N_h counted over the
  FULL release (excluded sources included), so weighted means project onto the whole release.

    python scripts/audit/build_audit_sample.py [--scan outputs/tmp/coverage/scan_v8r.jsonl] [--n-pass 240 --n-rej 60]

Writes <out>/sample.jsonl (the KEY: decisions + per-check scores; never served), strata.json, exclusions.json,
composition.md, and items_public.json (what the label page sees: item id, edit text, task; no gate information).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
T = REPO / "outputs/tmp"
UNIT_RE = re.compile(r"([A-Za-z0-9_.\-]+)__(lighting|material|clutter|robot_appearance|object|scene)_(mild|moderate|strong)")
EXCLUDE_FILES = [
    *(T / "kp_redesign" / f for f in ("eye_eye120.json", "eye_pck24.json", "eye_prodsample.json", "prod_sample.json",
                                      "flips.json", "labels_pck24.json", "labels_prod_agent.json", "flip_verdicts.json")),
    *(T / "ghost" / f for f in ("labels.json", "labels2.json", "sample.jsonl", "sample2.jsonl", "probe.jsonl",
                                "probe_q38.jsonl", "probe_q38b.jsonl", "geo_diff_sample.jsonl", "geo_sam_sample.jsonl",
                                "vlm_q38_sample.jsonl", "vlm_vl32_sample.jsonl")),
    T / "gatev9/exposure_labels.jsonl",
    T / "v9_paper_numbers/sec4_units.jsonl", T / "v9_paper_numbers/ghost_bench.jsonl",
    T / "hero_more/cands.json", T / "hero_more/cands_franka.json", T / "calib_table.json",
]
EXCLUDE_TREES = [REPO / "assets/paper", REPO / "project_page"]
TEXT_EXT = {".json", ".jsonl", ".tex", ".html", ".md", ".py", ".js", ".csv", ".txt", ".yaml", ".yml"}
SKIP_DIRS = {"node_modules", "dist", ".git", "__pycache__"}
GROUPS = ("in_clean", "in_partial", "out_clean", "out_partial", "out_rescued")


def h(*xs) -> str:
    return hashlib.sha1("|".join(map(str, xs)).encode()).hexdigest()


def excluded_units() -> tuple[set, dict]:
    units, per_file = set(), {}
    files = [f for f in EXCLUDE_FILES if f.exists()]
    for root in EXCLUDE_TREES:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in SKIP_DIRS]
            files += [Path(dp) / f for f in fns if Path(f).suffix in TEXT_EXT]
    for f in files:
        try:
            if f.stat().st_size > 50_000_000:
                continue
            found = {m.group(0) for m in UNIT_RE.finditer(f.read_text(errors="ignore"))}
        except OSError:
            continue
        found = {u.rsplit("/", 1)[-1] for u in found}
        if found:
            per_file[str(f.relative_to(REPO) if f.is_relative_to(REPO) else f)] = len(found)
            units |= found
    return units, per_file


def src_id(unit: str) -> str:
    return unit.split("__")[0]


def evidence_group(r: dict) -> str:
    inside = r.get("boundary") == []
    if r.get("motion_rescue") == "rescued":
        return "out_rescued"
    return ("in_" if inside else "out_") + ("partial" if r.get("skipped") else "clean")


def stratum(r: dict) -> str:
    st = "real" if r["src"].get("real") else "sim"
    if r["decision"] == "accepted":
        return f"pass|{st}|{r['family']}|{evidence_group(r)}"
    return f"rej|{st}|{r['family']}|{'in' if r.get('boundary') == [] else 'out'}"


def allocate(sizes: dict, n: int) -> dict:
    keys = [k for k, v in sizes.items() if v > 0]
    if n < len(keys):
        raise SystemExit(f"budget {n} < {len(keys)} non-empty strata")
    alloc = {k: 1 for k in keys}
    rest = n - len(keys)
    sq = {k: math.sqrt(sizes[k]) for k in keys}
    tot = sum(sq.values())
    want = {k: rest * sq[k] / tot for k in keys}
    for k in keys:
        alloc[k] += int(want[k])
    left = n - sum(alloc.values())
    for k in sorted(keys, key=lambda k: -(want[k] - int(want[k]))):
        if left <= 0:
            break
        alloc[k] += 1
        left -= 1
    over = 0
    for k in keys:
        if alloc[k] > sizes[k]:
            over += alloc[k] - sizes[k]
            alloc[k] = sizes[k]
    while over:
        room = [k for k in keys if alloc[k] < sizes[k]]
        if not room:
            break
        k = max(room, key=lambda k: sizes[k] / alloc[k])
        alloc[k] += 1
        over -= 1
    return alloc


def systematic(units: list, n: int, rng: random.Random, seed: int) -> list:
    order = sorted(units, key=lambda r: (r["src"].get("domain") or "", "+".join(sorted(r.get("skipped") or [])),
                                         r.get("motion") or "", h(seed, r["unit"])))
    step = len(order) / n
    start = rng.uniform(0, step)
    return [order[min(int(start + k * step), len(order) - 1)] for k in range(n)]


def edit_texts() -> dict:
    out = {}
    for m in (W / "manifest_v3_new.jsonl", W / "tmp/manifest_nonrisky.jsonl", W / "manifest_pf.jsonl"):
        if not m.exists():
            continue
        for line in open(m):
            if not line.strip():
                continue
            r = json.loads(line)
            u = r.get("unit_id") or f"{r['source_id']}__{r['request_id']}"
            t = r.get("text") or ""
            t = re.split(r" The result must look like| Keep the robot", t)[0].strip()
            out[u] = {"edit": t, "fidelity_question": r.get("fidelity_question")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", default=str(T / "coverage/scan_v8r.jsonl"))
    ap.add_argument("--out", default=str(T / "audit"))
    ap.add_argument("--n-pass", type=int, default=240)
    ap.add_argument("--n-rej", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261011)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    scan = [json.loads(x) for x in open(args.scan)]
    scored = [r for r in scan if r["decision"] in ("accepted", "rejected") and "error" not in r]
    ex_units, per_file = excluded_units()
    ex_src = {src_id(u) for u in ex_units}
    frame = [r for r in scored if src_id(r["unit"]) not in ex_src]

    N_rel = collections.Counter(stratum(r) for r in scored)
    by = collections.defaultdict(list)
    for r in frame:
        by[stratum(r)].append(r)
    alloc = {**allocate({k: len(v) for k, v in by.items() if k.startswith("pass")}, args.n_pass),
             **allocate({k: len(v) for k, v in by.items() if k.startswith("rej")}, args.n_rej)}

    texts = edit_texts()
    sample = []
    for k in sorted(alloc):
        for r in systematic(by[k], alloc[k], rng, args.seed):
            sample.append({
                "item": "a" + h(args.seed, r["run"], r["unit"])[:10], "unit": r["unit"], "run": r["run"],
                "attempt": r["attempt"], "family": r["family"], "variant": r["variant"],
                "request_source": r["request_source"], "stratum": k, "evidence_group": evidence_group(r),
                "N_h_release": N_rel[k], "N_h_frame": len(by[k]), "n_h": alloc[k],
                "weight": N_rel[k] / alloc[k], "weight_frame": len(by[k]) / alloc[k],
                "decision_v8r": r["decision"], "failed_v8r": r["failed"], "skipped_v8r": r["skipped"],
                "motion": r["motion"], "motion_rescue": r["motion_rescue"], "boundary": r["boundary"],
                "view_mode": r["view_mode"], "scores": r["scores"], "thresholds": r["thresholds"],
                "v9_preview": r.get("v9_preview"), "src": r["src"], **texts.get(r["unit"], {}),
                "gen_dir": str(W / "generations" / r["run"] / r["unit"])})
    assert len({s["item"] for s in sample}) == len(sample)
    with open(out / "sample.jsonl", "w") as fh:
        for s in sample:
            fh.write(json.dumps(s) + "\n")
    pub = [{"item": s["item"], "edit": s.get("edit") or "", "task": s["src"].get("task_sentence") or "",
            "media": f"media/{s['item']}.mp4"} for s in sample]
    (out / "items_public.json").write_text(json.dumps(sorted(pub, key=lambda x: x["item"]), indent=0, ensure_ascii=False))
    (out / "strata.json").write_text(json.dumps(
        {"seed": args.seed, "scan": args.scan, "n_pass": args.n_pass, "n_rej": args.n_rej,
         "release_scored": len(scored), "frame": len(frame),
         "strata": {k: {"N_release": N_rel[k], "N_frame": len(by.get(k, [])), "n": alloc.get(k, 0)}
                    for k in sorted(set(N_rel) | set(by))}}, indent=1))
    (out / "exclusions.json").write_text(json.dumps(
        {"rule": "exclude every unit whose source trajectory appears in any listed file",
         "units_found": len(ex_units), "sources_excluded": len(ex_src),
         "release_units_excluded": len(scored) - len(frame), "files": per_file,
         "sources": sorted(ex_src)}, indent=1))

    def tab(key):
        c = collections.Counter((key(s), s["decision_v8r"]) for s in sample)
        rows = sorted({k for k, _ in c})
        return "\n".join(f"| {k} | {c[(k, 'accepted')]} | {c[(k, 'rejected')]} |" for k in rows)
    md = [f"# Human-audit sample (seed {args.seed})", "",
          f"Frame: {len(frame)} of {len(scored)} scored v8r units after excluding {len(ex_src)} source trajectories "
          f"({len(scored) - len(frame)} units) that appear in development / reporting sets.",
          f"Sample: {sum(s['decision_v8r'] == 'accepted' for s in sample)} gate-passed + "
          f"{sum(s['decision_v8r'] == 'rejected' for s in sample)} gate-rejected = {len(sample)} videos, "
          f"{len({src_id(s['unit']) for s in sample})} distinct source trajectories.", ""]
    for name, key in (("source type", lambda s: "real" if s["src"].get("real") else "sim"),
                      ("collection", lambda s: s["src"].get("domain")), ("family", lambda s: s["family"]),
                      ("motion domain", lambda s: "in" if s["boundary"] == [] else "out"),
                      ("evidence group", lambda s: s["evidence_group"]),
                      ("VLM rescue", lambda s: s["motion_rescue"]), ("motion source", lambda s: s["motion"]),
                      ("disabled checks", lambda s: "+".join(sorted(s["skipped_v8r"])) or "none"),
                      ("attempt", lambda s: s["attempt"])):
        md += [f"## {name}", "", "| value | passed | rejected |", "|---|---:|---:|", tab(key), ""]
    (out / "composition.md").write_text("\n".join(md))
    print("\n".join(md[:5]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
