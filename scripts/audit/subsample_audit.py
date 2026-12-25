#!/usr/bin/env python3
"""Token-budget subsample of the 1,000-unit model-audit draw (same seed, same strata).

Level 1 (primary judge): n_pass / n_rej units, allocated to the existing strata in proportion to their size in the
1,000-unit draw (largest remainder, at least 1 per stratum), drawn at random within each stratum.
weight = N_h_release / n'_h, so estimates still project onto the full release.

Level 2 (second judge): a subset of level 1 that over-weights borderline gate scores. Cells = decision x
{borderline, other}; borderline = VLM-rescued, or the smallest normalised distance of any scored check to its
threshold is in the lowest third of that decision's level-1 units. weight_j2 = weight x (cell size in level 1 /
cell n in level 2).

    python scripts/audit/subsample_audit.py --src outputs/tmp/model_audit --out outputs/tmp/model_audit400
Writes <out>/{sample.jsonl, items_public.json, strata.json, composition.md, sheets_meta.json, sheets -> src/sheets}
and <out>/j2/ (the level-2 subset, same layout) so model_audit.py prepare/instruct/collect work on either directory.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
from pathlib import Path

LOWER = {"obj_traj_err": "obj_traj_err", "view_err": "view"}
HIGHER = {"motion_sym_pck03": "motion_sym_pck03", "p_edit": "p_edit", "luma": "luma"}


def margin(s: dict) -> float:
    """Smallest |score - theta| / theta over the scored checks (0 = on the threshold)."""
    sc, th, out = s.get("scores") or {}, s.get("thresholds") or {}, []
    for k, t in list(LOWER.items()) + list(HIGHER.items()):
        v, theta = sc.get(k), (th.get(t) or {}).get("theta")
        if v is not None and theta:
            out.append(abs(v - theta) / theta)
    return min(out) if out else float("inf")


def alloc(sizes: dict, total: int) -> dict:
    tot = sum(sizes.values())
    raw = {k: total * v / tot for k, v in sizes.items()}
    n = {k: max(1, min(sizes[k], int(r))) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - int(raw[k]), reverse=True):
        if sum(n.values()) >= total:
            break
        if n[k] < sizes[k]:
            n[k] += 1
    return n


def write_dir(d: Path, rows: list, src: Path, public: dict, meta: dict, strata: dict, title: str, lines: list) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "sample.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    ids = {r["item"] for r in rows}
    (d / "items_public.json").write_text(json.dumps([public[i] for i in sorted(ids) if i in public], indent=0, ensure_ascii=False))
    (d / "sheets_meta.json").write_text(json.dumps({i: meta[i] for i in sorted(ids) if i in meta}, indent=0))
    (d / "strata.json").write_text(json.dumps(strata, indent=1))
    if not (d / "sheets").exists():
        os.symlink(src / "sheets", d / "sheets")
    (d / "composition.md").write_text(f"# {title}\n\n" + "\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pass", type=int, default=300)
    ap.add_argument("--n-rej", type=int, default=100)
    ap.add_argument("--j2-pass", type=int, default=100)
    ap.add_argument("--j2-rej", type=int, default=50)
    ap.add_argument("--j2-border-frac", type=float, default=0.6, help="share of each level-2 decision from the borderline cell")
    ap.add_argument("--seed", type=int, default=20261011)
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    S = [json.loads(x) for x in open(src / "sample.jsonl")]
    public = {x["item"]: x for x in json.loads((src / "items_public.json").read_text())}
    meta = json.loads((src / "sheets_meta.json").read_text())
    st_src = json.loads((src / "strata.json").read_text())

    by = collections.defaultdict(list)
    for s in S:
        by[s["stratum"]].append(s)
    n_new = {}
    for g, tot in (("pass", a.n_pass), ("rej", a.n_rej)):
        n_new.update(alloc({k: len(v) for k, v in by.items() if k.startswith(g + "|")}, tot))
    L1 = []
    for h in sorted(by):
        take = random.Random(f"{a.seed}:{h}").sample(sorted(by[h], key=lambda s: s["item"]), n_new[h])
        for s in take:
            L1.append(dict(s, n_h_1000=s["n_h"], weight_1000=s["weight"], n_h=n_new[h],
                           weight=s["N_h_release"] / n_new[h], weight_frame=s["N_h_frame"] / n_new[h],
                           gate_margin=round(margin(s), 4)))

    for g in ("pass", "rej"):
        rows = [r for r in L1 if r["stratum"].startswith(g + "|")]
        cut = sorted(r["gate_margin"] for r in rows)[len(rows) // 3]
        for r in rows:
            r["borderline"] = bool(r["gate_margin"] <= cut or r.get("motion_rescue") == "rescued")
    cells = collections.defaultdict(list)
    for r in L1:
        cells[(r["stratum"].split("|")[0], r["borderline"])].append(r)
    j2 = set()
    j2_n = {}
    for g, tot in (("pass", a.j2_pass), ("rej", a.j2_rej)):
        nb = min(len(cells[(g, True)]), round(tot * a.j2_border_frac))
        for b, n in ((True, nb), (False, tot - nb)):
            pool = sorted(cells[(g, b)], key=lambda s: s["item"])
            take = random.Random(f"{a.seed}:j2:{g}:{b}").sample(pool, min(n, len(pool)))
            j2_n[(g, b)] = (len(pool), len(take))
            j2 |= {r["item"] for r in take}
    for r in L1:
        N, n = j2_n[(r["stratum"].split("|")[0], r["borderline"])]
        r["in_j2"] = r["item"] in j2
        r["weight_j2"] = r["weight"] * N / n if r["in_j2"] else None

    strata = {"seed": a.seed, "source": str(src), "strata": {}}
    for h, v in st_src["strata"].items():
        if h in n_new:
            strata["strata"][h] = dict(v, n=n_new[h], n_1000=len(by[h]))
    strata["j2_cells"] = {f"{g}|{'borderline' if b else 'other'}": {"N_level1": N, "n": n} for (g, b), (N, n) in j2_n.items()}

    def comp(rows):
        c = collections.Counter
        return [f"- units: {len(rows)} (pass {sum(r['stratum'].startswith('pass') for r in rows)}, "
                f"rej {sum(r['stratum'].startswith('rej') for r in rows)}); sources {len({r['src'].get('source_id') or r['unit'].split('__')[0] for r in rows})}",
                f"- real/sim: {dict(c('real' if r['src'].get('real') else 'sim' for r in rows))}",
                f"- family: {dict(c(r['family'] for r in rows).most_common())}",
                f"- evidence group: {dict(c(r['evidence_group'] for r in rows).most_common())}",
                f"- borderline: {sum(r['borderline'] for r in rows)}",
                f"- collection: {dict(c(r['src'].get('domain') for r in rows).most_common())}"]

    write_dir(out, L1, src, public, meta, strata, f"Primary-judge sample ({len(L1)} units, subsampled from {len(S)})",
              comp(L1) + ["", f"strata: {len(n_new)}; weight = N_h_release / n_h (n_h per stratum in strata.json)"])
    L2 = [r for r in L1 if r["in_j2"]]
    write_dir(out / "j2", L2, src, public, meta, strata, f"Second-judge subset ({len(L2)} of {len(L1)})",
              comp(L2) + ["", "cells (decision x borderline): " + json.dumps(strata["j2_cells"])])
    print(json.dumps({"level1": len(L1), "level2": len(L2), "strata": len(n_new), "j2_cells": strata["j2_cells"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
