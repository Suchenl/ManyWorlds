#!/usr/bin/env python3
"""gen_v2 vs gen_v1 smoke on the same requests: release rate and failing checks per collection / family, from the
v11 gates of the two workspaces (newsrc: run h3_sv_turbo = gen_v2; newsrc_g1: the same requests without the
profile clauses), restricted to the smoke sources and to units scored in both.

    python scripts/dataset/newsrc_smoke_compare.py [--w <newsrc>] [--w1 <newsrc_g1>] [--out <md>]
"""

from __future__ import annotations
import os

import argparse
import collections
import json
from pathlib import Path

GROUP = {"coin-g1": "coin-unitree-g1", "coin-lejurobot": "coin-leju-kuavo4", "coin-galbot": "coin-galbot-g1",
         "coin-airbot": "coin-airbot-mmk2", "yam-": "yam-bimanual"}


def group(unit: str) -> str:
    return next((g for k, g in GROUP.items() if unit.startswith(k)), "?")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", default=os.path.expandvars("${MANYWORLDS_OUTPUT}/newsrc"))
    ap.add_argument("--w1", default=os.path.expandvars("${MANYWORLDS_OUTPUT}/newsrc_g1"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    smoke = set(Path(a.w, "smoke_ids.txt").read_text().split())
    gates = {}
    for name, w in (("gen_v2", a.w), ("gen_v1", a.w1)):
        rows = [json.loads(l) for l in open(Path(w, "gate_v11.jsonl")) if l.strip()]
        gates[name] = {r["unit"]: r for r in rows if r["unit"].split("__")[0] in smoke and r["attempt"] == 0}
    both = sorted(u for u in gates["gen_v2"] if u in gates["gen_v1"]
                  and gates["gen_v2"][u]["status"] != "unscored" and gates["gen_v1"][u]["status"] != "unscored")
    lines = [f"units scored in both: {len(both)} (unscored v2 {sum(r['status'] == 'unscored' for r in gates['gen_v2'].values())}, "
             f"v1 {sum(r['status'] == 'unscored' for r in gates['gen_v1'].values())})", "",
             "| collection | n | gen_v1 released | gen_v2 released | v2 only | v1 only | gen_v1 fails | gen_v2 fails |",
             "|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    by = collections.defaultdict(list)
    for u in both:
        by[group(u)].append(u)
    for g in sorted(by) + ["all"]:
        us = both if g == "all" else by[g]
        acc = {p: sum(gates[p][u]["status"] == "accepted" for u in us) for p in gates}
        only2 = sum(gates["gen_v2"][u]["status"] == "accepted" and gates["gen_v1"][u]["status"] != "accepted" for u in us)
        only1 = sum(gates["gen_v1"][u]["status"] == "accepted" and gates["gen_v2"][u]["status"] != "accepted" for u in us)
        fails = {p: collections.Counter(k for u in us for k in gates[p][u]["failed"]) for p in gates}
        fmt = lambda c: ", ".join(f"{k} {v}" for k, v in c.most_common(4)) or "-"  # noqa: E731
        lines.append(f"| {g} | {len(us)} | {acc['gen_v1']} ({acc['gen_v1'] / max(1, len(us)):.0%}) | "
                     f"{acc['gen_v2']} ({acc['gen_v2'] / max(1, len(us)):.0%}) | {only2} | {only1} | "
                     f"{fmt(fails['gen_v1'])} | {fmt(fails['gen_v2'])} |")
    lines += ["", "| family/variant | n | gen_v1 released | gen_v2 released |", "|---|---|---|---|"]
    fv = collections.defaultdict(list)
    for u in both:
        r = gates["gen_v2"][u]
        fv[f"{r['family']}/{r['variant']}"].append(u)
    for k in sorted(fv):
        us = fv[k]
        lines.append(f"| {k} | {len(us)} | {sum(gates['gen_v1'][u]['status'] == 'accepted' for u in us)} | "
                     f"{sum(gates['gen_v2'][u]['status'] == 'accepted' for u in us)} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
