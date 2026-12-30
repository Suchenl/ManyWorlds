#!/usr/bin/env python3
"""Seed-paired policy table: every arm on the identical (task, training seed, test env seed) episodes.

Reads per-episode outcomes from <W_POL>/eval_logs/<task>/<arm>-s<seed>/mw_eval_<setting>*_ddim10*.log
(chunked, retried and *_fill logs; an original episode wins over a fill of the same env seed), keeps only
episodes present for every arm, and writes a table.json with the same cell schema as agg_e4_final
(success, k, n, ci95, per_seed, vs_src). Missing episodes are listed; fill them before freezing.

    python scripts/policy/paired_seed_table.py --out ddim10_eval_monitor/agg_paired_20261028
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
from pathlib import Path

W = Path(os.environ.get("MW_POL", os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt")))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RATE = re.compile(r"Success rate:\s*(\d+)/(\d+).*?current seed:\s*(\d+)")
LOG = re.compile(r"mw_eval_([a-z0-9]+)(?:\.c\d+-\d+)?_ddim10(_[a-z0-9_]+)?\.log$")
TASKS = ["beat_block_hammer", "click_bell", "lift_pot", "pick_dual_bottles"]
SETTINGS = ["clean", "light", "randomized", "e5bg", "e5light", "e5app"]
# paper arm key -> eval_logs arm directory
ARMS = {"src": "src", "aug": "aug_v11", "augp": "augp_v11", "mwu_e4": "mwu_e4", "mwv": "mwv_v11",
        "mwaug": "mwaug_v11"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def episodes() -> dict:
    out = {}
    for task in TASKS:
        for arm, d_arm in ARMS.items():
            for s in range(3):
                d = W / "eval_logs" / task / f"{d_arm}-s{s}"
                if not d.is_dir():
                    continue
                for f in sorted(os.listdir(d), key=lambda x: ("_fill" not in x, x)):
                    m = LOG.match(f)
                    if not m or m.group(1) not in SETTINGS:
                        continue
                    prev = 0
                    for k, _, seed in RATE.findall(ANSI.sub("", (d / f).read_text(errors="ignore"))):
                        out[(task, arm, s, m.group(1), int(seed))] = int(k) - prev
                        prev = int(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ep = episodes()
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (t, a, s, st, seed), v in ep.items():
        by[(t, st)][a][(s, seed)] = v
    table, missing = {}, []
    for (t, st), arms in sorted(by.items()):
        common = set.intersection(*(set(arms.get(a, {})) for a in ARMS))
        for a in ARMS:
            extra = len(set(arms.get(a, {})) - common)
            if extra:
                missing.append(f"{t}|{a}|{st}: {extra} episodes not shared by all arms")
        for a in ARMS:
            vals = {x: arms[a][x] for x in common}
            k, n = sum(vals.values()), len(vals)
            per_seed = {str(s): sum(v for (ss, _), v in vals.items() if ss == s) /
                        max(1, sum(1 for (ss, _) in vals if ss == s)) for s in range(3)}
            cell = {"success": k / n, "k": k, "n": n, "ci95": wilson(k, n), "per_seed": per_seed}
            if a != "src":
                diffs = [arms[a][x] - arms["src"][x] for x in common]
                mu = sum(diffs) / n
                sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / max(1, n - 1))
                cell["vs_src"] = {"diff": mu, "ci95": [mu - 1.96 * sd / math.sqrt(n), mu + 1.96 * sd / math.sqrt(n)],
                                  "pairs": n}
            table[f"{t}|{a}|mw_eval_{st}_ddim10"] = cell
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    (out / "missing.txt").write_text("\n".join(missing) + "\n")
    print(f"cells={len(table)} unshared={len(missing)} n_values={sorted({c['n'] for c in table.values()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
