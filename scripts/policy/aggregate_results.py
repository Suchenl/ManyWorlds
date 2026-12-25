#!/usr/bin/env python3
"""Aggregate RoboTwin eval logs (<W_POL>/eval_logs/<task>/<arm>-s<seed>/<setting>.log, scripts/policy/eval_dp.sh)
into success tables: per task x arm x setting the pooled success over training seeds (Wilson 95% CI), the per-seed
rates, the mean over tasks, and arm-minus-src paired differences (same env seeds).

    python scripts/policy/aggregate_results.py [--policy dp] [--out <W_POL>/results/dp]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
CHUNK = re.compile(r"^(?P<set>[^.]+)\.c(?P<a>\d+)-(?P<b>\d+)(?P<suf>.*)$")
RETRY = re.compile(r"_r\d+$")
RATE = re.compile(r"Success rate:\s*(\d+)/(\d+).*?current seed:\s*(\d+)")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def parse(log: Path) -> tuple[int, int, dict[int, int]] | None:
    """(successes, episodes, {env seed: 0/1}); eval_policy.py prints one cumulative line per episode."""
    last, eps, prev = None, {}, 0
    for line in ANSI.sub("", log.read_text(errors="replace")).splitlines():
        m = RATE.search(line)
        if m:
            k, n, seed = int(m[1]), int(m[2]), int(m[3])
            eps[seed] = int(k > prev)
            prev, last = k, (k, n)
    return None if last is None else (*last, eps)


def paired(a: list, b: list) -> dict | None:
    """arm-minus-src over episodes with the same (training seed, env seed): mean, 95% normal CI, #pairs."""
    sa = {r[0]: r[3] for r in a}
    d = [ea[e] - eb[e] for s, _, _, eb in b if s in sa for ea in [sa[s]] for e in eb if e in ea]
    if not d:
        return None
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    h = 1.96 * sd / math.sqrt(len(d))
    return {"diff": m, "ci95": (m - h, m + h), "pairs": len(d)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=str(C.W_POL / "eval_logs"))
    ap.add_argument("--policy", default="dp")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-n", type=int, default=50, help="episodes a (checkpoint, setting) run needs to be listed")
    args = ap.parse_args()
    out = Path(args.out or C.W_POL / "results" / args.policy)
    cells: dict[tuple, list] = collections.defaultdict(list)   # (task, arm, setting) -> [(seed, k, n, eps)]
    runs: dict[tuple, dict] = collections.defaultdict(dict)    # (task, arm, seed, setting) -> {env seed: 0/1}
    for log in sorted(Path(args.logs).glob("*/*-s*/*.log")):
        task, (arm, seed), setting = log.parent.parent.name, log.parent.name.rsplit("-s", 1), log.stem
        if arm in C.SUPERSEDED:
            continue
        arm = C.RUN_ALIAS.get(arm, arm)
        # <setting>.c<a>-<b><suffix>.log: episodes a..b-1 (eval_dp.sh CHUNK); a LOG_SUFFIX makes its own setting row
        m = CHUNK.match(setting)
        setting, want = (m["set"] + m["suf"], int(m["b"]) - int(m["a"])) if m else (setting, None)
        setting = RETRY.sub("", setting)   # _r<n>: a retried chunk (eval_dp.sh MW_RETRY), same setting row
        # fold any _ddim10<suffix> variant (manager epochs, retry counters, rename
        # collision tags) into the canonical *_ddim10 row; ddpm rows untouched
        if "_ddim10" in setting:
            setting = setting[:setting.index("_ddim10") + len("_ddim10")]
        r = parse(log)
        # finished logs only: an unfinished eval / chunk has fewer episodes than requested
        # partial chunks are accepted: runs[] is keyed by (task,arm,seed,setting) and
        # merged per ENV seed, so a re-split piece covering the same env seeds
        # overwrites rather than double-counts (2026-10-22 backfill fix).
        if r and r[1] > 0 and r[1] == len(r[2]):
            runs[(task, arm, int(seed), setting)].update(r[2])
    for (task, arm, seed, setting), eps in runs.items():
        if len(eps) >= args.min_n:
            cells[(task, arm, setting)].append((seed, sum(eps.values()), len(eps), eps))
    tasks = sorted({k[0] for k in cells})
    arms = [a for a in C.ARMS if any(k[1] == a for k in cells)]
    settings = [s for s in C.EVAL_SETTINGS if any(k[2] == s for k in cells)] + \
        sorted({k[2] for k in cells} - set(C.EVAL_SETTINGS))
    table = {}
    for key, runs in cells.items():
        k, n = sum(r[1] for r in runs), sum(r[2] for r in runs)
        table["|".join(key)] = {"success": k / n if n else None, "k": k, "n": n, "ci95": wilson(k, n),
                                "per_seed": {r[0]: r[1] / r[2] for r in runs if r[2]},
                                "vs_src": paired(runs, cells.get((key[0], "src", key[2]), [])) if key[1] != "src" else None}
    lines = [f"# RoboTwin {args.policy} success (pooled over training seeds; Wilson 95% CI)", ""]
    for s in settings:
        lines += [f"## {s}", "", "| task | " + " | ".join(f"{a} ({C.ARMS[a][0]})" for a in arms) + " |",
                  "|---|" + "---|" * len(arms)]
        means = collections.defaultdict(list)
        for t in tasks:
            row = []
            for a in arms:
                c = table.get(f"{t}|{a}|{s}")
                if c and c["n"]:
                    means[a].append(c["success"])
                    row.append(f"{100 * c['success']:.1f} [{100 * c['ci95'][0]:.0f},{100 * c['ci95'][1]:.0f}] "
                               f"(n={c['n']}, seeds={len(c['per_seed'])})")
                else:
                    row.append("—")
            lines.append(f"| {t} | " + " | ".join(row) + " |")
            dl = []
            for a in arms:
                c = table.get(f"{t}|{a}|{s}")
                v = c and c.get("vs_src")
                dl.append(f"{100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.0f},{100 * v['ci95'][1]:+.0f}]" if v else "")
            if any(dl):
                lines.append(f"| {t} Δ vs src (paired) | " + " | ".join(dl) + " |")
        lines.append("| **mean** | " + " | ".join(
            f"**{100 * sum(means[a]) / len(means[a]):.1f}** ({len(means[a])} tasks)" if means[a] else "—"
            for a in arms) + " |")
        lines.append("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text("\n".join(lines))
    (out / "table.json").write_text(json.dumps(table, indent=1))
    print("\n".join(lines))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
