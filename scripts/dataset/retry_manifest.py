#!/usr/bin/env python3
"""Requests manifest of gate-rejected units, for a reseeded retry run.

A single H3 sample follows the robot motion only by chance (RoboTwin trim test: pck of two samples of the same
clip correlates 0.23), so rejected units are regenerated with another seed into their own run directory
(``--run h3_sv_turbo_s<k> --seed 42+k``); release takes the first accepted attempt (scripts/dataset/pick_attempts.py).

    python scripts/dataset/retry_manifest.py --gate <W>/gate_v5.jsonl --manifest <W>/pilot.jsonl --out <W>/retry_s1.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", required=True, nargs="+", help="gate jsonl(s); a unit accepted in any is not retried")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    status: dict[str, set] = collections.defaultdict(set)
    for p in args.gate:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                status[g["unit"]].add(g["status"])
    retry = {u for u, s in status.items() if "rejected" in s and "accepted" not in s}
    rows = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    out = [r for r in rows if r["unit_id"] in retry]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} rejected units -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
