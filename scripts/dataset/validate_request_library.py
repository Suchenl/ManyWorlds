#!/usr/bin/env python
"""Validate configs/dataset/request_library.jsonl (fields, REALISM_CLAUSE suffix, lengths, yes/no question,
forbidden words such as camera / zoom / move the robot, family and variant constraints, duplicates).
  python scripts/dataset/validate_request_library.py [path]      # exit 1 on any failure
"""
from __future__ import annotations

import sys
from collections import Counter

from manyworlds.dataset.requests import LIBRARY_PATH, load_library, validate_library


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else str(LIBRARY_PATH)
    rows = load_library(path)
    bad = validate_library(rows)
    cells = Counter(f"{r.get('family')}_{r.get('variant')}" for r in rows)
    fams = Counter(r.get("family") for r in rows)
    print(f"{len(rows)} entries; per family {dict(fams)}; per cell min {min(cells.values())} max {max(cells.values())}")
    for k, why in bad.items():
        print(f"FAIL {k}: {'; '.join(why)}")
    print("OK" if not bad else f"{len(bad)} failing entries")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
