#!/usr/bin/env python
"""Aggregate score records with matched-pair statistics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manyworlds.experiments.analysis import (
    analyze_score_records,
    load_score_records,
    report_to_markdown,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    records = load_score_records(args.run_root)
    if not records:
        raise SystemExit("no scores.json files found")
    report = analyze_score_records(records)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "paired_analysis.md").write_text(
        report_to_markdown(report),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "json": str(out / "paired_analysis.json"),
                "markdown": str(out / "paired_analysis.md"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
