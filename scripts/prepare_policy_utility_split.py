#!/usr/bin/env python
"""Build matched source / AnchorDream / ours manifests for policy evaluation.

Input files are JSONL records. Every record must contain source_action_id.
Synthetic records may contain any additional dataset-specific fields needed by
the downstream HDF5/materialization step.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "source_action_id" not in row:
            raise ValueError(f"{path}:{line_no} missing source_action_id")
        rows.append(row)
    return rows


def group(rows):
    out = defaultdict(list)
    for row in rows:
        out[str(row["source_action_id"])].append(row)
    return out


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
        encoding="utf-8",
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--anchordream-manifest", required=True)
    p.add_argument("--ours-manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--synthetic-per-source", type=int, default=1)
    args = p.parse_args()
    if args.synthetic_per_source <= 0:
        raise SystemExit("--synthetic-per-source must be positive")

    source = group(read_jsonl(args.source_manifest))
    anchor = group(read_jsonl(args.anchordream_manifest))
    ours = group(read_jsonl(args.ours_manifest))
    shared = sorted(set(source) & set(anchor) & set(ours))
    if not shared:
        raise SystemExit("no shared source_action_id across the three manifests")

    source_rows = []
    anchor_rows = []
    ours_rows = []
    dropped = []
    n = args.synthetic_per_source
    for sid in shared:
        if len(anchor[sid]) < n or len(ours[sid]) < n:
            dropped.append(
                {
                    "source_action_id": sid,
                    "anchordream_available": len(anchor[sid]),
                    "ours_available": len(ours[sid]),
                }
            )
            continue
        # Keep every source record for the matched source trajectory, then select
        # a deterministic equal synthetic budget from each generator.
        source_rows.extend(sorted(source[sid], key=lambda x: json.dumps(x, sort_keys=True)))
        anchor_rows.extend(
            sorted(anchor[sid], key=lambda x: json.dumps(x, sort_keys=True))[:n]
        )
        ours_rows.extend(
            sorted(ours[sid], key=lambda x: json.dumps(x, sort_keys=True))[:n]
        )

    kept_ids = sorted({str(x["source_action_id"]) for x in source_rows})
    if not kept_ids:
        raise SystemExit("no source trajectories have enough matched synthetic samples")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "source_only.jsonl", source_rows)
    write_jsonl(out / "anchordream_matched.jsonl", anchor_rows)
    write_jsonl(out / "ours_matched.jsonl", ours_rows)
    audit = {
        "shared_source_ids_before_budget_filter": len(shared),
        "matched_source_ids": len(kept_ids),
        "synthetic_per_source": n,
        "source_records": len(source_rows),
        "anchordream_records": len(anchor_rows),
        "ours_records": len(ours_rows),
        "dropped_for_insufficient_synthetic_budget": dropped,
        "matched_source_action_ids": kept_ids,
    }
    (out / "matching_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
