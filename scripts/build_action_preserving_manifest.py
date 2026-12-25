#!/usr/bin/env python
"""Build the paired experiment manifest from source and target JSONL ledgers."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read_jsonl(path: str):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        row["_line"] = line_no
        rows.append(row)
    return rows


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "case"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--experiment-id", required=True)
    p.add_argument(
        "--prompt-template",
        default="configs/experiments/action_preserving_prompt_h3.txt",
    )
    p.add_argument("--h3-endpoint", default="http://127.0.0.1:18080")
    p.add_argument(
        "--kling-command-json",
        default=None,
        help="JSON file containing a command argv array for the command backend.",
    )
    p.add_argument("--seed", type=int, action="append", default=[])
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=40)
    args = p.parse_args()

    sources = read_jsonl(args.sources)
    targets = read_jsonl(args.targets)
    required_source = ("source_action_id", "source_video", "visual_action")
    required_target = ("target_id", "target_family", "target_prompt")
    for row in sources:
        missing = [k for k in required_source if not row.get(k)]
        if missing:
            raise SystemExit(
                f"{args.sources}:{row['_line']} missing source fields {missing}"
            )
    for row in targets:
        missing = [k for k in required_target if not row.get(k)]
        if missing:
            raise SystemExit(
                f"{args.targets}:{row['_line']} missing target fields {missing}"
            )

    cases = []
    seen = set()
    for source in sources:
        sid = str(source["source_action_id"])
        for target in targets:
            allowed = target.get("source_action_ids")
            if allowed is not None and sid not in {str(x) for x in allowed}:
                continue
            target_id = str(target["target_id"])
            case_id = safe_id(f"{sid}__{target_id}")
            if case_id in seen:
                raise SystemExit(f"duplicate generated case_id: {case_id}")
            seen.add(case_id)
            meta = dict(source.get("metadata") or {})
            meta.update(dict(target.get("metadata") or {}))
            cases.append(
                {
                    "case_id": case_id,
                    "source_action_id": sid,
                    "source_video": str(source["source_video"]),
                    "visual_action": str(source["visual_action"]),
                    "target_id": target_id,
                    "target_family": str(target["target_family"]),
                    "target_prompt": str(target["target_prompt"]),
                    "picture_refs": [str(x) for x in target.get("picture_refs", [])],
                    "metadata": meta,
                }
            )

    if not cases:
        raise SystemExit("source/target filters produced zero cases")

    backbones = [
        {
            "name": "h3",
            "backend": "h3_http",
            "endpoint": args.h3_endpoint,
        }
    ]
    if args.kling_command_json:
        cmd = json.loads(Path(args.kling_command_json).read_text(encoding="utf-8"))
        if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
            raise SystemExit("--kling-command-json must contain a JSON string array")
        backbones.append(
            {
                "name": "kling",
                "backend": "command",
                "command": cmd,
            }
        )

    manifest = {
        "experiment_id": args.experiment_id,
        "prompt_template": args.prompt_template,
        "generation": {
            "seeds": args.seed or [7, 42, 123],
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "steps": args.steps,
            "timeout_sec": 7200,
        },
        "backbones": backbones,
        "cases": cases,
        "source_ledger": str(Path(args.sources).resolve()),
        "target_ledger": str(Path(args.targets).resolve()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "out": str(out),
                "sources": len(sources),
                "targets": len(targets),
                "cases": len(cases),
                "backbones": [x["name"] for x in backbones],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
