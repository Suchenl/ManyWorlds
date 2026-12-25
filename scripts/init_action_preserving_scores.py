#!/usr/bin/env python
"""Create explicit score templates for generated experiment runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    root = Path(args.run_root)
    count = 0
    for job_path in sorted(root.rglob("job.json")):
        run_dir = job_path.parent
        result_path = run_dir / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "success":
            continue
        job = json.loads(job_path.read_text(encoding="utf-8"))
        score_path = run_dir / "scores.json"
        if score_path.exists() and not args.overwrite:
            continue
        template = {
            "backbone": job["backbone"],
            "case_id": job["case_id"],
            "source_action_id": job["source_action_id"],
            "target_id": job["target_id"],
            "target_family": job["target_family"],
            "route": job["route"],
            "seed": job["seed"],
            "action_consistency": None,
            "target_fidelity": None,
            "validity": None,
            "accepted": False,
            "failure_tags": [],
            "metrics": {
                "projected_keypoint_error_px": None,
                "robot_mask_iou": None,
                "gripper_phase_error": None,
                "target_metric": None,
                "human_audit": None,
            },
            "notes": "",
        }
        score_path.write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        count += 1
    print(json.dumps({"initialized": count, "run_root": str(root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
