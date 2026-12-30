#!/usr/bin/env python
"""Re-apply an acceptance config to already-scored runs without re-running models.

Uses the stored raw measurements in scores.json (robot-mask IoU, depth-ring
correlation, raw VLM judge JSON) and rewrites tags / validity / accepted.
Also writes scores.<version>.json so every acceptance version stays auditable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manyworlds.engine.vlm_judge import judged_tags


def apply(score: dict, acc: dict) -> dict:
    m = score["metrics"]
    ac = m["robot_mask_iou"]
    tags: list[str] = []
    if ac < acc["validity"]["auto_tags"]["articulation_drift_if_mean_iou_below"]:
        tags.append("articulation_drift")
    geo_min = (acc.get("task_geometry") or {}).get("min")
    if geo_min is not None and m.get("depth_ring_corr") is not None and m["depth_ring_corr"] < geo_min:
        tags.append("task_geometry_changed")
    parsed = ((score.get("judge") or {}).get("parsed")) or {}
    tags += [t for t in judged_tags(parsed) if t not in tags]
    tf = score.get("target_fidelity")
    hard = set(acc["validity"]["hard_tags"])
    validity = None if tf is None else float(not (set(tags) & hard))
    accepted = bool(
        tf is not None and validity == 1.0
        and ac >= acc["action_consistency"]["min"] and tf >= acc["target_fidelity"]["min"]
    )
    return {**score, "failure_tags": tags, "validity": validity, "accepted": accepted,
            "acceptance_version": acc["version"]}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--acceptance", required=True)
    args = p.parse_args()
    acc = json.loads(Path(args.acceptance).read_text())
    n = n_acc = 0
    for path in sorted(Path(args.run_root).rglob("scores.json")):
        score = json.loads(path.read_text())
        if score.get("action_consistency") is None:
            continue
        new = apply(score, acc)
        text = json.dumps(new, indent=2, ensure_ascii=False) + "\n"
        path.write_text(text)
        (path.parent / f"scores.{acc['version']}.json").write_text(text)
        n += 1
        n_acc += int(new["accepted"])
    print(json.dumps({"rescored": n, "accepted": n_acc, "version": acc["version"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
