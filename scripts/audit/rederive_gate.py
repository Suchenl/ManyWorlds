#!/usr/bin/env python3
"""Re-derive the gate decision of every audited video under the final frozen rule (default v9) — run once the gate is
frozen, BEFORE looking at any human label, and keep the output unchanged afterwards.

The audit labels a fixed video (run, unit), so its false-accept / false-reject status under a new rule is the new
rule's decision on that same video. --final-pick (the frozen release pick file, e.g. <W>/tmp/gate_v9_all.jsonl)
additionally says whether that video is still the one RELEASED for its unit; videos the final release takes from a
different attempt (e.g. a ghost-fix re-render) are outside the sampled frame and analyze_audit.py reports their share.

    python scripts/audit/rederive_gate.py --rule v9 --final-pick <W>/tmp/gate_v9_all.jsonl

Writes <audit>/decisions_<rule>.jsonl ({item, decision, failed, skipped, scores, final_pick_run, final_pick_status,
is_released_video}) and decisions_<rule>.meta.json (sha256 of gate.py, the rule dict, flip counts vs v8r, coverage
of the final release by the frame).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))

from manyworlds.release import gate as G  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default=str(REPO / "outputs/tmp/audit/sample.jsonl"))
    ap.add_argument("--rule", default="v9")
    ap.add_argument("--final-pick", default=None, help="frozen release pick file of the final rule")
    ap.add_argument("--scan", default=None, help="scan_checks.py output of the final release (optional, for coverage)")
    args = ap.parse_args()
    sample = [json.loads(x) for x in open(args.sample)]
    audit = Path(args.sample).parent
    pick = {}
    if args.final_pick:
        for line in open(args.final_pick):
            r = json.loads(line)
            pick[r["unit"]] = r
    out, flips = [], collections.Counter()
    for s in sample:
        res = G.evaluate(s["run"], s["unit"], s["family"], extra_score_dirs=(W / "scores",), require_view=True,
                         require_edit=True, motion_dirs=(W / "motion_v8",), motion_vlm_dirs=(W / "motion_vlm",),
                         rule=args.rule)
        p = pick.get(s["unit"])
        rec = {"item": s["item"], "unit": s["unit"], "run": s["run"], "rule": args.rule, "version": res.version,
               "decision": res.status, "failed": res.failed, "skipped": res.skipped, "scores": res.scores,
               "v9": res.sources.get("v9"), "final_pick_run": p and p["run"], "final_pick_status": p and p["status"],
               "is_released_video": (p is not None and p["run"] == s["run"] and p["status"] == "accepted") if pick else None}
        flips[f"{s.get('decision_v8r')}->{res.status}"] += 1
        out.append(rec)
    dst = audit / f"decisions_{args.rule}.jsonl"
    dst.write_text("".join(json.dumps(r) + "\n" for r in out))
    gsrc = Path(G.__file__).read_bytes()
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", "src/manyworlds/release/gate.py"],
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "src/manyworlds/release/gate.py"],
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    meta = {"rule": args.rule, "rule_dict": G.RULES.get(args.rule), "default_v9": getattr(G, "DEFAULT_V9", None),
            "gate_py_sha256": hashlib.sha256(gsrc).hexdigest(), "gate_py_last_commit": commit,
            "gate_py_uncommitted_changes": dirty, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "flips_vs_v8r": dict(flips), "final_pick": args.final_pick}
    if pick:
        rel = [r for r in pick.values() if r["status"] == "accepted"]
        meta["final_release_units"] = len(rel)
        if args.scan:
            frame_runs = {d["unit"]: d["run"] for d in map(json.loads, open(args.scan))}
            meta["final_release_same_video_as_v8r_pick"] = sum(frame_runs.get(r["unit"]) == r["run"] for r in rel)
        meta["audited_items_released_under_final"] = sum(bool(r["is_released_video"]) for r in out)
    (audit / f"decisions_{args.rule}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("rule", "gate_py_sha256", "gate_py_uncommitted_changes", "flips_vs_v8r")}))
    if dirty:
        print("WARNING: gate.py has uncommitted changes; commit/freeze it before using these decisions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
