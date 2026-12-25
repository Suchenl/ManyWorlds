#!/usr/bin/env python3
"""Per-unit check scan of a release pick file: re-evaluates the chosen attempt of every unit with the named gate rule
and records every check's score, threshold, applicability and the source metadata the human audit and the coverage
matrix stratify by. Read-only over the production workspace; CPU only (run it on a remote node, it reads ~4 small
JSON files per unit).

    python scripts/audit/scan_checks.py                                   # v8r release (gate_v8_all.jsonl)
    python scripts/audit/scan_checks.py --pick <W>/tmp/gate_v9_all.jsonl --rule v9 --out outputs/tmp/coverage/scan_v9.jsonl

One JSON line per unit: unit, run, attempt, family, decision (the pick file's status), rescan_status (this
re-evaluation; should equal decision), failed, skipped, scores, thresholds, motion (v8 | v7_pck_fallback | ...),
motion_rescue, boundary (applicability reasons; [] = inside), view_mode (sift | struct | none), src (domain,
embodiment, sim/real, camera, pseudo-GT flags) and, with --preview-v9, the v9 keys and the v9 status of the same video.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))

from manyworlds.release.gate import evaluate  # noqa: E402

SRC_DIRS = (REPO / "outputs/dataset/sources", W / "sources")
MANIFESTS = (W / "tmp/manifest_nonrisky.jsonl", W / "manifest_pf.jsonl", W / "manifest_v3_new.jsonl")


@lru_cache(maxsize=None)
def source_meta(sid: str) -> dict:
    for d in SRC_DIRS:
        p = d / sid / "source.json"
        if p.exists():
            s = json.loads(p.read_text())
            ex = s.get("extra") or {}
            pg = ex.get("pseudo_gt") or {}
            return {"source_id": sid, "domain": s.get("domain"), "dataset": ex.get("dataset"),
                    "embodiment": s.get("embodiment"), "camera": s.get("camera"),
                    "real": s.get("scene_condition") == "real", "gt_kind": s.get("gt_kind"),
                    "gt_source": pg.get("gt_source"), "robot_ok": pg.get("robot_ok"), "object_ok": pg.get("object_ok"),
                    "keypoints_ok": pg.get("keypoints_ok"), "withheld_keys": pg.get("withheld_keys"),
                    "task_sentence": s.get("task_sentence"), "source_json": str(p)}
    return {"source_id": sid, "domain": sid.split("-")[0], "missing_source_json": True}


def motion_meta(run: str, unit: str, metrics: dict) -> dict:
    md = metrics if "motion_sym_pck03" in metrics else None
    if md is None:
        p = W / "motion_v8" / run / f"{unit}.json"
        if p.exists():
            try:
                md = json.loads(p.read_text())
            except ValueError:
                md = None
    return {k: (md or {}).get(k) for k in ("n_tracks", "motion_cov")}


def ev(run, unit, family, rule):
    return evaluate(run, unit, family, extra_score_dirs=(W / "scores",), require_view=True, require_edit=True,
                    motion_dirs=(W / "motion_v8",), motion_vlm_dirs=(W / "motion_vlm",), rule=rule)


def view_mode(scores: dict) -> str:
    mf = scores.get("match_frac")
    if mf is None and scores.get("struct_err") is None and scores.get("view_err") is None:
        return "none"
    if isinstance(mf, (int, float)) and mf >= 0.5 and scores.get("view_err") is not None:
        return "sift"
    return "struct"


def scan_one(r: dict, rule: str, preview_v9: bool) -> dict:
    unit, run = r["unit"], r["run"]
    out = {k: r.get(k) for k in ("unit", "run", "attempt", "family", "variant", "request_source")}
    out["decision"] = r["status"]
    out["src"] = source_meta(unit.split("__")[0])
    try:
        res = ev(run, unit, r["family"], rule)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    sc = {k: v for k, v in res.scores.items()}
    out.update(rescan_status=res.status, failed=res.failed, skipped=res.skipped, scores=sc,
               thresholds=res.thresholds, motion=res.sources.get("motion"),
               motion_rescue=res.sources.get("motion_rescue"), boundary=res.sources.get("motion_boundary"),
               scorer_errors=res.sources.get("scorer_errors"), has_score_file="score_file" in res.sources,
               view_mode=view_mode(sc), **motion_meta(run, unit, res.metrics),
               report_metrics={k: res.metrics.get(k) for k in ("pck_ceiling", "luma", "p_edit", "pck_0.05")
                               if k in res.metrics})
    if preview_v9 and rule != "v9":
        try:
            r9 = ev(run, unit, r["family"], "v9")
            out["v9_preview"] = {"status": r9.status, "failed": r9.failed, "v9": r9.sources.get("v9"),
                                 **{k: r9.scores.get(k) for k in ("p_arm", "v9_warp_robot", "v9_warp_bg_rel")}}
        except Exception as e:  # noqa: BLE001
            out["v9_preview"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", default=str(W / "tmp/gate_v8_all.jsonl"), help="pick_attempts output (one unit per line)")
    ap.add_argument("--rule", default="v8r")
    ap.add_argument("--out", default=str(REPO / "outputs/tmp/coverage/scan_v8r.jsonl"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--preview-v9", action="store_true", help="also evaluate the same video under the current v9 rule")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    recs = [json.loads(x) for x in open(args.pick) if x.strip()]
    if args.limit:
        recs = recs[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    n_mis = n_err = 0
    with ThreadPoolExecutor(args.workers) as ex, open(tmp, "w") as fh:
        for i, o in enumerate(ex.map(lambda r: scan_one(r, args.rule, args.preview_v9), recs)):
            n_err += "error" in o
            n_mis += o.get("rescan_status") not in (None, o["decision"])
            fh.write(json.dumps(o) + "\n")
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(recs)} errors={n_err} status_mismatch={n_mis}", flush=True)
    tmp.replace(out)
    meta = {"pick": args.pick, "rule": args.rule, "units": len(recs), "errors": n_err, "status_mismatch": n_mis}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
