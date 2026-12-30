#!/usr/bin/env python3
"""Merge W3 reference-video manifest parts and summarize counts / isolation.

Outputs (under --out, default outputs/bench/reference):
  manifest.jsonl   one row per reference video (control, edit positives, negatives; not_applicable/failed kept)
  summary.json     counts by domain x camera x ref_type x kind x magnitude, isolation pass rates per kind,
                   shard coverage and one example montage per kind
  summary.md       the same tables in human-readable form
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from manyworlds.bench.paths import BENCH_OUT
from manyworlds.bench.reference.gt import UNCHANGED_TOL, camera_center_shift, isolation_verdict, state_equal_frames


def kind_of(r: dict) -> str:
    if r["perturbation"] is not None:
        return r["perturbation"]["kind"]
    return "control" if r["edit"] is None else f"edit_{r['edit']['family']}"


def mag_of(r: dict) -> str:
    p = r["perturbation"]
    if p is not None:
        return "-" if p["magnitude"] is None else f"{p['magnitude']:g}{p['unit'] or ''}"
    return "-" if r["edit"] is None else r["edit"]["strength"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BENCH_OUT / "reference")
    args = ap.parse_args()
    parts = sorted((args.out / "manifest_parts").glob("*.jsonl"))
    rows = [json.loads(l) for p in parts for l in p.read_text().splitlines() if l.strip()]
    seen, dup = set(), 0
    uniq = []
    for r in rows:
        if r["ref_id"] in seen:
            dup += 1
            continue
        seen.add(r["ref_id"])
        uniq.append(r)
    rows = sorted(uniq, key=lambda r: r["ref_id"])
    vcache = args.out / "_cache" / "video_stats.json"     # post-hoc stats (bench_render_reference_videostats.py)
    vstats = json.loads(vcache.read_text()) if vcache.exists() else {}
    for r in rows:
        stats = r.get("isolation") or r.get("isolation_vs_control")
        if stats is not None and "background_changed_px_max" not in stats and r["ref_id"] in vstats:
            stats.update(vstats[r["ref_id"]])
        if stats is not None and r.get("realized_gt_path") and ("camera_center_shift_m_max" not in stats
                                                                  or "static_frame_absdiff_max" not in stats):
            try:
                with np.load(r["gt_path"]) as a, np.load(r["realized_gt_path"]) as b:
                    if "camera_center_shift_m_max" not in stats:
                        stats["camera_center_shift_m_max"] = camera_center_shift(a["camera_T_C_W"], b["camera_T_C_W"])
                    if "static_frame_absdiff_max" not in stats and "first_frame_absdiff" in stats:
                        # renders predating the per-frame check: frame 0 is the only one with a stored diff
                        keys = ("keypoints", "gripper_aperture_m", "object_pos_world", "ee_pos_world",
                                "object_present", "passive_pos_world", "camera_T_C_W")
                        ga = {k: a[k][:1] for k in keys if k in a.files}
                        gb = {k: b[k][:1] for k in keys if k in b.files}
                        eq0 = bool(state_equal_frames(ga, gb, 1)[0])
                        stats["static_frame_absdiff_max"] = stats["first_frame_absdiff"] if eq0 else 0.0
                        stats["static_frame_check"] = "first_frame" if eq0 else "none"
            except (OSError, KeyError, ValueError):
                pass
        if stats is not None and r.get("status", "ok") == "ok":   # verdicts follow the current rules in reference/gt.py
            vk = r["perturbation"]["kind"] if r["perturbation"] else f"edit_{r['edit']['family']}"
            r["isolation_verdict"] = isolation_verdict(vk, stats, bool(r.get("camera_moving", False)))
    with (args.out / "manifest.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")

    counts = Counter()
    status = Counter()
    iso = defaultdict(lambda: {"n": 0, "only_target": 0, "target_changed": 0, "unexpected": Counter()})
    example = {}
    for r in rows:
        st = r.get("status", "ok")
        k, m = kind_of(r), mag_of(r)
        status[(k, st)] += 1
        if st != "ok":
            continue
        cam = "wrist" if "eye_in_hand" in r["camera"] or r["camera"] in ("left_camera", "right_camera") else "third_person"
        edited = "edited" if r["edit"] is not None else "noedit"
        counts[(r["domain"], cam, r["ref_type"], k, m, edited)] += 1
        v = r.get("isolation_verdict")
        if v is not None:
            s = iso[(r.get("source_set", "robocasa"), k, cam)]
            s["n"] += 1
            s["only_target"] += int(v["only_target_changed"])
            s["target_changed"] += int(v["target_changed"])
            s["unexpected"].update(v["unexpected"])
        if r.get("montage_path") and k not in example and cam == "third_person" and r["edit"] is None:
            example[k] = r["montage_path"]

    summary = {
        "num_rows": len(rows), "num_parts": len(parts), "duplicates_dropped": dup,
        "by_ref_type": dict(Counter(r["ref_type"] for r in rows if r.get("status", "ok") == "ok")),
        "status": [{"kind": k, "status": s, "n": n} for (k, s), n in sorted(status.items())],
        "counts": [dict(domain=d, camera=c, ref_type=t, kind=k, magnitude=m, edited=e, n=n)
                   for (d, c, t, k, m, e), n in sorted(counts.items())],
        "isolation": [dict(source_set=ss, kind=k, camera=c, n=s["n"], only_target_changed=s["only_target"],
                           target_changed=s["target_changed"], unexpected=dict(s["unexpected"]))
                      for (ss, k, c), s in sorted(iso.items())],
        "tolerances": UNCHANGED_TOL,
        "example_montages": example,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    agg = Counter()
    for (d, c, t, k, m, e), n in counts.items():
        agg[(d, k, m, c)] += n
    lines = [f"# W3 reference videos: {len(rows)} rows from {len(parts)} shards", "",
             "| domain | kind | magnitude | third_person | wrist |", "|---|---|---|---|---|"]
    for d, k, m in sorted({(d, k, m) for d, k, m, _ in agg}):
        lines.append(f"| {d} | {k} | {m} | {agg[(d, k, m, 'third_person')]} | {agg[(d, k, m, 'wrist')]} |")
    lines += ["", "| source_set | kind | camera | n | only_target_changed | target_changed | unexpected |",
              "|---|---|---|---|---|---|---|"]
    for x in summary["isolation"]:
        lines.append(f"| {x['source_set']} | {x['kind']} | {x['camera']} | {x['n']} | {x['only_target_changed']} | "
                     f"{x['target_changed']} | {x['unexpected'] or ''} |")
    lines += ["", "| kind | status | n |", "|---|---|---|"]
    lines += [f"| {x['kind']} | {x['status']} | {x['n']} |" for x in summary["status"] if x["status"] != "ok"]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: summary[k] for k in ("num_rows", "num_parts", "duplicates_dropped", "by_ref_type")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
