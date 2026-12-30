#!/usr/bin/env python
"""Build the Todo-06 deliverables from scored runs.

Writes e1_capability.csv, e2_conditioning.csv, e3_backbones.csv,
anchordream_generation_comparison.csv, threshold_sweep.csv and
paper_fill_values.json. Unmeasured values are null; nothing is inferred.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from reapply_acceptance import apply
from manyworlds.experiments.analysis import (
    METRICS,
    _paired_summary,
    _route_summary,
    load_score_records,
)

ROW_METRICS = (*METRICS, "accepted_rate")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def summary_row(records: list[dict], **labels) -> dict:
    s = _route_summary(records)
    return {**labels, "n": s["n"], **{m: s.get(m) for m in ROW_METRICS}}


def delta_row(records: list[dict], **labels) -> dict:
    p = _paired_summary(records)
    row = {**labels, "n_pairs": p["n_pairs"]}
    for m in ROW_METRICS:
        key = f"delta_visual_action_minus_direct/{m}"
        row[f"delta_{m}"] = p.get(key)
        ci = p.get(f"{key}_ci95") or [None, None]
        row[f"delta_{m}_ci_lo"], row[f"delta_{m}_ci_hi"] = ci
    row["va_only_accepted"] = p["discordant_visual_action_only"]
    row["direct_only_accepted"] = p["discordant_direct_only"]
    return row


def accepted_at(r: dict, acc: dict, geo_min: float) -> bool:
    """The acceptance rule of `acc` with only the geometry threshold replaced."""
    swept = {**acc, "task_geometry": {**acc["task_geometry"], "min": geo_min}}
    return bool(apply(r, swept)["accepted"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core-root", required=True)
    p.add_argument("--anchordream-root", required=True)
    p.add_argument("--acceptance", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc = json.loads(Path(args.acceptance).read_text())
    core = [r for r in load_score_records(args.core_root) if r.get("action_consistency") is not None]
    ad = [r for r in load_score_records(args.anchordream_root) if r.get("action_consistency") is not None]

    e1, e2, e3 = [], [], []
    for bb in sorted({r["backbone"] for r in core}):
        rows = [r for r in core if r["backbone"] == bb]
        for route in ("direct", "visual_action"):
            e3.append(summary_row([r for r in rows if r["route"] == route], backbone=bb, route=route))
            for fam in sorted({r["target_family"] for r in rows}):
                e1.append(summary_row([r for r in rows if r["route"] == route and r["target_family"] == fam],
                                      backbone=bb, family=fam, route=route))
        e2.append(delta_row(rows, backbone=bb, family="all"))
        for fam in sorted({r["target_family"] for r in rows}):
            e2.append(delta_row([r for r in rows if r["target_family"] == fam], backbone=bb, family=fam))

    ad_rows = [summary_row([r for r in ad if r["route"] == route], route=route, backbone=bb)
               for route, bb in (("anchordream", "anchordream"), ("direct", "h3"), ("visual_action", "h3"))]

    sweep = []
    for geo_min in (0.25, 0.35, 0.45, acc["task_geometry"]["min"], 0.65, 0.75, 0.857):
        for bb in sorted({r["backbone"] for r in core}):
            for route in ("direct", "visual_action"):
                rs = [r for r in core if r["backbone"] == bb and r["route"] == route]
                if rs:
                    sweep.append({"geometry_min": geo_min, "backbone": bb, "route": route, "n": len(rs),
                                  "accepted_rate": sum(accepted_at(r, acc, geo_min) for r in rs) / len(rs)})

    write_csv(out / "e1_capability.csv", e1)
    write_csv(out / "e2_conditioning.csv", e2)
    write_csv(out / "e3_backbones.csv", e3)
    write_csv(out / "anchordream_generation_comparison.csv", ad_rows)
    write_csv(out / "threshold_sweep.csv", sweep)

    fill: dict[str, float | int | None] = {"acceptance_version": acc["version"]}
    for r in e3:
        for m in ROW_METRICS:
            fill[f"e3.{r['backbone']}.{r['route']}.{m}"] = r.get(m)
        fill[f"e3.{r['backbone']}.{r['route']}.n"] = r["n"]
    for r in e2:
        for m in ROW_METRICS:
            fill[f"e2.{r['backbone']}.{r['family']}.delta_{m}"] = r.get(f"delta_{m}")
            fill[f"e2.{r['backbone']}.{r['family']}.delta_{m}_ci95"] = [r.get(f"delta_{m}_ci_lo"), r.get(f"delta_{m}_ci_hi")]
        fill[f"e2.{r['backbone']}.{r['family']}.n_pairs"] = r["n_pairs"]
    for r in e1:
        for m in ROW_METRICS:
            fill[f"e1.{r['backbone']}.{r['family']}.{r['route']}.{m}"] = r.get(m)
    for r in ad_rows:
        for m in ROW_METRICS:
            fill[f"anchordream_cmp.{r['route']}.{m}"] = r.get(m)
        fill[f"anchordream_cmp.{r['route']}.n"] = r["n"]
    (out / "paper_fill_values.json").write_text(json.dumps(fill, indent=2) + "\n")
    print(json.dumps({"core_records": len(core), "anchordream_records": len(ad), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
