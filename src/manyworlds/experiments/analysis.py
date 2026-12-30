"""Paired analysis for direct-edit versus Visual-Action experiments."""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

METRICS = (
    "action_consistency",
    "target_fidelity",
    "task_geometry",
    "validity",
)
ROUTES = ("direct", "visual_action")


def load_score_records(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("scores.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["_score_path"] = str(path)
        # Depth-ring correlation lives in [-1, 1]; report it clipped to [0, 1].
        corr = (raw.get("metrics") or {}).get("depth_ring_corr")
        raw.setdefault("task_geometry", None if corr is None else min(1.0, max(0.0, float(corr))))
        records.append(raw)
    return records


def _mean(values: Iterable[float]) -> float | None:
    xs = [float(x) for x in values]
    return statistics.fmean(xs) if xs else None


def _bootstrap_mean_ci(
    values: list[float],
    *,
    samples: int = 10000,
    seed: int = 20260924,
) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    draws = []
    for _ in range(samples):
        draws.append(statistics.fmean(values[rng.randrange(n)] for _ in range(n)))
    draws.sort()
    lo = draws[int(0.025 * (samples - 1))]
    hi = draws[int(0.975 * (samples - 1))]
    return float(lo), float(hi)


def _paired_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r.get("backbone"),
        r.get("case_id"),
        r.get("source_action_id"),
        r.get("target_id"),
        int(r.get("seed")),
    )


def _validate_record(r: dict[str, Any]) -> None:
    required = (
        "backbone",
        "case_id",
        "source_action_id",
        "target_id",
        "target_family",
        "route",
        "seed",
        "accepted",
    )
    missing = [k for k in required if k not in r]
    if missing:
        raise ValueError(f"score record missing {missing}: {r.get('_score_path')}")
    if r["route"] not in ROUTES and r["route"] != "anchordream":
        raise ValueError(f"unsupported route {r['route']!r}")
    for metric in METRICS:
        value = r.get(metric)
        if value is not None and not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"{metric} outside [0,1]: {value}")


def _route_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records)}
    for metric in METRICS:
        vals = [float(r[metric]) for r in records if r.get(metric) is not None]
        out[metric] = _mean(vals)
        out[f"{metric}_n"] = len(vals)
    accepted = [bool(r["accepted"]) for r in records]
    out["accepted_rate"] = _mean([1.0 if x else 0.0 for x in accepted])
    return out


def _paired_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r["route"] in ROUTES:
            by_key[_paired_key(r)][r["route"]] = r
    pairs = [v for v in by_key.values() if all(route in v for route in ROUTES)]
    out: dict[str, Any] = {"n_pairs": len(pairs)}
    for metric in METRICS:
        deltas: list[float] = []
        for pair in pairs:
            a = pair["direct"].get(metric)
            b = pair["visual_action"].get(metric)
            if a is not None and b is not None:
                deltas.append(float(b) - float(a))
        lo, hi = _bootstrap_mean_ci(deltas)
        out[f"delta_visual_action_minus_direct/{metric}"] = _mean(deltas)
        out[f"delta_visual_action_minus_direct/{metric}_ci95"] = [lo, hi]
        out[f"delta_visual_action_minus_direct/{metric}_n"] = len(deltas)

    accept_deltas = [
        (1.0 if p["visual_action"]["accepted"] else 0.0)
        - (1.0 if p["direct"]["accepted"] else 0.0)
        for p in pairs
    ]
    lo, hi = _bootstrap_mean_ci(accept_deltas)
    out["delta_visual_action_minus_direct/accepted_rate"] = _mean(accept_deltas)
    out["delta_visual_action_minus_direct/accepted_rate_ci95"] = [lo, hi]
    out["discordant_visual_action_only"] = sum(
        bool(p["visual_action"]["accepted"]) and not bool(p["direct"]["accepted"])
        for p in pairs
    )
    out["discordant_direct_only"] = sum(
        bool(p["direct"]["accepted"]) and not bool(p["visual_action"]["accepted"])
        for p in pairs
    )
    return out


def analyze_score_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        _validate_record(record)

    report: dict[str, Any] = {"n_records": len(records), "by_backbone": {}}
    backbone_names = sorted({str(r["backbone"]) for r in records})
    for backbone in backbone_names:
        rows = [r for r in records if r["backbone"] == backbone]
        route_summary = {
            route: _route_summary([r for r in rows if r["route"] == route])
            for route in sorted({str(r["route"]) for r in rows})
        }
        families: dict[str, Any] = {}
        for family in sorted({str(r["target_family"]) for r in rows}):
            fam_rows = [r for r in rows if r["target_family"] == family]
            families[family] = {
                "routes": {
                    route: _route_summary(
                        [r for r in fam_rows if r["route"] == route]
                    )
                    for route in sorted({str(r["route"]) for r in fam_rows})
                },
                "paired": _paired_summary(fam_rows),
            }
        report["by_backbone"][backbone] = {
            "routes": route_summary,
            "paired": _paired_summary(rows),
            "families": families,
        }
    return report


def report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Action-preserving paired analysis",
        "",
        f"Total scored runs: {report.get('n_records', 0)}",
        "",
        "Primary estimand: Visual Action minus Direct Edit on matched "
        "(source trajectory, target, backbone, seed) units.",
        "",
    ]
    for backbone, data in report.get("by_backbone", {}).items():
        lines += [f"## {backbone}", ""]
        routes = data.get("routes", {})
        lines.append("| Route | N | Action | Target | Task geometry | Validity | Accepted |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for route, vals in routes.items():
            def fmt(v):
                return "--" if v is None else f"{float(v):.4f}"
            lines.append(
                f"| {route} | {vals['n']} | {fmt(vals.get('action_consistency'))} | "
                f"{fmt(vals.get('target_fidelity'))} | {fmt(vals.get('task_geometry'))} | "
                f"{fmt(vals.get('validity'))} | {fmt(vals.get('accepted_rate'))} |"
            )
        lines.append("")
        p = data.get("paired", {})
        lines.append(f"Matched pairs: {p.get('n_pairs', 0)}")
        for metric in (*METRICS, "accepted_rate"):
            key = f"delta_visual_action_minus_direct/{metric}"
            delta = p.get(key)
            ci = p.get(f"{key}_ci95")
            if delta is not None:
                lines.append(
                    f"- Δ {metric}: {delta:.4f} "
                    f"(paired bootstrap 95% CI [{ci[0]:.4f}, {ci[1]:.4f}])"
                )
        lines.append(
            f"- Acceptance discordance: Visual-Action-only="
            f"{p.get('discordant_visual_action_only', 0)}, "
            f"Direct-only={p.get('discordant_direct_only', 0)}"
        )
        lines.append("")
    return "\n".join(lines) + "\n"
