#!/usr/bin/env python3
"""Reanalyse the archived v8r attempt snapshot as a preservation/edit gate ablation.

The script selects no data and implements no gate logic. It calls the archived
``ablate_lib.decide`` / ``pick`` evaluator used for the existing verifier
ablation, verifies that its default decision reproduces the stored v8r status,
and replays four check groups on the exact same ordered attempts.

Run from the repository root:
    python experiments/20261021_external_engine_audit/qc_dual_condition.py

Inputs are the shared, ignored ``outputs/tmp/ablations/{prod_attempts,
ref_records}.jsonl`` snapshot. Outputs are ``qc_dual_condition.json`` and the
paper table ``manuscript/fig/abl/tab_qc_dual_condition.tex``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT = REPO / "outputs/tmp/ablations"
sys.path.insert(0, str(SNAPSHOT))
from ablate_lib import CHECKS, decide, pick, wilson  # noqa: E402

OUT_JSON = Path(__file__).with_name("qc_dual_condition.json")
OUT_TEX = REPO / "manuscript/fig/abl/tab_qc_dual_condition.tex"
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261021

# Preservation includes scene/camera alignment, robot/object motion consistency,
# and the out-of-domain motion rescue. Edit completion uses the production p_edit
# score. Exposure is omitted so the fourth arm tests exactly these two conditions.
ARMS = {
    "no_qc": tuple(CHECKS),
    "preservation_only": ("edit", "exposure"),
    "edit_completion_only": ("camera", "motion", "object", "exposure", "rescue"),
    "preservation_plus_edit_completion": ("exposure",),
    "full_v8r": (),
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rate(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "estimate": p, "ci95": [lo, hi]}


def file_digest(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path.relative_to(REPO)), "bytes": path.stat().st_size,
            "sha256": h.hexdigest()}


def ref_summary(records: list[dict], drop: tuple[str, ...]) -> dict:
    def statuses(rows: list[dict]) -> collections.Counter:
        return collections.Counter(decide(row, drop=drop)[0] for row in rows)

    positive = [r for r in records if r["set"] == "ref" and r["ref_type"] == "edit_positive"]
    gross = [r for r in records if r["set"] == "ref" and (
        (r["ref_type"] == "ee_offset" and r.get("mag") is not None and abs(r["mag"] - 0.08) < 1e-9)
        or (r["ref_type"] == "time_warp" and r.get("mag") is not None and abs(r["mag"] - 0.3) < 1e-9))]
    eye = [r for r in records if r["set"] == "eye"]
    pos_status = statuses(positive)
    gross_status = statuses(gross)
    eye_status = [(r, decide(r, drop=drop)[0]) for r in eye]
    eye_pass = [st != "rejected" for _, st in eye_status]
    eye_good = [st != "rejected" for (r, st) in eye_status if r["label"] == "good"]
    eye_bad = [st != "rejected" for (r, st) in eye_status if r["label"] == "bad"]
    eye_correct = [passed == (r["label"] == "good") for (r, _), passed in zip(eye_status, eye_pass)]
    return {
        "edited_positive_reference": {
            "pass_existing_semantics": rate(pos_status["accepted"] + pos_status["unscored"], len(positive)),
            "status_counts": dict(pos_status),
            "note": "Existing reference analysis counts non-rejected as pass; edit-only rows are unscored because these references have no p_edit score.",
        },
        "gross_motion_reference": {
            "rejected": rate(gross_status["rejected"], len(gross)),
            "status_counts": dict(gross_status),
            "n_definition": "8 cm end-effector offsets plus 0.3 time warps",
        },
        "in_sample_model_eye_audit": {
            "agreement": rate(sum(eye_correct), len(eye)),
            "usable_kept": rate(sum(eye_good), len(eye_good)),
            "unusable_accepted": rate(sum(eye_bad), len(eye_bad)),
            "status_counts": dict(collections.Counter(st for _, st in eye_status)),
            "provenance": "120 Claude Opus 5.5 labels; thresholds were selected on this same set; not human ground truth or held-out validation.",
        },
    }


def cluster_bootstrap_differences(values: dict, source_units: dict, arms: list[str]) -> dict:
    """Paired source-cluster bootstrap for the joint arm minus each comparison arm."""
    rng = random.Random(BOOTSTRAP_SEED)
    sources = sorted(source_units)
    summary = {}
    for name in arms:
        by_source = {}
        for source, keys in source_units.items():
            by_source[source] = (sum(values["preservation_plus_edit_completion"][k]
                                     - values[name][k] for k in keys), len(keys))
        point_num = sum(n for n, _ in by_source.values())
        point_den = sum(n for _, n in by_source.values())
        point = point_num / point_den
        boots = []
        for _ in range(BOOTSTRAP_REPS):
            num = den = 0
            for _ in sources:
                source = rng.choice(sources)
                n, size = by_source[source]
                num += n
                den += size
            boots.append(num / den)
        boots.sort()
        summary[name] = {
            "estimand": "joint-rule release indicator minus comparison-rule release indicator, averaged over units",
            "difference": point,
            "ci95_source_cluster_bootstrap": [boots[int(.025 * BOOTSTRAP_REPS)],
                                               boots[int(.975 * BOOTSTRAP_REPS) - 1]],
            "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "clusters": len(sources),
        }
    return summary


def cluster_bootstrap_rates(values: dict, source_units: dict, arms: list[str]) -> dict:
    rates = {}
    sources = sorted(source_units)
    for arm_index, name in enumerate(arms):
        by_source = {source: (sum(values[name][k] for k in keys), len(keys))
                     for source, keys in source_units.items()}
        rng = random.Random(BOOTSTRAP_SEED + 100 + arm_index)
        boots = []
        for _ in range(BOOTSTRAP_REPS):
            num = den = 0
            for _ in sources:
                k, n = by_source[rng.choice(sources)]
                num += k
                den += n
            boots.append(num / den)
        boots.sort()
        rates[name] = {
            "ci95_source_cluster_bootstrap": [boots[int(.025 * BOOTSTRAP_REPS)],
                                               boots[int(.975 * BOOTSTRAP_REPS) - 1]],
            "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_seed": BOOTSTRAP_SEED + 100 + arm_index,
            "clusters": len(sources),
        }
    return rates


def percent(r: dict, digits: int = 1) -> str:
    p = 100 * r["estimate"]
    ci = r.get("ci95_source_cluster_bootstrap", r["ci95"])
    lo, hi = (100 * ci[0], 100 * ci[1])
    return f"{p:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"


def make_table(result: dict) -> str:
    labels = {
        "no_qc": "No QC",
        "preservation_only": "Action preservation only",
        "edit_completion_only": "Edit completion only",
        "preservation_plus_edit_completion": "Preservation + edit",
        "full_v8r": "Full v8r (+ exposure)",
    }
    rows = []
    for name, label in labels.items():
        arm = result["arms"][name]
        refs = arm["references"]
        gross = refs["gross_motion_reference"]
        gross_rejected = gross["rejected"]["k"]
        gross_unscored = gross["status_counts"].get("unscored", 0)
        eye = refs["in_sample_model_eye_audit"]
        bad = eye["unusable_accepted"]
        eye_unscored = eye["status_counts"].get("unscored", 0)
        rows.append(f"{label} & {percent(arm['release_rate'])} & "
                    f"{gross_rejected}/90, {gross_unscored} U & {bad['k']}/{bad['n']}, {eye_unscored} U \\\\")
    lines = [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Gate checks & Production release (95\% cluster CI) & Motion refs rejected / unscored & Model audit: unusable not rejected / unscored \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        (r"\caption{\textbf{Two-condition verifier contrast on one archived attempt pool.} "
         r"The preservation gate uses camera, motion/rescue and object checks; edit completion uses the production "
         r"$p_{\mathrm{edit}}$ threshold. All arms replay the same 30,914 source--edit units (36,139 ordered attempts; "
         r"up to two retries). Exposure is omitted from the two-condition arm and shown only in full v8r. "
         r"Gross negatives are 8 cm end-effector offsets plus 0.3 time warps; U denotes unscored under the archived "
         r"evaluator and is not counted as a rejection. The final column uses 120 Claude Opus 5.5 labels from the same "
         r"development set used to tune thresholds, not human or held-out labels; U is counted as not rejected under "
         r"the archived audit metric. The synthetic-reference file contains no $p_{\mathrm{edit}}$ scores, so this "
         r"ablation measures the edit check's production release effect but does not independently validate edit completion. "
         r"Snapshot rates are lower bounds because 2,191 units were awaiting motion-rescue scores.}"),
        r"\label{tab:qc-dual-condition}", r"\end{table}",
    ]
    return "\n".join(lines) + "\n"

def main() -> None:
    attempts_path = SNAPSHOT / "prod_attempts.jsonl"
    refs_path = SNAPSHOT / "ref_records.jsonl"
    evaluator_path = SNAPSHOT / "ablate_lib.py"
    for p in (attempts_path, refs_path, evaluator_path):
        if not p.exists():
            raise SystemExit(f"Required archived input is missing: {p}")
    attempts, references = load_jsonl(attempts_path), load_jsonl(refs_path)
    bad_prod = sum(decide(a)[0] != a["v8r"]["status"] for a in attempts)
    bad_ref = sum(decide(r)[0] != r["v8r"]["status"] for r in references)
    if bad_prod or bad_ref:
        raise SystemExit(f"Archived evaluator parity failed: {bad_prod} production / {bad_ref} reference mismatches")

    grouped = collections.defaultdict(list)
    for attempt in attempts:
        if attempt["set"] in ("nr", "pf"):
            grouped[(attempt["set"], attempt["unit"])].append(attempt)
    units = [sorted(group, key=lambda a: a["attempt"]) for group in grouped.values()]
    source_units: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    status_values: dict[str, dict[tuple[str, str], int]] = {}
    arm_results = {}
    for name, drop in ARMS.items():
        outcomes, states = {}, collections.Counter()
        for group in units:
            state, _ = pick(group, drop=drop)
            key = (group[0]["set"], group[0]["unit"])
            outcomes[key] = int(state[0] == "accepted")
            states[state[0]] += 1
            if name == "no_qc":
                source_units[group[0]["source_id"]].append(key)
        status_values[name] = outcomes
        release = sum(outcomes.values())
        arm_results[name] = {
            "dropped_checks": list(drop),
            "status_counts": dict(states),
            "release_rate": rate(release, len(units)),
            "references": ref_summary(references, drop),
        }

    deltas = cluster_bootstrap_differences(
        status_values, source_units,
        ["no_qc", "preservation_only", "edit_completion_only", "full_v8r"],
    )
    rate_cis = cluster_bootstrap_rates(status_values, source_units, list(ARMS))
    for name, cis in rate_cis.items():
        arm_results[name]["release_rate"].update(cis)
    out = {
        "experiment": "20261021_external_engine_audit",
        "snapshot": {
            "captured": "2026-10-11 12:05 CST (from the archived report; file mtime 2026-10-11 04:06 UTC)",
            "units": len(units),
            "ordered_attempts": len(attempts),
            "unresolved_motion_rescue_units": 2191,
            "note": "Snapshot release rates are lower bounds; each counterfactual uses the same unit pool and attempt order, but the selected retry can differ by gate.",
        },
        "evaluator_parity": {
            "stored_gate_reproduced": True,
            "production_attempt_mismatches": bad_prod,
            "reference_record_mismatches": bad_ref,
            "existing_evaluator": "outputs/tmp/ablations/ablate_lib.py (counterfactual wrapper for release/gate v8r)",
        },
        "rule_definitions": {
            "preservation_only": ["camera", "motion", "motion_rescue", "object"],
            "edit_completion_only": ["edit p_edit"],
            "preservation_plus_edit_completion": ["camera", "motion", "motion_rescue", "object", "edit p_edit"],
            "exposure": "omitted from these four arms; included only in full_v8r",
            "thresholds": {"camera": 0.10, "motion": 0.6701, "object": 0.30,
                           "edit_appearance": 0.5, "edit_object": 0.93, "rescue": 0.1483},
        },
        "arms": arm_results,
        "paired_source_cluster_bootstrap": deltas,
        "input_fingerprints": [file_digest(p) for p in (attempts_path, refs_path, evaluator_path)],
        "interpretation_limits": [
            "This is a retrospective ablation of the archived v8r basic-plus-rescue rule, not the final source-disjoint rule.",
            "The edit-only reference cells are not scored: the synthetic reference set has no p_edit scores.",
            "Claude Opus labels are model judgments used in-sample for threshold selection, not human ground truth.",
            "The comparison measures rule release and targeted-reference behavior, not an independently audited joint-validity rate or policy-learning effect.",
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    OUT_TEX.write_text(make_table(out))
    print(f"Wrote {OUT_JSON.relative_to(REPO)} and {OUT_TEX.relative_to(REPO)}")
    print(f"Evaluator parity: {bad_prod}/{len(attempts)} production, {bad_ref}/{len(references)} reference mismatches")
    for name, row in arm_results.items():
        print(f"{name}: {row['release_rate']['k']}/{row['release_rate']['n']} "
              f"({percent(row['release_rate'])}%)")


if __name__ == "__main__":
    main()
