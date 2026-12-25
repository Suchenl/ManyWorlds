#!/usr/bin/env python3
"""Audit existing matched H3 / RoboTransfer-system outputs without rescoring.

This reads cached generation records, counts successful matched (source, request)
pairs, records the old shared-pilot overlap, and renders a source-frame-aligned
qualitative contact sheet. It does not run either generator or any quality judge.

Run from the repository root with the image-enabled project environment:
  python \
    experiments/20261021_external_engine_audit/audit_robottransfer_system.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "outputs/bench"
RUNS = ("h3_sv", "robotransfer_sv_system")
SAMPLE = (
    "rc-PickPlaceCounterToMicrowave-ep000097-right",
    "robot_appearance_moderate",
)
PILOT_MODELS = ("h3_sv", "cosmos_transfer_sv", "vace_sv", "robotransfer_sv_system")
TARGET_SOURCE_FRAMES = (0, 77, 154, 231, 308)
OUT = Path(__file__).resolve().parent
MEDIA = OUT / "media/outputs"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def successful(run: str) -> dict[tuple[str, str], dict]:
    rows = {}
    for record_path in (BENCH / "generations" / run).glob("*/generation.json"):
        try:
            rec = json.loads(record_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        output = Path(rec.get("output_path") or "")
        if rec.get("status") == "ok" and output.is_file():
            rows[(rec["source_id"], rec["request_id"])] = rec
    return rows


def read_frame(path: Path, index: int) -> Image.Image:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {index} from {path}")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def historical_pilot_claim_audit() -> dict:
    """Recompute the legacy 200-unit pilot pass rates and source-cluster CIs."""
    gate_path = REPO / "manuscript/fig/src/build/qual_gate.json"
    rows = json.loads(gate_path.read_text())
    units = sorted(rows)
    sources = np.array([unit.split("__", 1)[0] for unit in units])
    groups = sorted(set(sources))
    indices = {source: np.flatnonzero(sources == source) for source in groups}
    cluster_n = np.array([len(indices[source]) for source in groups], dtype=float)
    joint = {}
    preservation = {}
    edit = {}
    cluster_joint = {}
    for model in PILOT_MODELS:
        preservation[model] = np.array([bool(rows[u][model]["pres"]) for u in units], dtype=int)
        edit[model] = np.array([(rows[u][model].get("p_edit") or 0) >= 0.5 for u in units], dtype=int)
        joint[model] = preservation[model] * edit[model]
        cluster_joint[model] = np.array([joint[model][indices[source]].sum() for source in groups], dtype=float)

    rng = np.random.default_rng(20261021)
    bootstrap_replicates = 50_000
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=bootstrap_replicates)
    denominator = weights @ cluster_n
    model_results = {}
    for model in PILOT_MODELS:
        rate_draws = (weights @ cluster_joint[model]) / denominator
        model_results[model] = {
            "preservation_pass": int(preservation[model].sum()),
            "edit_p_edit_ge_0_5": int(edit[model].sum()),
            "joint_pass": int(joint[model].sum()),
            "n_units": len(units),
            "joint_rate": float(joint[model].mean()),
            "joint_rate_source_cluster_bootstrap_95ci": np.quantile(rate_draws, [0.025, 0.975]).round(4).tolist(),
        }
    paired_differences = {}
    for model in PILOT_MODELS[1:]:
        delta = cluster_joint["h3_sv"] - cluster_joint[model]
        draws = (weights @ delta) / denominator
        paired_differences[f"h3_sv - {model}"] = {
            "difference": float((joint["h3_sv"] - joint[model]).mean()),
            "source_cluster_bootstrap_95ci": np.quantile(draws, [0.025, 0.975]).round(4).tolist(),
        }
    return {
        "source_file": str(gate_path.relative_to(REPO)),
        "source_file_sha256": sha256(gate_path),
        "n_units": len(units),
        "n_source_clusters": len(groups),
        "models": model_results,
        "paired_joint_rate_differences": paired_differences,
        "bootstrap": {"unit_of_resampling": "source trajectory cluster", "replicates": bootstrap_replicates, "seed": 20261021},
        "interpretation_limit": "Legacy source-video pilot only. Preservation is the archived gate-v6 decision; edit completion is model-judged p_edit>=0.5. Intervals cover source-cluster sampling uncertainty, not judge error. The RoboTransfer row is the local Qwen-edited-reference wrapper, not an exact official-paper reproduction.",
    }


def build_montages(records: dict[str, dict], source_id: str, request_id: str) -> dict:
    dirs = {
        run: BENCH / "generations" / run / f"{source_id}__{request_id}"
        for run in RUNS
    }
    source_path = BENCH / "sources" / source_id / "source.mp4"
    h3_map = records["h3_sv"]["extra"]["frame_indices"]
    rt_map = records["robotransfer_sv_system"]["extra"]["frame_indices"]
    videos = {
        "Source": source_path,
        "ManyWorlds H3 raw": dirs["h3_sv"] / "output_canonical.mp4",
        "RoboTransfer system raw": dirs["robotransfer_sv_system"] / "output_canonical.mp4",
    }
    maps = {"Source": None, "ManyWorlds H3 raw": h3_map, "RoboTransfer system raw": rt_map}
    labels = list(videos)
    panel_w, panel_h = 240, 240
    top, row_label_h = 76, 36
    title_font = ImageFont.load_default(size=17)
    label_font = ImageFont.load_default(size=15)
    frame_font = ImageFont.load_default(size=13)
    canvas = Image.new("RGB", (panel_w * len(TARGET_SOURCE_FRAMES), top + len(labels) * (panel_h + row_label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f"{source_id} | {request_id}", fill="black", font=title_font)
    draw.text((8, 29), "Raw outputs sampled at matching source frame indices", fill="black", font=label_font)
    for col, target in enumerate(TARGET_SOURCE_FRAMES):
        draw.text((col * panel_w + 5, top - 20), f"source t={target}", fill="black", font=label_font)

    frame_indices = {}
    for row, label in enumerate(labels):
        y = top + row * (panel_h + row_label_h)
        for col, target in enumerate(TARGET_SOURCE_FRAMES):
            index = target if maps[label] is None else min(range(len(maps[label])), key=lambda i: abs(maps[label][i] - target))
            frame_indices.setdefault(label, []).append(index)
            image = read_frame(videos[label], index).resize((panel_w, panel_h))
            x = col * panel_w
            canvas.paste(image, (x, y))
            draw.text((x + 4, y + 4), f"frame {index}", fill="yellow", font=frame_font, stroke_width=2, stroke_fill="black")
        draw.text((5, y + panel_h + 5), label, fill="black", font=label_font)

    MEDIA.mkdir(parents=True, exist_ok=True)
    contact_path = MEDIA / "robotransfer_matched_pair.jpg"
    canvas.save(contact_path, quality=94)

    ref_path = BENCH / "generations/_shared/edited_first_frame" / f"{source_id}__{request_id}.png"
    src0 = read_frame(source_path, 0)
    ref = Image.open(ref_path).convert("RGB")
    ref_w, ref_h = 480, 480
    ref_canvas = Image.new("RGB", (2 * ref_w, ref_h + 30), "white")
    ref_canvas.paste(src0.resize((ref_w, ref_h)), (0, 0))
    ref_canvas.paste(ref.resize((ref_w, ref_h)), (ref_w, 0))
    ref_draw = ImageDraw.Draw(ref_canvas)
    ref_draw.text((8, ref_h + 8), "Source frame 0", fill="black")
    ref_draw.text((ref_w + 8, ref_h + 8), "Qwen-Image-Edit-2511 first-frame reference", fill="black")
    ref_pair_path = MEDIA / "robotransfer_reference_pair.jpg"
    ref_canvas.save(ref_pair_path, quality=94)

    return {
        "source_video": str(source_path.relative_to(REPO)),
        "reference_image": str(ref_path.relative_to(REPO)),
        "target_source_frames": list(TARGET_SOURCE_FRAMES),
        "output_frame_indices": frame_indices,
        "contact_sheet": str(contact_path.relative_to(REPO)),
        "contact_sheet_sha256": sha256(contact_path),
        "reference_pair_sheet": str(ref_pair_path.relative_to(REPO)),
        "reference_pair_sha256": sha256(ref_pair_path),
        "sample_input_fingerprints": {
            str(p.relative_to(REPO)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in [source_path, ref_path, *(d / "output_canonical.mp4" for d in dirs.values())]
        },
    }


def main() -> None:
    by_run = {run: successful(run) for run in RUNS}
    common = set.intersection(*(set(by_run[run]) for run in RUNS))
    assignments = {}
    for line in (BENCH / "assignments_all.jsonl").read_text().splitlines():
        row = json.loads(line)
        assignments[(row["source_id"], row["request_id"])] = row

    domains = Counter(assignments[key]["domain"] for key in common if key in assignments)
    source_sets = Counter(assignments[key]["source_set"] for key in common if key in assignments)
    pilot = REPO / "manuscript/fig/src/build/qual_gate.json"
    pilot_rows = json.loads(pilot.read_text())
    pilot_units = set(pilot_rows)
    shared_pilot = common.intersection((u.rsplit("__", 1)[0], u.rsplit("__", 1)[1]) for u in pilot_units)
    pilot_claim = historical_pilot_claim_audit()

    source_id, request_id = SAMPLE
    key = (source_id, request_id)
    if key not in common:
        raise RuntimeError(f"selected sample is not a successful matched pair: {key}")
    records = {run: by_run[run][key] for run in RUNS}
    sample = build_montages(records, source_id, request_id)
    def run_summary(rec: dict) -> dict:
        extra = rec.get("extra", {})
        return {
            "seconds": rec.get("seconds"),
            "seed": rec.get("seed"),
            "checkpoint": extra.get("checkpoint"),
            "resolution": extra.get("resolution"),
            "frames": extra.get("frames"),
            "fps": extra.get("fps"),
            "steps": extra.get("steps"),
            "frame_policy": extra.get("frame_policy"),
        }

    result = {
        "audit_scope": "existing cached system-generation outputs; no generation or rescoring run",
        "runs": {
            run: {"successful_outputs_with_files": len(by_run[run]), "checkpoint": "see generation.json records"}
            for run in RUNS
        },
        "common_source_request_pairs": len(common),
        "common_pairs_by_domain": dict(sorted(domains.items())),
        "common_pairs_by_source_set": dict(sorted(source_sets.items())),
        "historical_shared_pilot_units": len(shared_pilot),
        "pilot_metric_limit": pilot_claim["interpretation_limit"],
        "historical_sourcevideo_pilot_claim_audit": pilot_claim,
        "system_scope": "robotransfer_sv_system = Qwen-Image-Edit-2511 first-frame adapter + RoboTransfer geometry-conditioned video generation. The first-frame construction is the benchmark wrapper, not a claim of exact reproduction of the paper's full reference-construction pipeline.",
        "selected_pair": {
            "source_id": source_id,
            "request_id": request_id,
            "domain": assignments[key]["domain"],
            "tier": assignments[key]["tier"],
            "h3": run_summary(records["h3_sv"]),
            "robotransfer_system": run_summary(records["robotransfer_sv_system"]),
            **sample,
        },
        "evaluation_status": "qualitative matched raw output only; no independent joint-validity estimate, CI, cost-per-valid-pair, or effective yield",
    }
    out = OUT / "robottransfer_pair_audit.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "common_pairs": len(common), "domains": dict(sorted(domains.items())), "shared_pilot": len(shared_pilot), "sample": key}, indent=2))


if __name__ == "__main__":
    main()
