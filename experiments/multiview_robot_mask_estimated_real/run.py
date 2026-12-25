#!/usr/bin/env python3
"""Matched real-video robot-mask ablation using the production segmenter and H3 runner."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
MV = REPO / "outputs/multiview"
DATA = MV / "data"
DATA_MA = MV / "data_ma"
BASE = MV / "runs_turbo/warp_fillindep"
OUT = Path(os.environ.get("UNIROBO_MASK_RUNS", str(MV / "mask_real"))) / "20261027-groundedrh20t_h3mask"
MASKS = OUT / "masks"
MASK_DATA = OUT / "data_estimated"
MODEL_RUNS = OUT / "model_runs"
EDITS = ["scene", "material", "lighting"]
METHOD_BASE = "warp_fillindep"
METHOD_MASK = "warp_fillindep_robotsrc"


def metadata(root: Path, ep: str) -> dict:
    return json.loads((root / ep / "meta.json").read_text())


def view_file(root: Path, ep: str, view: str) -> dict:
    z = np.load(root / ep / f"view_{view}.npz")
    return {k: z[k] for k in z.files}


def packed_mask(ep: str, view: str) -> np.ndarray:
    return np.load(MASKS / ep / f"{view}.npz")["mask"].astype(bool)


def read_video(path: Path) -> np.ndarray:
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    try:
        n = r.count_frames()
        first = r.get_data(0)
        out = np.empty((n, *first.shape), dtype=first.dtype)
        out[0] = first
        for i in range(1, n):
            out[i] = r.get_data(i)
        return out
    finally:
        r.close()


def estimate_masks(episodes: list[str]) -> dict:
    sys.path.insert(0, str(REPO / "src"))
    from manyworlds.engine.robot_segmenter import GroundedSam2, SegmenterConfig
    from manyworlds.multiview.data import load_meta

    segmenter = GroundedSam2(SegmenterConfig(text="robotic arm.", batch_size=4))
    stats, n_frames, coverage, empty, box_counts = {}, 0, [], 0, []
    for ep in episodes:
        meta = load_meta(DATA / ep)
        dest = MASKS / ep
        dest.mkdir(parents=True, exist_ok=True)
        for view in meta["views"]:
            target = dest / f"{view}.npz"
            if target.exists():
                mask = np.load(target)["mask"].astype(bool)
                counts = np.load(target)["boxes"].tolist()
            else:
                import imageio.v2 as imageio
                reader = imageio.get_reader(str(DATA / ep / f"source_{view}.mp4"))
                masks, counts = [], []
                try:
                    chunk = []
                    for frame in reader:
                        chunk.append(frame)
                        if len(chunk) == 4:
                            m, c = segmenter.segment(chunk)
                            masks.extend(m); counts.extend(c); chunk = []
                    if chunk:
                        m, c = segmenter.segment(chunk)
                        masks.extend(m); counts.extend(c)
                finally:
                    reader.close()
                mask = np.stack(masks)
                np.savez_compressed(target, mask=mask.astype(np.uint8), boxes=np.asarray(counts, np.int16))
            n_frames += len(mask)
            empty += int((mask.reshape(len(mask), -1).sum(1) == 0).sum())
            coverage.extend(mask.reshape(len(mask), -1).mean(1).tolist())
            box_counts.extend(counts)
        print(f"MASKED {ep}", flush=True)
    stats = {"estimator": "Grounding-DINO + SAM2.1", "prompt": "robotic arm.",
             "frames": n_frames, "empty_frame_rate": empty / max(1, n_frames),
             "mean_pixel_coverage": float(np.mean(coverage)),
             "median_pixel_coverage": float(np.median(coverage)),
             "mean_boxes_per_frame": float(np.mean(box_counts))}
    (OUT / "mask_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def prepare_mask_data(episodes: list[str]) -> None:
    if not DATA_MA.exists():
        raise FileNotFoundError(DATA_MA)
    MASK_DATA.mkdir(parents=True, exist_ok=True)
    for ep in episodes:
        src, dst = DATA_MA / ep, MASK_DATA / ep
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "meta.json", dst / "meta.json")
        for view in metadata(DATA_MA, ep)["views"]:
            path = dst / f"view_{view}.npz"
            z = view_file(DATA_MA, ep, view)
            rgb = z["rgb"]
            mask = packed_mask(ep, view)
            if mask.shape != rgb.shape[:3]:
                raise ValueError(f"Mask/RGB shape mismatch: {ep}/{view}: {mask.shape} != {rgb.shape[:3]}")
            dyn = np.unpackbits(z["dyn"], axis=-1)[..., :rgb.shape[2]].astype(bool) | mask
            z["robot"] = np.packbits(mask, axis=-1)
            z["dyn"] = np.packbits(dyn, axis=-1)
            np.savez_compressed(path, **z)
        print(f"PREPARED {ep}", flush=True)


def ensure_anchor_links(episodes: list[str]) -> None:
    root = MODEL_RUNS / "runs_turbo/indep"
    root.mkdir(parents=True, exist_ok=True)
    for ep in episodes:
        for edit in EDITS:
            key = f"{ep}__{edit}__seed42"
            src = BASE.parent / "indep" / key
            if not (src / "done.json").exists():
                raise FileNotFoundError(f"Missing independent anchor: {src}")
            dst = root / key
            if not dst.exists():
                dst.symlink_to(src, target_is_directory=True)


def generate(episodes: list[str]) -> None:
    ensure_anchor_links(episodes)
    cmd = [sys.executable, str(REPO / "experiments/multiview/run_h3.py"),
           "--methods", "warp:fill=indep;robot=src", "--episodes", ",".join(episodes),
           "--edits", ",".join(EDITS), "--seed", "42", "--turbo", "--cpu-offload", "--skip-ops",
           "--data-root", str(MASK_DATA), "--output-root", str(MODEL_RUNS)]
    dss = Path(os.path.expandvars("${MANYWORLDS_HOME}/MODELS/ClickWorld/third_party/H3-World/DiffSynth-Studio-h3-v2"))
    env = dict(os.environ)
    env.update(DIFFSYNTH_SKIP_DOWNLOAD="True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1")
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("UNIROBO_H3_GPU", "0")
    env["PYTHONPATH"] = f"{dss}:{REPO / 'src'}:{env.get('PYTHONPATH', '')}"
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def resize(frames: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2
    if frames.shape[1:3] == (h, w):
        return frames
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])


def episode_ci(rows: list[dict], field: str, draws: int = 5000, seed: int = 7) -> dict:
    eps = sorted({r["episode"] for r in rows})
    by_ep = {e: [r[field] for r in rows if r["episode"] == e and r.get(field) is not None] for e in eps}
    vals = np.asarray([np.mean(by_ep[e]) for e in eps if by_ep[e]], float)
    if len(vals) < 2:
        return {"mean": float(vals.mean()), "ci95": None, "episodes": len(vals)}
    rng = np.random.default_rng(seed)
    samples = np.asarray([np.mean(rng.choice(vals, len(vals), replace=True)) for _ in range(draws)])
    return {"mean": float(vals.mean()), "ci95": [float(x) for x in np.percentile(samples, [2.5, 97.5])], "episodes": len(vals)}


def evaluate(episodes: list[str], mask_stats: dict, seed: int = 42,
             h3_output_root: Path = MODEL_RUNS, baseline_root: Path = BASE,
             result_dir: Path = EXP, result_name: str = "") -> dict:
    sys.path.insert(0, str(REPO / "src"))
    from manyworlds.multiview import geometry as G, metrics
    from manyworlds.multiview.data import load_meta, load_view

    rows = []
    for ep in episodes:
        meta = load_meta(DATA_MA / ep)
        views = {v: load_view(DATA_MA / ep, v) for v in meta["views"]}
        source_floor = metrics.pair_stats(views, {v: views[v]["rgb"] for v in meta["views"]})["dE"]
        for v in meta["views"]:
            m = packed_mask(ep, v)
            views[v]["robot"] = m
            views[v]["dyn"] |= m
        anchor = meta["anchor_view"]
        T = meta["num_frames"]
        free = {}
        for v in meta["views"]:
            if v == anchor:
                continue
            known = metrics.known_pixels(views[v], views[anchor], T)
            tokens = G.token_mask(views[v]["robot"], G.latent_t(T), thresh=0.5)
            robot_known = np.zeros_like(views[v]["robot"], dtype=bool)
            for l, (a, b) in enumerate(G.latent_frame_ranges(T, tokens.shape[0])):
                robot_known[a:b] = np.kron(tokens[l], np.ones((32, 32)))[None] > 0
            free[v] = known | robot_known
        source_clips = {v: views[v]["rgb"] for v in meta["views"]}
        source_floor_free = metrics.pair_stats(views, source_clips, free=free)["dE"]
        for edit in EDITS:
            key = f"{ep}__{edit}__seed{seed}"
            base_dir = baseline_root / key
            mask_dir = h3_output_root / "runs_turbo/warp_fillindep_robotsrc" / key
            if not (mask_dir / "done.json").exists():
                raise FileNotFoundError(f"Missing generated result: {mask_dir}")
            base_clips = {v: resize(read_video(base_dir / f"{v}.mp4"), meta["height"], meta["width"]) for v in meta["views"]}
            mask_clips = {v: resize(read_video(mask_dir / f"{v}.mp4"), meta["height"], meta["width"]) for v in meta["views"]}
            stat = {}
            for method, clips in [(METHOD_BASE, base_clips), (METHOD_MASK, mask_clips)]:
                cross = metrics.pair_stats(views, clips)
                free_cross = metrics.pair_stats(views, clips, free=free)
                per_view = {v: metrics.per_view(views[v], clips[v]) for v in meta["views"]
                            if v != meta["anchor_view"]}
                stat[method] = {"dE_x": cross["dE"] - source_floor,
                                "dEf_x": free_cross["dE"] - source_floor_free,
                                "dE_raw": cross["dE"], "dEf_raw": free_cross["dE"],
                                "source_floor": source_floor, "per_view": per_view,
                                "bg_dE": float(np.nanmean([x["bg_dE"] for x in per_view.values()])),
                                "robot_ncc_estmask": float(np.nanmean([x["robot_ncc"] for x in per_view.values()]))}
            rows.append({"episode": ep, "edit": edit, "methods": stat,
                         "delta": {k: stat[METHOD_MASK][k] - stat[METHOD_BASE][k]
                                   for k in ("dE_x", "dEf_x", "bg_dE", "robot_ncc_estmask")}})
        print(f"SCORED {ep}", flush=True)
    summary = {}
    for field in ("dE_x", "dEf_x", "bg_dE", "robot_ncc_estmask"):
        data = [{"episode": r["episode"], "delta": r["delta"][field]} for r in rows]
        summary[field] = episode_ci(data, "delta")
    full_cohort = len(episodes) == 12
    result = {"status": "done" if full_cohort else "partial", "dataset": "RH20T cfg1", "episodes": len(episodes), "n_cases": len(rows), "seed": seed,
              "estimator": mask_stats, "methods": [METHOD_BASE, METHOD_MASK], "cases": rows,
              "paired_delta_mask_minus_baseline": summary,
              "metric_note": "robot NCC is computed inside the estimated mask used for conditioning; diagnostic only."}
    stem = result_name or ("results" if full_cohort and seed == 42 else f"seed{seed}_results")
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"{stem}.json").write_text(json.dumps(result, indent=2))
    write_results_md(result, result_dir / f"{stem}.md")
    return result


def write_results_md(result: dict, output_path: Path | None = None) -> None:
    summaries = result["paired_delta_mask_minus_baseline"]
    lines = ["# Experiment: Estimated robot masks for real multi-view editing", "",
             f"Evaluated {result['episodes']} RH20T episodes and {result['n_cases']} paired episode-edit cases (seed {result.get('seed', 42)}).",
             "The same estimated mask was used as the robot region for both methods during scoring."]
    if result["status"] == "done":
        lines.append("95% intervals resample episodes and do not capture generation-seed variability.")
    elif result["episodes"] > 1:
        lines.append(f"This is an interim subset of {result['episodes']} episodes; intervals resample only this subset and do not capture generation-seed variability.")
    else:
        lines.append("This is an interim single-episode pilot; no confidence interval is estimated.")
    lines += ["", "| Outcome | Paired change (estimated mask − no mask) |", "|---|---:|"]
    for k, label in [("dE_x", "Cross-view color error (lower is better)"),
                     ("dEf_x", "Cross-view error outside known tokens (lower is better)"),
                     ("bg_dE", "Edit strength (source change)"),
                     ("robot_ncc_estmask", "Robot-region edge NCC (diagnostic; higher is better)")]:
        s = summaries[k]
        value = (f"{s['mean']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]" if s["ci95"]
                 else f"{s['mean']:+.3f} (single-episode pilot)")
        lines.append(f"| {label} | {value} |")
    m = result["estimator"]
    lines += ["", f"Mask audit: {m['frames']} frames; empty-frame rate {m['empty_frame_rate']:.1%}; mean pixel coverage {m['mean_pixel_coverage']:.1%}; median coverage {m['median_pixel_coverage']:.1%}; mean detections/frame {m['mean_boxes_per_frame']:.2f}.",
              "", "The real dataset has no pixel-level robot-mask ground truth; this segmenter was calibrated on RoboCasa, not RH20T. Robot-region NCC is optimistic because the estimated mask both conditions generation and defines the score region. A lower cross-view error must be interpreted together with edit strength.",
              "", "## Limitations", "", "One seed; synchronized fixed-camera RH20T cfg1 clips; MapAnything geometry; no independent real mask ground truth.", ""]
    if output_path is None:
        stem = "results" if result["status"] == "done" else "pilot_results"
        output_path = EXP / f"{stem}.md"
    output_path.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["all", "masks", "prepare", "generate", "evaluate"], default="all")
    p.add_argument("--episodes", default="", help="comma-separated ids; default is all RH20T episodes")
    p.add_argument("--seed", type=int, default=42, help="seed of the generated H3 outputs being evaluated")
    p.add_argument("--h3-output-root", type=Path, default=MODEL_RUNS,
                   help="output-root passed to run_h3.py (contains runs_turbo/)")
    p.add_argument("--baseline-root", type=Path, default=BASE,
                   help="method directory containing matched no-mask episode-edit-seed folders")
    p.add_argument("--result-dir", type=Path, default=EXP, help="directory for evaluation JSON/Markdown")
    p.add_argument("--result-name", default="", help="result stem; defaults to results or seed{seed}_results")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = a.episodes.split(",") if a.episodes else sorted(p.name for p in DATA.iterdir()
                                                                  if (p / "meta.json").exists() and metadata(DATA, p.name).get("domain") == "rh20t")
    if a.stage in ("all", "masks"):
        mask_stats = estimate_masks(episodes)
    else:
        mask_stats = json.loads((OUT / "mask_stats.json").read_text())
    if a.stage in ("all", "prepare"):
        prepare_mask_data(episodes)
    if a.stage in ("all", "generate"):
        generate(episodes)
    if a.stage in ("all", "evaluate"):
        evaluate(episodes, mask_stats, seed=a.seed, h3_output_root=a.h3_output_root,
                 baseline_root=a.baseline_root, result_dir=a.result_dir, result_name=a.result_name)


if __name__ == "__main__":
    main()
