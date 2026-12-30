"""Target selection, object names, IO for the W8 pseudo-GT pipeline (no heavy imports)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..paths import BENCH_OUT, REPO

# PSEUDO_GT_OUT: alternative output root (sim validation); PSEUDO_GT_HIDE_GT=1: build as if the source had no GT
# except proprioceptive gripper state, and track the hidden GT keypoints as probe queries
OUT = Path(os.environ.get("PSEUDO_GT_OUT") or BENCH_OUT / "pseudo_gt")
# PSEUDO_GT_SOURCES: alternative sources root (dataset pool: outputs/dataset/sources)
SOURCES_ROOT = Path(os.environ.get("PSEUDO_GT_SOURCES") or BENCH_OUT / "sources")
HIDE_GT = os.environ.get("PSEUDO_GT_HIDE_GT") == "1"
KEEP_WHEN_HIDDEN = ("gripper_closed",)
OBJECTS_CFG = REPO / "configs" / "bench" / "pseudo_gt_objects.json"
OBJECTS_VLM_CFG = REPO / "configs" / "bench" / "pseudo_gt_objects_vlm.json"  # step-2 refinement, per source id
SKIP_DOMAINS = {"robocasa", "robotwin"}
PSEUDO_KEYS = ("robot_mask", "object_mask", "object_centroid", "contact", "object_at_rest",
               "keypoints", "keypoint_visible", "keypoint_names")
MODEL_VERSIONS = {
    "locator": "nvidia/LocateAnything-3B (local HF snapshot, hybrid decoding, sdpa)",
    "segmenter": "facebook/sam3.1 sam3.1_multiplex.pt (box+text prompt, W1 Sam3Segmenter)",
    "propagator_fallback": "facebook/sam2.1-hiera-large (seeded by the SAM 3.1 prompt-frame mask, W1 Sam2PromptSegmenter)",
    "tracker": "facebook/cowtracker cow_tracker_model.pth (windowed, W1 CoWTrackerWrapper)",
}


def source_dir(sid: str) -> Path:
    return SOURCES_ROOT / sid


def out_dir(sid: str) -> Path:
    return OUT / sid


def load_source(sid: str) -> dict:
    return json.loads((source_dir(sid) / "source.json").read_text())


def original_source(sid: str) -> dict:
    """source.json as it was before ``apply`` (backup), else the live file."""
    for b in (out_dir(sid) / "source.orig.json", BENCH_OUT / "pseudo_gt" / sid / "source.orig.json"):
        if b.exists():
            return json.loads(b.read_text())
    return load_source(sid)


def dataset_of(s: dict) -> str:
    return str(s.get("extra", {}).get("w4b_dataset") or s["domain"])


def targets(domains: set[str] | None = None) -> list[str]:
    """Broad-tier real/extra sources with pending GT keys (LIBERO has none pending and drops out)."""
    out = []
    for p in sorted(SOURCES_ROOT.glob("*/source.json")):
        s = json.loads(p.read_text())
        if s["tier"] != "broad" or s["domain"] in SKIP_DOMAINS:
            continue
        s = original_source(s["source_id"])
        if not s.get("extra", {}).get("gt_pending"):
            continue
        if domains and s["domain"] not in domains and dataset_of(s) not in domains:
            continue
        out.append(s["source_id"])
    return out


def object_name(s: dict) -> str | None:
    """VLM-refined per-source phrase > PSEUDO_GT_PHRASES files (source id or task sentence -> phrase) >
    hand-written config (by source prefix, by task)."""
    task = (s.get("task_sentence") or s.get("task") or "").strip()
    if OBJECTS_VLM_CFG.exists():
        v = json.loads(OBJECTS_VLM_CFG.read_text()).get("by_source_id", {}).get(s["source_id"])
        if v and v.get("phrase"):
            return v["phrase"]
    for f in filter(None, os.environ.get("PSEUDO_GT_PHRASES", "").split(os.pathsep)):
        d = json.loads(Path(f).read_text())
        if s["source_id"] in d or task in d:
            return d.get(s["source_id"], d.get(task))
    cfg = json.loads(OBJECTS_CFG.read_text())
    for pre, name in cfg["by_source"].items():
        if s["source_id"].startswith(pre):
            return name
    task = (s.get("task_sentence") or s.get("task") or "").strip()
    bt = cfg["by_task"]
    if task in bt:
        return bt[task]
    for k, v in bt.items():
        if len(k) >= 40 and task.startswith(k.rstrip()):
            return v
    return s.get("extra", {}).get("object_name")


# Calibrated real-source keypoint names -> W1 keypoint_groups convention (ee patterns gripper_base/eef/...,
# "<arm>/<part>" for bimanual). DROID "fingertip" is the TCP between the fingers (a single point, not a tip pair);
# AgiBot gripper_closed columns are [left, right] (state/effector/position order).
KP_ALIAS = {"fingertip": "eef", "tcp": "eef", "left_flange": "left/eef", "right_flange": "right/eef"}


def alias_keypoint_names(names) -> np.ndarray | None:
    """Renamed array if any alias applies, else None."""
    names = [str(n) for n in names]
    if not any(n in KP_ALIAS for n in names):
        return None
    return np.asarray([KP_ALIAS.get(n, n) for n in names])


def n_grippers(gt: dict) -> int:
    g = gt.get("gripper_closed")
    if g is not None and g.ndim == 2:
        return int(g.shape[1])
    return 1


def is_bimanual(s: dict, gt: dict) -> bool:
    if n_grippers(gt) == 2:
        return True
    txt = (s.get("robot_description", "") + " " + s.get("embodiment", "")).lower()
    return any(k in txt for k in ("dual", "bimanual", "two ", "aloha", "humanoid"))


def read_video(path, max_frames: int | None = None) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def load_gt(path, width: int) -> dict:
    d = np.load(path, allow_pickle=True)
    gt = {k: d[k] for k in d.files}
    for k in ("robot_mask", "object_mask"):
        if k in gt and gt[k].dtype == np.uint8 and gt[k].shape[-1] != width:
            gt[k] = np.unpackbits(gt[k], axis=-1, count=width).astype(bool)
    return gt


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default))


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
