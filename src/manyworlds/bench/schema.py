"""Shared records for UniRobo-Bench. Every workstream reads and writes these; change only with a handoff note.

On-disk layout (under ``outputs/bench/``):
  sources/<source_id>/source.mp4        source video (native resolution, constant fps)
  sources/<source_id>/gt.npz            per-frame ground truth, keys listed in GT_KEYS
  sources/<source_id>/source.json       SourceRecord
  requests.jsonl                        EditRequest per line
  assignments.jsonl                     {"source_id", "request_id", "tier"} per line
  generations/<model>/<source_id>__<request_id>/output.mp4 + generation.json (GenerationRecord)
  scores/<model>/<source_id>__<request_id>.json            ScoreRecord
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Domain = Literal["robocasa", "robotwin", "droid", "robomind2"]
GtKind = Literal["exact", "calibrated", "tracker_pseudo"]
Tier = Literal["dense", "broad", "calibration"]
EditFamily = Literal["scene", "lighting", "material", "clutter", "robot_appearance"]
Strength = Literal["mild", "moderate", "strong"]
Track = Literal["source_video", "action_only", "source_video_ref"]

# gt.npz keys. T = frames, K = robot keypoints, H x W = frame size. Coordinates are pixels.
GT_KEYS = {
    "keypoints": "(T, K, 2) float32 projected robot keypoints",
    "keypoint_visible": "(T, K) bool",
    "keypoint_names": "(K,) str",
    "robot_mask": "(T, H, W) bool, may be stored packed via np.packbits on the last axis",
    "gripper_closed": "(T,) or (T, n_grippers) bool",
    "gripper_aperture_m": "(T,) or (T, n_grippers) float32 realized aperture, NaN if unknown",
    "object_mask": "(T, H, W) bool, manipulated object or articulated part",
    "object_centroid": "(T, 2) float32, NaN where absent",
    "contact": "(T,) bool",
    "object_at_rest": "(T,) bool",
}


@dataclass
class SourceRecord:
    source_id: str
    domain: Domain
    tier: Tier
    embodiment: str                    # e.g. "pandamobile", "aloha-agilex", "franka+ur5"
    task: str
    interaction_type: str              # pick_place | articulated | fine_contact | bimanual | other
    camera: str                        # e.g. "agentview_left", "head", "wrist_left"
    camera_moving: bool
    scene_condition: str               # clean | randomized | real
    video_path: str
    gt_path: str
    gt_kind: GtKind
    fps: float
    num_frames: int
    width: int
    height: int
    robot_description: str = ""
    task_sentence: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EditRequest:
    request_id: str                    # e.g. "lighting_strong"
    family: EditFamily
    strength: Strength
    text: str                          # frozen edit description, always asks for real-world footage
    fidelity_question: str             # yes/no question that the edit makes true
    reference_images: list[str] = field(default_factory=list)


@dataclass
class GenerationRecord:
    model: str
    track: Track
    source_id: str
    request_id: str
    output_path: str
    seed: int | None
    prompt: str
    inputs: dict[str, Any] = field(default_factory=dict)   # control videos, reference images, etc.
    status: Literal["ok", "unsupported", "failed"] = "ok"
    seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoreRecord:
    model: str
    source_id: str
    request_id: str
    metrics: dict[str, float | None]   # metric name -> value; None = not applicable
    usable: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj, indent=2, ensure_ascii=False))


def read_jsonl(path: str | Path, cls: type | None = None) -> list[Any]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [cls(**r) for r in rows] if cls else rows


def write_jsonl(rows: list[Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r, ensure_ascii=False) + "\n")
