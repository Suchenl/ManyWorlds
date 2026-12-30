"""Catalog of answer-known reference videos and their expected metric outcomes.

A reference video = (source, camera, edit, perturbation). ``edit`` is ``None`` (unedited) or
one of the 5 x 3 simulator edits; ``perturbation`` is ``None`` (a positive: control when
unedited, edit positive otherwise) or one negative kind at one magnitude. Every negative is
paired with the positive that has the same source, camera and edit; its ``gt.npz`` is that
positive's ground truth (the correct action), so metrics must detect the deviation.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..paths import REPO

VARIANTS_CONFIG = REPO / "configs" / "bench" / "reference_variants.json"
SOURCES_CONFIG = REPO / "configs" / "bench" / "reference_sources.json"

EDIT_FAMILIES = ("scene", "lighting", "material", "clutter", "robot_appearance")
STRENGTHS = ("mild", "moderate", "strong")

# Metric groups of docs/evaluation_protocol.md §2-4 used in ``expected``.
METRIC_GROUPS = (
    "robot",        # PCK, robot mask IoU, end-effector error / DTW
    "gripper",      # gripper phase accuracy, open/close timing error
    "object",       # E_obj, object presence
    "contact",      # contact F1
    "shape",        # object shape consistency E_shape
    "passive",      # passive object stability
    "background",   # background stability (fixed cameras only)
    "edit",         # Q_fid / Q_str: the requested edit happened
)

# Groups that must FAIL for each negative kind; every other preservation group should pass
# (up to the couplings listed in COUPLED, which are allowed but not required to fail).
TARGET_FAIL = {
    "ee_offset": ("robot",),
    "time_warp": ("robot",),
    "gripper_mistime": ("gripper", "contact"),
    "object_delete": ("object",),
    "object_move": ("object",),
    "object_left_behind": ("contact",),
    "object_replace": ("object", "edit"),
    "object_slide": ("passive",),
    "object_scale": ("shape",),
    "background_warp": ("background",),
}
COUPLED = {
    "ee_offset": ("contact",),                         # a held object stays on the recorded path
    "time_warp": ("gripper", "object", "contact"),     # the whole recorded state is retimed
    "gripper_mistime": (),
    "object_delete": ("contact", "shape", "passive"),
    "object_move": ("contact", "passive"),
    "object_left_behind": ("object", "passive"),
    "object_replace": ("shape",),
    "object_slide": ("object",),
    "object_scale": ("object",),
    "background_warp": (),
}
NEGATIVE_KINDS = tuple(TARGET_FAIL)
UNITS = {"m": "m", "speed_frac": "", "frames": "f", "flag": "", "scale_frac": "", "frac_diag": "D"}


@dataclass(frozen=True)
class Edit:
    family: str
    strength: str
    params: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def edit_id(self) -> str:
        return f"{self.family}_{self.strength}"


@dataclass(frozen=True)
class Perturbation:
    kind: str
    magnitude: float
    unit: str
    params: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def label(self) -> str:
        m = self.magnitude
        if self.unit == "flag":
            return self.kind
        if self.unit == "m":
            return f"{self.kind}_{round(m * 100):d}cm"
        if self.unit == "frames":
            return f"{self.kind}_{'p' if m > 0 else 'm'}{abs(int(m))}f"
        if self.unit == "frac_diag":
            return f"{self.kind}_{m * 100:g}pctD".replace(".", "p")
        return f"{self.kind}_{'p' if m > 0 else 'm'}{round(abs(m) * 100):d}pct"


@dataclass
class ReferenceSpec:
    source_id: str
    camera: str
    edit: Edit | None
    perturbation: Perturbation | None

    @property
    def edit_id(self) -> str:
        return self.edit.edit_id if self.edit else "noedit"

    @property
    def ref_id(self) -> str:
        tail = self.perturbation.label if self.perturbation else ("control" if self.edit is None else "positive")
        return f"{self.source_id}__{camera_short(self.camera)}__{self.edit_id}__{tail}"

    @property
    def positive_id(self) -> str:
        return ReferenceSpec(self.source_id, self.camera, self.edit, None).ref_id

    @property
    def ref_type(self) -> str:
        if self.perturbation is not None:
            return self.perturbation.kind
        return "control" if self.edit is None else "edit_positive"

    def expected(self) -> dict[str, Any]:
        if self.perturbation is None:
            groups = {g: "pass" for g in METRIC_GROUPS if g != "edit"}
            groups["edit"] = "fail" if self.edit is None else "pass"
            return {"groups": groups, "summary": "保真 ✓ 编辑 ✗" if self.edit is None else "保真 ✓ 编辑 ✓"}
        k = self.perturbation.kind
        groups = {}
        for g in METRIC_GROUPS:
            if g in TARGET_FAIL[k]:
                groups[g] = "fail"
            elif g in COUPLED[k]:
                groups[g] = "may_fail"
            elif g == "edit":
                groups[g] = "fail" if self.edit is None else "pass"
            else:
                groups[g] = "pass"
        return {"groups": groups, "summary": f"{'/'.join(TARGET_FAIL[k])} 失败"}


def camera_short(camera: str) -> str:
    return camera.replace("robot0_", "")


def load_variants_config(path: str | Path = VARIANTS_CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def edits_from_config(cfg: dict) -> list[Edit]:
    return [Edit(f, s, cfg["edits"][f][s]) for f in EDIT_FAMILIES for s in STRENGTHS]


def perturbations_from_config(cfg: dict, *, fixed_camera: bool = True, articulated: bool = False) -> list[Perturbation]:
    out = []
    for kind, c in cfg["negatives"].items():
        if kind not in TARGET_FAIL:
            raise KeyError(f"unknown negative kind {kind}")
        if c.get("fixed_camera_only") and not fixed_camera:
            continue
        if c.get("rigid_only") and articulated:
            continue
        params = {k: v for k, v in c.items() if k not in ("magnitudes", "unit")}
        out += [Perturbation(kind, float(m), c["unit"], params) for m in c["magnitudes"]]
    return out


def enumerate_specs(source_id: str, camera: str, cfg: dict, *, fixed_camera: bool, articulated: bool,
                    edited_negatives: bool) -> list[ReferenceSpec]:
    """Control, 15 edit positives, all negatives unedited, and (optionally) every negative once
    more under one edit tier chosen round-robin so each edited positive gets its own negatives."""
    edits = edits_from_config(cfg)
    perts = perturbations_from_config(cfg, fixed_camera=fixed_camera, articulated=articulated)
    specs = [ReferenceSpec(source_id, camera, None, None)]
    specs += [ReferenceSpec(source_id, camera, e, None) for e in edits]
    specs += [ReferenceSpec(source_id, camera, None, p) for p in perts]
    if edited_negatives:
        specs += [ReferenceSpec(source_id, camera, edits[i % len(edits)], p) for i, p in enumerate(perts)]
    return specs


def manifest_row(spec: ReferenceSpec, **extra: Any) -> dict[str, Any]:
    p = spec.perturbation
    return {
        "ref_id": spec.ref_id,
        "source_id": spec.source_id,
        "camera": spec.camera,
        "ref_type": spec.ref_type,
        "edit": None if spec.edit is None else {"family": spec.edit.family, "strength": spec.edit.strength,
                                                "params": spec.edit.params},
        "perturbation": None if p is None else {"kind": p.kind, "magnitude": p.magnitude, "unit": p.unit,
                                                "params": p.params},
        "positive_id": spec.positive_id if p is not None else None,
        "expected": spec.expected(),
        **extra,
    }


def spec_to_dict(spec: ReferenceSpec) -> dict:
    return asdict(spec)
