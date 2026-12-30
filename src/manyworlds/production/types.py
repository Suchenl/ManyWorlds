"""Stable typed interface for ManyWorlds production modes.

The data engine expands an existing executable trajectory. It does not synthesize
an arbitrary action from text. Every mode states which parts of the source
trajectory are immutable, which reference assets may affect the video, and
which deterministic trajectory transforms (if any) are allowed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class ProductionMode(str, Enum):
    SCENE_REBIRTH = "scene_rebirth"
    OBJECT_REBIRTH = "object_rebirth"
    CAMERA_TRANSFER = "camera_transfer"
    MULTIVIEW_SET = "multiview_set"
    APPEARANCE_TRANSFER = "appearance_transfer"
    TRAJECTORY_DERIVED = "trajectory_derived"


class ReferenceRole(str, Enum):
    SCENE = "scene"
    OBJECT = "object"
    APPEARANCE = "appearance"
    ANCHOR_VIDEO = "anchor_video"
    CAMERA_EXAMPLE = "camera_example"


class GripperDirective(str, Enum):
    """How the prompt may treat contact-sensitive gripper geometry."""

    PRESERVE = "preserve"
    CONTACT_ADAPT = "contact_adapt"
    FIXED_APERTURE = "fixed_aperture"
    AUTO_COMPATIBLE_OBJECT = "auto_compatible_object"


@dataclass(frozen=True)
class ReferenceAsset:
    path: str
    role: ReferenceRole
    media_type: str = "image"
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProductionRequest:
    mode: ProductionMode
    source_action: Any
    embodiment_id: str
    # Optional during semantic planning. Final generation must bind the
    # compiled Visual Action before the frozen video model is called.
    visual_action: Any | None = None
    camera: Any = None
    references: Sequence[ReferenceAsset] = ()
    task_text: str = ""
    action_text: str = ""
    user_instruction: str = ""
    scene_spec: Mapping[str, Any] = field(default_factory=dict)
    measured_aperture_m: Sequence[float] | None = None
    target_camera: Any | None = None
    transform_spec: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SemanticPlan:
    """Auditable structured output of the optional resident VLM planner."""

    mode: ProductionMode
    task_summary: str
    action_summary: str
    scene_description: str
    object_description: str = ""
    object_width_m: float | None = None
    object_width_source: str = ""
    object_size_class: str = ""
    grasp_axis: str = ""
    grasp_affordance: str = ""
    gripper_directive: GripperDirective = GripperDirective.PRESERVE
    target_aperture_m: float | None = None
    camera_instruction: str = ""
    appearance_instruction: str = ""
    preserve: tuple[str, ...] = (
        "robot embodiment identity",
        "arm and wrist trajectory",
        "action timing",
    )
    allowed_deviations: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = (
        "extra robot instances",
        "object teleportation",
        "object spawning after frame 0",
        "gross robot-object interpenetration",
    )
    planner_provenance: str = "rule_based"
    confidence: float = 1.0
    notes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.object_width_m is not None and self.object_width_m <= 0:
            raise ValueError("object_width_m must be positive")
        if self.target_aperture_m is not None and self.target_aperture_m < 0:
            raise ValueError("target_aperture_m must be non-negative")
