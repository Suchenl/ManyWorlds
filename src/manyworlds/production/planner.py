"""Semantic-planner abstraction.

A resident VLM may parse reference images and action metadata into a structured
SemanticPlan.  Its output is advisory: metric geometry and acceptance remain
deterministic compiler/verifier responsibilities.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Protocol

import numpy as np

from .registry import contract_for
from .types import (
    GripperDirective,
    ProductionMode,
    ProductionRequest,
    SemanticPlan,
)


class SemanticPlanner(Protocol):
    def plan(self, request: ProductionRequest) -> SemanticPlan: ...


def _contact_aperture(request: ProductionRequest) -> float | None:
    if request.measured_aperture_m is None:
        return None
    arr = np.asarray(request.measured_aperture_m, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("measured_aperture_m must be a non-empty 1-D sequence")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("measured_aperture_m must contain legal physical apertures")
    start = max(0, int(np.floor(0.75 * len(arr))))
    return float(np.median(arr[start:]))


class RuleBasedSemanticPlanner:
    """Deterministic fallback for runs that do not require visual parsing."""

    def plan(self, request: ProductionRequest) -> SemanticPlan:
        aperture = _contact_aperture(request)
        scene = str(request.scene_spec.get("description", "")).strip()
        object_desc = str(request.scene_spec.get("object", "")).strip()
        object_width = request.scene_spec.get("object_width_m")
        if object_width is not None:
            object_width = float(object_width)

        directive = contract_for(request.mode).default_gripper
        allowed: tuple[str, ...] = ()
        if request.mode is ProductionMode.OBJECT_REBIRTH and object_desc:
            directive = GripperDirective.PRESERVE
        if bool(request.scene_spec.get("allow_contact_gripper_adaptation", False)):
            directive = GripperDirective.CONTACT_ADAPT
            allowed = ("contact-sensitive gripper aperture",)

        camera_instruction = ""
        if request.mode in (ProductionMode.CAMERA_TRANSFER, ProductionMode.MULTIVIEW_SET):
            camera_instruction = (
                "Use the target camera encoded by the target Visual Action; anchor "
                "reference media provides appearance/scene identity only."
            )

        appearance_instruction = ""
        if request.mode is ProductionMode.APPEARANCE_TRANSFER:
            appearance_instruction = (
                "Transfer only robot visual/PBR appearance; preserve visual geometry, "
                "collision geometry, kinematics, controller, and trajectory."
            )

        return SemanticPlan(
            mode=request.mode,
            task_summary=request.task_text or request.user_instruction,
            action_summary=request.action_text or request.task_text,
            scene_description=scene,
            object_description=object_desc,
            object_width_m=object_width,
            object_width_source="scene_spec" if object_width is not None else "",
            gripper_directive=directive,
            target_aperture_m=aperture if directive is GripperDirective.FIXED_APERTURE else None,
            camera_instruction=camera_instruction,
            appearance_instruction=appearance_instruction,
            allowed_deviations=allowed,
            planner_provenance="rule_based",
        )



class HybridSemanticPlanner:
    """Route structured requests through deterministic parsing and call a VLM only
    when an unstructured reference actually needs semantic interpretation.

    This is the production default for efficiency: camera/multiview requests and
    fully specified scene/object/appearance requests should not pay a VLM call.
    """

    def __init__(
        self,
        vlm: SemanticPlanner,
        *,
        fallback: SemanticPlanner | None = None,
    ) -> None:
        self.vlm = vlm
        self.fallback = fallback or RuleBasedSemanticPlanner()

    @staticmethod
    def requires_vlm(request: ProductionRequest) -> bool:
        metadata = dict(request.metadata)
        if bool(metadata.get("force_semantic_vlm", False)):
            return True
        if bool(metadata.get("disable_semantic_vlm", False)):
            return False

        # Explicit structured specifications are already machine-readable.
        if request.mode is ProductionMode.APPEARANCE_TRANSFER:
            if request.scene_spec.get("appearance_spec"):
                return False
        if request.mode is ProductionMode.OBJECT_REBIRTH:
            if request.scene_spec.get("object") and (
                request.scene_spec.get("object_width_m") is not None
                or request.scene_spec.get("object_asset_id")
            ):
                return False

        # Only unlabeled/underspecified visual references need semantic parsing.
        for ref in request.references:
            if ref.media_type != "image":
                continue
            if bool(ref.metadata.get("needs_semantic_parse", False)):
                return True
            if not ref.description.strip():
                return True
        return False

    def plan(self, request: ProductionRequest) -> SemanticPlan:
        if self.requires_vlm(request):
            return self.vlm.plan(request)
        return self.fallback.plan(request)


class HTTPVLMPlannerClient:
    """Client for a long-lived multimodal semantic-planner service."""

    def __init__(self, endpoint: str, *, timeout_sec: int = 600):
        self.endpoint = endpoint.rstrip("/")
        self.timeout_sec = int(timeout_sec)

    def plan(self, request: ProductionRequest) -> SemanticPlan:
        body = {
            "mode": request.mode.value,
            "embodiment_id": request.embodiment_id,
            "task_text": request.task_text,
            "action_text": request.action_text,
            "user_instruction": request.user_instruction,
            "scene_spec": dict(request.scene_spec),
            "references": [
                {
                    "path": x.path,
                    "role": x.role.value,
                    "media_type": x.media_type,
                    "description": x.description,
                    "metadata": dict(x.metadata),
                }
                for x in request.references
            ],
            "measured_aperture_m": (
                list(request.measured_aperture_m)
                if request.measured_aperture_m is not None
                else None
            ),
            "target_camera": request.target_camera,
            "transform_spec": dict(request.transform_spec),
            "metadata": dict(request.metadata),
        }
        req = urllib.request.Request(
            self.endpoint + "/v1/plan",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return SemanticPlan(
            mode=ProductionMode(raw["mode"]),
            task_summary=str(raw.get("task_summary", "")),
            action_summary=str(raw.get("action_summary", "")),
            scene_description=str(raw.get("scene_description", "")),
            object_description=str(raw.get("object_description", "")),
            object_width_m=raw.get("object_width_m"),
            object_width_source=str(raw.get("object_width_source", "")),
            object_size_class=str(raw.get("object_size_class", "")),
            grasp_axis=str(raw.get("grasp_axis", "")),
            grasp_affordance=str(raw.get("grasp_affordance", "")),
            gripper_directive=GripperDirective(raw.get("gripper_directive", "preserve")),
            target_aperture_m=raw.get("target_aperture_m"),
            camera_instruction=str(raw.get("camera_instruction", "")),
            appearance_instruction=str(raw.get("appearance_instruction", "")),
            preserve=tuple(raw.get("preserve") or SemanticPlan.__dataclass_fields__["preserve"].default),
            allowed_deviations=tuple(raw.get("allowed_deviations") or ()),
            forbidden=tuple(raw.get("forbidden") or SemanticPlan.__dataclass_fields__["forbidden"].default),
            planner_provenance=str(raw.get("planner_provenance", "resident_vlm")),
            confidence=float(raw.get("confidence", 0.0)),
            notes=raw.get("notes") or {},
        )
