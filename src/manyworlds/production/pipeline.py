"""Analyze--Plan--Resolve--Compile--Generate--Verify orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from manyworlds.engine.compatibility import check_grasp_width
from manyworlds.engine.contracts import GenerationRequest

from .planner import SemanticPlanner
from .prompts import build_h3_prompt
from .registry import validate_reference_roles
from .types import ProductionMode, ProductionRequest, ReferenceRole, SemanticPlan


RobotDescriber = Callable[[str], str]


@dataclass
class ProductionPipeline:
    planner: SemanticPlanner
    robot_describer: RobotDescriber

    def plan(self, request: ProductionRequest) -> SemanticPlan:
        """Create the SemanticPlan before final Visual Action rendering.

        The request may omit visual_action here. Deterministic source facts
        such as embodiment limits, trusted metric metadata, and already
        calibrated hand/gripper capabilities may still be supplied.
        """
        plan = self.planner.plan(request)
        self._validate_mode_contract(request, plan, require_compiled=False)
        return plan

    def prepare(self, request: ProductionRequest) -> tuple[GenerationRequest, SemanticPlan]:
        """Backward-compatible one-shot path for an already compiled request."""
        plan = self.plan(request)
        return self.prepare_with_plan(request, plan)

    def prepare_with_plan(
        self,
        request: ProductionRequest,
        plan: SemanticPlan,
    ) -> tuple[GenerationRequest, SemanticPlan]:
        """Bind a previously created plan to the final compiled Visual Action.

        Intended orchestration:
        source analysis -> plan -> deterministic resolve -> compile
        -> prepare_with_plan -> generate -> verify.

        The planner is deliberately not called again here, so the exact plan
        that controlled compilation is also persisted with generation.
        """
        self._validate_mode_contract(request, plan, require_compiled=True)
        compatibility = self._deterministic_compatibility(request, plan)
        prompt = build_h3_prompt(
            plan,
            robot_description=self.robot_describer(request.embodiment_id),
            references=list(request.references),
        )
        metadata = dict(request.metadata)
        metadata.update(
            {
                "production_mode": request.mode.value,
                "semantic_plan": {
                    "planner_provenance": plan.planner_provenance,
                    "confidence": plan.confidence,
                    "gripper_directive": plan.gripper_directive.value,
                    "object_width_m": plan.object_width_m,
                    "object_width_source": plan.object_width_source,
                    "object_size_class": plan.object_size_class,
                    "grasp_axis": plan.grasp_axis,
                    "grasp_affordance": plan.grasp_affordance,
                    "allowed_deviations": list(plan.allowed_deviations),
                },
                "reference_roles": [x.role.value for x in request.references],
                "compatibility": compatibility,
            }
        )
        return (
            GenerationRequest(
                source_action=request.source_action,
                embodiment_id=request.embodiment_id,
                camera=(
                    request.target_camera
                    if request.target_camera is not None
                    else request.camera
                ),
                visual_action=request.visual_action,
                scene_spec=request.scene_spec,
                prompt=prompt,
                metadata=metadata,
            ),
            plan,
        )

    @staticmethod
    def _deterministic_compatibility(
        request: ProductionRequest, plan: SemanticPlan
    ) -> dict[str, object]:
        """Apply metric gates before a stochastic video-model call.

        The resident VLM may identify the object, affordance, or grasp axis, but
        it does not get to turn an unscaled image into millimeter ground truth.
        When trusted object width and calibrated gripper aperture are both
        available, incompatibility is a hard pre-generation failure.
        """
        report: dict[str, object] = {
            "checked": False,
            "compatible": True,
            "reason": "no metric compatibility gate required",
        }
        if request.mode is not ProductionMode.OBJECT_REBIRTH:
            return report
        width, source = ProductionPipeline._trusted_object_width(request)
        if plan.object_width_m is not None and width is None:
            report["untrusted_planner_object_width_m"] = plan.object_width_m
        if width is None or request.measured_aperture_m is None:
            report["reason"] = (
                "missing trusted object width or calibrated aperture; "
                "semantic constraints retained without metric hard gate"
            )
            return report
        contact_indices = request.metadata.get("contact_indices")
        checked = check_grasp_width(
            request.measured_aperture_m,
            width,
            contact_indices=contact_indices,
        )
        report = {
            "checked": True,
            "compatible": checked.compatible,
            "reason": checked.reason,
            "measured_aperture_m": checked.measured_aperture_m,
            "contact_indices": "request.metadata" if contact_indices else "final_quarter",
            "object_width_m": checked.object_width_m,
            "object_width_source": source,
        }
        if not checked.compatible:
            raise ValueError(
                "pre-generation object/gripper incompatibility: " + checked.reason
            )
        return report

    @staticmethod
    def _trusted_object_width(request: ProductionRequest) -> tuple[float | None, str]:
        """Metric object width from request inputs only, never from a VLM plan."""
        width = request.scene_spec.get("object_width_m")
        if width is not None:
            return float(width), str(request.scene_spec.get("object_width_source") or "scene_spec")
        for ref in request.references:
            if ref.role is ReferenceRole.OBJECT and ref.metadata.get("object_width_m") is not None:
                return (
                    float(ref.metadata["object_width_m"]),
                    str(ref.metadata.get("object_width_source") or "reference_metadata"),
                )
        return None, ""

    @staticmethod
    def _validate_mode_contract(
        request: ProductionRequest,
        plan: SemanticPlan,
        *,
        require_compiled: bool = False,
    ) -> None:
        if require_compiled and request.visual_action is None:
            raise ValueError(
                "prepare_with_plan requires a compiled visual_action"
            )
        roles = {x.role for x in request.references}
        validate_reference_roles(request.mode, roles)
        if request.mode is ProductionMode.CAMERA_TRANSFER:
            if request.target_camera is None:
                raise ValueError("camera_transfer requires target_camera")
            if ReferenceRole.ANCHOR_VIDEO not in roles:
                raise ValueError("camera_transfer requires an anchor generated video")
        if request.mode is ProductionMode.MULTIVIEW_SET:
            if ReferenceRole.ANCHOR_VIDEO not in roles:
                raise ValueError("multiview_set requires one canonical anchor video")
        if request.mode is ProductionMode.APPEARANCE_TRANSFER:
            has_ref = ReferenceRole.APPEARANCE in roles
            has_spec = bool(request.scene_spec.get("appearance_spec"))
            if not (has_ref or has_spec):
                raise ValueError(
                    "appearance_transfer requires an appearance reference or appearance_spec"
                )
        if request.mode is ProductionMode.TRAJECTORY_DERIVED:
            if not request.transform_spec:
                raise ValueError("trajectory_derived requires an auditable transform_spec")
        if plan.mode is not request.mode:
            raise ValueError("semantic planner changed production mode")
