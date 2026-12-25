"""Single source of truth for ManyWorlds production modes."""
from __future__ import annotations

from dataclasses import dataclass

from .types import GripperDirective, ProductionMode, ReferenceRole


@dataclass(frozen=True)
class ModeContract:
    mode: ProductionMode
    paper_core: bool
    changes_action: bool
    required_roles: frozenset[ReferenceRole]
    allowed_roles: frozenset[ReferenceRole]
    default_gripper: GripperDirective
    planner_jobs: tuple[str, ...]
    reference_contract: str


MODE_CONTRACTS: dict[ProductionMode, ModeContract] = {
    ProductionMode.SCENE_REBIRTH: ModeContract(
        mode=ProductionMode.SCENE_REBIRTH,
        paper_core=True,
        changes_action=False,
        required_roles=frozenset(),
        allowed_roles=frozenset({ReferenceRole.SCENE, ReferenceRole.OBJECT}),
        default_gripper=GripperDirective.PRESERVE,
        planner_jobs=("parse_scene", "separate_scene_from_robot", "compatible_clutter"),
        reference_contract="Visual Action owns robot+camera; scene reference owns scene appearance only.",
    ),
    ProductionMode.OBJECT_REBIRTH: ModeContract(
        mode=ProductionMode.OBJECT_REBIRTH,
        paper_core=True,
        changes_action=False,
        required_roles=frozenset(),
        allowed_roles=frozenset({ReferenceRole.OBJECT, ReferenceRole.SCENE}),
        default_gripper=GripperDirective.AUTO_COMPATIBLE_OBJECT,
        planner_jobs=("identify_target_object", "infer_affordance", "propose_size_class", "choose_gripper_policy"),
        reference_contract="Visual Action owns robot+camera; object reference owns object identity/appearance from frame 0.",
    ),
    ProductionMode.CAMERA_TRANSFER: ModeContract(
        mode=ProductionMode.CAMERA_TRANSFER,
        paper_core=True,
        changes_action=False,
        required_roles=frozenset({ReferenceRole.ANCHOR_VIDEO}),
        allowed_roles=frozenset({
            ReferenceRole.ANCHOR_VIDEO, ReferenceRole.SCENE,
            ReferenceRole.OBJECT, ReferenceRole.APPEARANCE,
        }),
        default_gripper=GripperDirective.PRESERVE,
        planner_jobs=("bind_anchor_identity", "prevent_anchor_camera_copy"),
        reference_contract="Target-camera Visual Action owns projection; anchor owns scene/object identity and appearance only.",
    ),
    ProductionMode.MULTIVIEW_SET: ModeContract(
        mode=ProductionMode.MULTIVIEW_SET,
        paper_core=True,
        changes_action=False,
        required_roles=frozenset({ReferenceRole.ANCHOR_VIDEO}),
        allowed_roles=frozenset({
            ReferenceRole.ANCHOR_VIDEO, ReferenceRole.SCENE,
            ReferenceRole.OBJECT, ReferenceRole.APPEARANCE,
        }),
        default_gripper=GripperDirective.PRESERVE,
        planner_jobs=("bind_one_canonical_anchor", "preserve_temporal_identity"),
        reference_contract="Every target view is generated from the same anchor; generated target views are never chained.",
    ),
    ProductionMode.APPEARANCE_TRANSFER: ModeContract(
        mode=ProductionMode.APPEARANCE_TRANSFER,
        paper_core=True,
        changes_action=False,
        required_roles=frozenset(),
        allowed_roles=frozenset({ReferenceRole.APPEARANCE, ReferenceRole.SCENE}),
        default_gripper=GripperDirective.PRESERVE,
        planner_jobs=("parse_robot_surface_appearance", "separate_appearance_from_geometry"),
        reference_contract="Appearance may change PBR/color/texture only; geometry, physics, camera and trajectory are invariant.",
    ),
    ProductionMode.TRAJECTORY_DERIVED: ModeContract(
        mode=ProductionMode.TRAJECTORY_DERIVED,
        paper_core=False,
        changes_action=True,
        required_roles=frozenset(),
        allowed_roles=frozenset({ReferenceRole.SCENE, ReferenceRole.OBJECT}),
        default_gripper=GripperDirective.PRESERVE,
        planner_jobs=("describe_transform_semantics",),
        reference_contract="Action may change only through an explicit verified transform/retarget adapter before generation.",
    ),
}


def contract_for(mode: ProductionMode) -> ModeContract:
    try:
        return MODE_CONTRACTS[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported production mode: {mode}") from exc


def validate_reference_roles(mode: ProductionMode, roles: set[ReferenceRole]) -> None:
    contract = contract_for(mode)
    missing = contract.required_roles - roles
    if missing:
        names = ", ".join(sorted(x.value for x in missing))
        raise ValueError(f"{mode.value} missing required reference role(s): {names}")
    illegal = roles - contract.allowed_roles
    if illegal:
        names = ", ".join(sorted(x.value for x in illegal))
        raise ValueError(f"{mode.value} received unsupported reference role(s): {names}")
