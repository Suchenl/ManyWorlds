"""Prompt contracts distilled from the successful early H3 Ref2VA canaries.

The six-section H3 structure is intentionally preserved:
subject_definitions / summary / retention_analysis / detailed_description /
overall_soundscape / non_diegetic_music.

Mode-specific wording changes only the references and permitted deviations.
"""
from __future__ import annotations

from .types import GripperDirective, ProductionMode, ReferenceAsset, ReferenceRole, SemanticPlan


def _gripper_text(plan: SemanticPlan) -> tuple[str, str]:
    if plan.gripper_directive is GripperDirective.PRESERVE:
        return (
            "The gripper aperture and timing are copied from <Video 1>.",
            "gripper aperture: fully_preserved from <Video 1>.",
        )
    if plan.gripper_directive is GripperDirective.CONTACT_ADAPT:
        return (
            "The gripper aperture is the only robot degree of freedom allowed to "
            "deviate locally: keep the arm and wrist trajectory fixed, close only "
            "until the inner pads contact the existing target object, then hold "
            "that contact without interpenetration.",
            "gripper aperture: contact-resolved; arm/wrist/body motion remains fully_preserved.",
        )
    if plan.gripper_directive is GripperDirective.FIXED_APERTURE:
        # Numeric aperture belongs to deterministic metadata/verification. The
        # video model should follow the already-rendered closure in <Video 1>
        # rather than solve a millimeter-to-pixel geometry problem again.
        return (
            "Follow the compiler-resolved gripper closure visible in <Video 1> "
            "during the specified hold/contact phase.",
            "gripper aperture: preserve the compiler-resolved closure from <Video 1>.",
        )
    return (
        "Choose exactly one target object whose physical grasp width is compatible "
        "with the compiled gripper aperture; the object must already exist at frame 0.",
        "gripper aperture: fully_preserved; object size/category may adapt to fit it.",
    )


def _reference_manifest(references: tuple[ReferenceAsset, ...] | list[ReferenceAsset]) -> str:
    """Render the exact H3 ordinal -> role contract used by the adapter."""
    image_index = 0
    video_index = 1  # Video 1 is reserved for target-camera Visual Action.
    lines: list[str] = []
    for ref in references:
        if ref.media_type == "image":
            image_index += 1
            label = f"<Picture {image_index}>"
        elif ref.media_type == "video":
            video_index += 1
            label = f"<Video {video_index}>"
        else:
            raise ValueError(f"unsupported reference media_type {ref.media_type!r}")
        role = ref.role.value
        description = f" ({ref.description})" if ref.description else ""
        if ref.role is ReferenceRole.SCENE:
            duty = "defines scene/surface/lighting/layout appearance only"
        elif ref.role is ReferenceRole.OBJECT:
            duty = "defines target-object identity/appearance only; the object exists from frame 0"
        elif ref.role is ReferenceRole.APPEARANCE:
            duty = "defines robot surface color/material/finish only, never robot geometry"
        elif ref.role is ReferenceRole.ANCHOR_VIDEO:
            duty = "defines canonical scene/object appearance and temporal identity only; never its camera projection"
        else:
            duty = "is auxiliary camera/context evidence and never overrides <Video 1>"
        lines.append(f"{label} role={role}{description}: {duty}.")
    return "\n".join(lines)


def _reference_contract(plan: SemanticPlan) -> str:
    if plan.mode is ProductionMode.SCENE_REBIRTH:
        return (
            "Scene-role references define scene appearance, surfaces, lighting, and layout "
            "only. They never override robot identity, robot trajectory, or target camera "
            "from <Video 1>."
        )
    if plan.mode is ProductionMode.OBJECT_REBIRTH:
        return (
            "Object-role references define target-object identity, appearance, and visible "
            "shape. That same object is present from frame 0 and may move only after "
            "physically plausible robot contact."
        )
    if plan.mode in (ProductionMode.CAMERA_TRANSFER, ProductionMode.MULTIVIEW_SET):
        return (
            "<Video 1> is the target-camera Visual Action and is authoritative for camera "
            "framing and robot motion. Any additional anchor video supplies scene/object "
            "identity and appearance only; never copy its source camera or robot projection."
        )
    if plan.mode is ProductionMode.APPEARANCE_TRANSFER:
        return (
            "Appearance-role references define robot surface appearance only: color, finish, "
            "texture, and material cues. Link topology, link dimensions, gripper geometry, "
            "camera, and frame-by-frame motion still come from <Video 1>."
        )
    return (
        "References provide appearance/context only. <Video 1> remains authoritative for "
        "the transformed executable trajectory and target camera."
    )


def build_h3_prompt(
    plan: SemanticPlan,
    *,
    robot_description: str,
    references: tuple[ReferenceAsset, ...] | list[ReferenceAsset] = (),
    fps: int = 24,
) -> str:
    gripper_summary, gripper_retention = _gripper_text(plan)
    reference_contract = _reference_contract(plan)
    reference_manifest = _reference_manifest(references)
    preserve = "; ".join(plan.preserve) if plan.preserve else "robot action semantics"
    allowed = (
        "; ".join(plan.allowed_deviations)
        if plan.allowed_deviations
        else "scene appearance only"
    )
    forbidden = "; ".join(plan.forbidden)

    object_bits = []
    if plan.object_description:
        object_bits.append(plan.object_description)
    if plan.object_size_class:
        object_bits.append(f"size class: {plan.object_size_class}")
    if plan.grasp_axis:
        object_bits.append(f"grasp axis: {plan.grasp_axis}")
    if plan.grasp_affordance:
        object_bits.append(f"affordance: {plan.grasp_affordance}")
    object_sentence = (
        "Target object: " + "; ".join(object_bits) + ". "
        if object_bits
        else ""
    )
    scene_sentence = (
        f"Target scene: {plan.scene_description}. "
        if plan.scene_description
        else ""
    )
    camera_sentence = (
        f"Camera instruction: {plan.camera_instruction}. "
        if plan.camera_instruction
        else ""
    )
    appearance_sentence = (
        f"Appearance instruction: {plan.appearance_instruction}. "
        if plan.appearance_instruction
        else ""
    )

    return f"""subject_definitions:
<Subject 1> is the robot in <Video 1>: {robot_description}
<Video 1> is the compiled Visual Action. It supplies the authoritative robot identity/geometry, target camera, frame-by-frame arm and wrist motion, and action timing. A neutral render backdrop in <Video 1> is not a scene to preserve.
{reference_manifest}
{reference_contract}

summary:
[action-first data generation / {plan.mode.value}] Generate a photoreal live-action robot manipulation video. Preserve {preserve}. {scene_sentence}{object_sentence}{camera_sentence}{appearance_sentence}{gripper_summary} Allowed deviations: {allowed}. Forbidden: {forbidden}.

retention_analysis:
<Subject 1>: fully_preserved for embodiment identity, articulated body/arm geometry, arm and wrist trajectory, and timing unless explicitly listed as an allowed deviation.
<Video 1>: authoritative for robot motion and target camera; neutral/background render content is replaceable.
{gripper_retention}
Reference media: preserve only the semantic/appearance role assigned above; never let a scene/object/appearance reference silently replace the robot embodiment or target camera.

detailed_description:
Realistic photographic live action at {fps} fps. Frame 0 already contains every persistent scene object required by the task. The robot follows <Video 1> frame by frame. Objects remain stationary until the depicted robot motion can physically contact them; no object may spawn, teleport, pop into a gripper, or move before contact. After contact, object motion must remain compatible with the task and robot motion. Do not invent extra robots, extra arms, replacement grippers, or unrelated tools. Preserve temporal ordering and ordinary gravity/contact cues. {scene_sentence}{object_sentence}{camera_sentence}{appearance_sentence}{gripper_summary}

overall_soundscape:
Quiet environment tone and subtle robot servo/contact sounds only. No speech and no music.

non_diegetic_music:
None.
"""


def required_reference_roles(mode: ProductionMode) -> tuple[str, ...]:
    if mode is ProductionMode.SCENE_REBIRTH:
        return ("optional scene image/video",)
    if mode is ProductionMode.OBJECT_REBIRTH:
        return ("optional object image",)
    if mode is ProductionMode.CAMERA_TRANSFER:
        return ("anchor generated video", "target-camera Visual Action")
    if mode is ProductionMode.MULTIVIEW_SET:
        return ("anchor generated video", "one Visual Action per target camera")
    if mode is ProductionMode.APPEARANCE_TRANSFER:
        return ("appearance specification or robot appearance image",)
    return ("trajectory transform specification",)
