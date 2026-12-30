from manyworlds.production import (
    GripperDirective,
    HybridSemanticPlanner,
    ProductionMode,
    ProductionPipeline,
    ProductionRequest,
    ReferenceAsset,
    ReferenceRole,
    RuleBasedSemanticPlanner,
    SemanticPlan,
    build_h3_prompt,
)


def _request(mode, **kwargs):
    return ProductionRequest(
        mode=mode,
        source_action=[0, 1],
        embodiment_id="aloha-agilex",
        visual_action="rgba",
        camera={"id": "head"},
        task_text="pick up an object",
        action_text="approach, close, lift",
        **kwargs,
    )


def test_early_h3_prompt_contract_is_preserved():
    req = _request(
        ProductionMode.OBJECT_REBIRTH,
        measured_aperture_m=[0.08, 0.06, 0.04, 0.04],
    )
    plan = RuleBasedSemanticPlanner().plan(req)
    assert plan.gripper_directive is GripperDirective.AUTO_COMPATIBLE_OBJECT
    prompt = build_h3_prompt(plan, robot_description="a dual-arm robot")
    for section in (
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    ):
        assert section in prompt
    assert "Frame 0" in prompt
    assert "teleport" in prompt
    assert "extra robots" in prompt
    assert "authoritative" in prompt


def test_camera_transfer_requires_anchor_and_target_camera():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(
        ProductionMode.CAMERA_TRANSFER,
        target_camera={"id": "side"},
        references=[
            ReferenceAsset(
                "anchor.mp4",
                ReferenceRole.ANCHOR_VIDEO,
                media_type="video",
            )
        ],
    )
    generation, plan = pipe.prepare(req)
    assert generation.camera == {"id": "side"}
    assert "anchor" in plan.camera_instruction


def test_appearance_transfer_requires_reference_or_spec():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(ProductionMode.APPEARANCE_TRANSFER)
    try:
        pipe.prepare(req)
    except ValueError as exc:
        assert "appearance" in str(exc)
    else:
        raise AssertionError("missing appearance contract should fail")


def test_appearance_reference_preserves_geometry():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(
        ProductionMode.APPEARANCE_TRANSFER,
        references=[
            ReferenceAsset(
                "robot_look.png",
                ReferenceRole.APPEARANCE,
                description="orange anodized finish",
            )
        ],
    )
    generation, plan = pipe.prepare(req)
    assert "visual/PBR" in plan.appearance_instruction
    assert generation.metadata["production_mode"] == "appearance_transfer"


def test_reference_ordinals_match_roles():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(
        ProductionMode.CAMERA_TRANSFER,
        target_camera={"id": "side"},
        references=[
            ReferenceAsset("scene.png", ReferenceRole.SCENE, description="kitchen"),
            ReferenceAsset("object.png", ReferenceRole.OBJECT, description="red mug"),
            ReferenceAsset(
                "anchor.mp4",
                ReferenceRole.ANCHOR_VIDEO,
                media_type="video",
                description="canonical generated view",
            ),
        ],
    )
    generation, _ = pipe.prepare(req)
    prompt = generation.prompt
    assert "<Picture 1> role=scene" in prompt
    assert "<Picture 2> role=object" in prompt
    assert "<Video 1> is the compiled Visual Action" in prompt
    assert "<Video 2> role=anchor_video" in prompt
    assert "never its camera projection" in prompt


def test_fixed_object_metric_incompatibility_rejected_before_generation():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(
        ProductionMode.OBJECT_REBIRTH,
        measured_aperture_m=[0.04, 0.04, 0.04, 0.04],
        scene_spec={"object": "large apple", "object_width_m": 0.075},
    )
    try:
        pipe.prepare(req)
    except ValueError as exc:
        assert "incompatibility" in str(exc)
        assert "object width" in str(exc)
    else:
        raise AssertionError("metric-incompatible object must be rejected before H3")


def test_metric_compatible_object_persists_compatibility_report():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    req = _request(
        ProductionMode.OBJECT_REBIRTH,
        measured_aperture_m=[0.05, 0.05, 0.05, 0.05],
        scene_spec={"object": "small block", "object_width_m": 0.04},
    )
    generation, plan = pipe.prepare(req)
    report = generation.metadata["compatibility"]
    assert report["checked"] is True
    assert report["compatible"] is True
    assert plan.object_width_source == "scene_spec"


class _VLMPlanStub:
    """Resident-VLM-like planner: returns a plan with a fixed (possibly absent) width."""

    def __init__(self, width=None):
        self.width = width

    def plan(self, request):
        return SemanticPlan(
            mode=request.mode,
            task_summary=request.task_text,
            action_summary=request.action_text,
            scene_description="",
            object_description="large stock pot",
            object_width_m=self.width,
            object_width_source="vlm visual estimate" if self.width else "",
            object_size_class="large",
            gripper_directive=GripperDirective.CONTACT_ADAPT,
            planner_provenance="resident_vlm:stub",
        )


def test_trusted_width_rejected_even_when_vlm_plan_omits_width():
    pipe = ProductionPipeline(planner=_VLMPlanStub(), robot_describer=lambda _: "robot")
    for req in (
        _request(
            ProductionMode.OBJECT_REBIRTH,
            measured_aperture_m=[0.08, 0.055, 0.055, 0.08],
            scene_spec={"object_width_m": 0.35},
        ),
        _request(
            ProductionMode.OBJECT_REBIRTH,
            measured_aperture_m=[0.08, 0.055, 0.055, 0.08],
            references=[
                ReferenceAsset(
                    "pot.png",
                    ReferenceRole.OBJECT,
                    metadata={"object_width_m": 0.35, "object_width_source": "asset_catalog"},
                )
            ],
        ),
    ):
        try:
            pipe.prepare(req)
        except ValueError as exc:
            assert "incompatibility" in str(exc)
        else:
            raise AssertionError("trusted incompatible width must be rejected before H3")


def test_vlm_estimated_width_is_not_used_as_metric_gate():
    pipe = ProductionPipeline(planner=_VLMPlanStub(width=0.30), robot_describer=lambda _: "robot")
    generation, _ = pipe.prepare(
        _request(ProductionMode.OBJECT_REBIRTH, measured_aperture_m=[0.08, 0.055, 0.055, 0.08])
    )
    report = generation.metadata["compatibility"]
    assert report["checked"] is False
    assert report["untrusted_planner_object_width_m"] == 0.30


def test_gate_uses_contact_indices_instead_of_post_release_aperture():
    pipe = ProductionPipeline(planner=RuleBasedSemanticPlanner(), robot_describer=lambda _: "robot")
    aperture = [0.08] * 4 + [0.055] * 8 + [0.08] * 4  # open, hold, released
    kwargs = dict(
        measured_aperture_m=aperture,
        scene_spec={"object": "7 cm box", "object_width_m": 0.07},
    )
    generation, _ = pipe.prepare(_request(ProductionMode.OBJECT_REBIRTH, **kwargs))
    assert generation.metadata["compatibility"]["compatible"] is True
    try:
        pipe.prepare(
            _request(
                ProductionMode.OBJECT_REBIRTH,
                metadata={"contact_indices": list(range(4, 12))},
                **kwargs,
            )
        )
    except ValueError as exc:
        assert "exceeds available aperture" in str(exc)
    else:
        raise AssertionError("hold-phase aperture must gate the object width")


def test_plan_can_precede_visual_action_compile():
    pipe = ProductionPipeline(
        planner=RuleBasedSemanticPlanner(),
        robot_describer=lambda _: "robot",
    )
    planning_request = ProductionRequest(
        mode=ProductionMode.SCENE_REBIRTH,
        source_action=[0, 1],
        embodiment_id="aloha-agilex",
        camera={"id": "head"},
        task_text="pick up an object",
        action_text="approach, close, lift",
        scene_spec={"description": "bright kitchen"},
    )
    assert planning_request.visual_action is None

    plan = pipe.plan(planning_request)
    assert plan.scene_description == "bright kitchen"

    compiled_request = ProductionRequest(
        mode=planning_request.mode,
        source_action=planning_request.source_action,
        embodiment_id=planning_request.embodiment_id,
        visual_action="compiled-rgba",
        camera=planning_request.camera,
        task_text=planning_request.task_text,
        action_text=planning_request.action_text,
        scene_spec=planning_request.scene_spec,
    )
    generation, persisted_plan = pipe.prepare_with_plan(compiled_request, plan)
    assert generation.visual_action == "compiled-rgba"
    assert persisted_plan is plan


def test_hybrid_planner_skips_vlm_for_structured_request():
    class FailingVLM:
        def plan(self, request):
            raise AssertionError("VLM should not be called for structured requests")

    planner = HybridSemanticPlanner(FailingVLM())
    req = ProductionRequest(
        mode=ProductionMode.OBJECT_REBIRTH,
        source_action=[0, 1],
        embodiment_id="aloha-agilex",
        camera={"id": "head"},
        scene_spec={
            "object": "small block",
            "object_width_m": 0.04,
            "object_asset_id": "block-04",
        },
    )
    plan = planner.plan(req)
    assert plan.planner_provenance == "rule_based"


def test_hybrid_planner_routes_underspecified_image_to_vlm():
    class StubVLM:
        def __init__(self):
            self.called = False

        def plan(self, request):
            self.called = True
            return RuleBasedSemanticPlanner().plan(request)

    stub = StubVLM()
    planner = HybridSemanticPlanner(stub)
    req = ProductionRequest(
        mode=ProductionMode.APPEARANCE_TRANSFER,
        source_action=[0, 1],
        embodiment_id="aloha-agilex",
        camera={"id": "head"},
        references=[
            ReferenceAsset("look.png", ReferenceRole.APPEARANCE, description="")
        ],
    )
    planner.plan(req)
    assert stub.called is True
