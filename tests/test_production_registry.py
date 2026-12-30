from manyworlds.production import (
    GripperDirective,
    ProductionMode,
    ReferenceRole,
    contract_for,
    validate_reference_roles,
)


def test_core_mode_registry_is_explicit():
    core = {
        ProductionMode.SCENE_REBIRTH,
        ProductionMode.OBJECT_REBIRTH,
        ProductionMode.CAMERA_TRANSFER,
        ProductionMode.MULTIVIEW_SET,
        ProductionMode.APPEARANCE_TRANSFER,
    }
    assert all(contract_for(x).paper_core for x in core)
    assert not contract_for(ProductionMode.TRAJECTORY_DERIVED).paper_core


def test_camera_modes_require_anchor_video():
    for mode in (ProductionMode.CAMERA_TRANSFER, ProductionMode.MULTIVIEW_SET):
        try:
            validate_reference_roles(mode, set())
        except ValueError as exc:
            assert "anchor_video" in str(exc)
        else:
            raise AssertionError("camera mode must require canonical anchor")


def test_reference_role_ownership_is_not_free_form():
    try:
        validate_reference_roles(
            ProductionMode.APPEARANCE_TRANSFER,
            {ReferenceRole.OBJECT},
        )
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("appearance mode must reject object-role references")


def test_object_mode_defaults_to_compatible_object():
    assert (
        contract_for(ProductionMode.OBJECT_REBIRTH).default_gripper
        is GripperDirective.AUTO_COMPATIBLE_OBJECT
    )
