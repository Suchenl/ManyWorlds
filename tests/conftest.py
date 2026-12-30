import pytest

# These tests load analysis scripts that are not part of the public release.
NEEDS_INTERNAL_SCRIPTS = {
    "test_submission_validator_pck_matches_gate_keys",
    "test_first_visible_plan_groups_late_keypoints",
    "test_crop_gt_keeps_full_frame_diagonal",
    "test_server_scene_adapt_mode",
}


NEEDS_JOINT = {"test_production_fk.py", "test_task_frame_retarget.py"}


def _joint_available() -> bool:
    from manyworlds.rendering.joint_imports import ensure_unirobo_joint_on_path
    try:
        ensure_unirobo_joint_on_path()
    except FileNotFoundError:
        return False
    return True


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="needs an analysis script that is not released")
    no_joint = None if _joint_available() else pytest.mark.skip(reason="set MANYWORLDS_JOINT_SRC to the UniRobo-joint src directory")
    for item in items:
        if item.originalname in NEEDS_INTERNAL_SCRIPTS:
            item.add_marker(skip)
        elif no_joint and item.path.name in NEEDS_JOINT:
            item.add_marker(no_joint)
