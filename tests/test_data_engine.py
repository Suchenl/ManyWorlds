import numpy as np

from manyworlds.engine import (
    Candidate,
    DataEngine,
    GenerationRequest,
    VerificationScores,
    VerificationThresholds,
    check_grasp_width,
)
from manyworlds.engine.verification import mask_iou, precontact_static_score


def test_grasp_compatibility_uses_physical_aperture():
    ok = check_grasp_width([0.06, 0.05, 0.04, 0.04], 0.038)
    assert ok.compatible
    bad = check_grasp_width([0.06, 0.05, 0.04, 0.04], 0.055)
    assert not bad.compatible


def test_mask_iou():
    a = np.array([[1, 1], [0, 0]], dtype=bool)
    b = np.array([[1, 0], [0, 0]], dtype=bool)
    assert np.isclose(mask_iou(a, b), 0.5)


def test_precontact_motion_penalty():
    score, disp = precontact_static_score([[0, 0], [0, 0], [10, 0], [10, 0]], 3)
    assert disp == 10
    assert score == 0


def test_engine_accepts_best_passing_candidate():
    request = GenerationRequest(
        source_action=[1, 2],
        embodiment_id="robot",
        camera={},
        visual_action="rgba",
    )

    def generator(req, seed):
        return Candidate(video=f"v{seed}", seed=seed)

    def verifier(req, c):
        if c.seed == 0:
            return VerificationScores(0.7, 1.0, 1.0)
        if c.seed == 1:
            return VerificationScores(0.9, 0.9, 0.8)
        return VerificationScores(0.95, 0.95, 0.95)

    eng = DataEngine(
        generator,
        verifier,
        VerificationThresholds(action=0.8, physics=0.8, visual=0.7),
    )
    out = eng.generate(request, candidate_budget=3)
    assert out is not None
    assert out.video == "v2"
    assert out.source_action == [1, 2]
