import math

import numpy as np
import pytest

from manyworlds.bench import metrics as M
from manyworlds.bench.metrics import transformation as X
from manyworlds.bench.metrics import vlm_judge as V

T, H, W = 6, 32, 40


def l1(a, b):
    return np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(len(a), -1).mean(1) / 255.0


@pytest.fixture()
def scene():
    rng = np.random.default_rng(0)
    src = rng.integers(0, 255, (T, H, W, 3), dtype=np.uint8)
    robot = np.zeros((T, H, W), bool)
    robot[:, 8:20, 10:20] = True
    obj = np.zeros((T, H, W), bool)
    obj[:, 22:26, 25:30] = True
    return src, robot, obj


def test_region_by_family(scene):
    _, robot, obj = scene
    assert X.region_mask("lighting", robot, obj).all()
    assert (X.region_mask("robot_appearance", robot, obj) == robot).all()
    bg = X.region_mask("scene", robot, obj)
    assert not (bg & robot).any() and not (bg & obj).any() and bg.any()
    assert (X.region_mask("scene+clutter", robot, obj) == bg).all()
    assert X.region_mask("scene+lighting", robot, obj).all()
    assert (X.region_mask("scene+robot_appearance", robot, obj) == (bg | robot)).all()
    with pytest.raises(ValueError):
        X.region_mask("physics", robot, obj)
    with pytest.raises(ValueError):
        X.region_mask("scene+physics", robot, obj)


def test_q_str_copy_is_zero_and_edit_is_positive(scene):
    src, robot, obj = scene
    for fam in ("lighting", "scene", "robot_appearance"):
        r = X.region_mask(fam, robot, obj)
        assert X.q_str(src, src, r, l1)[M.Q_STR] == 0.0
    edited = src.copy()
    edited[~robot] = 255 - edited[~robot]
    bg = X.region_mask("scene", robot, obj)
    assert X.q_str(edited, src, bg, l1)[M.Q_STR] > 0.1
    # a background edit is invisible to the robot-appearance region
    assert X.q_str(edited, src, X.region_mask("robot_appearance", robot, obj), l1)[M.Q_STR] == 0.0


def test_q_str_monotonic_in_strength(scene):
    src, robot, obj = scene
    r = X.region_mask("lighting", robot, obj)
    vals = [X.q_str(np.clip(src.astype(int) + k, 0, 255).astype(np.uint8), src, r, l1)[M.Q_STR] for k in (10, 40, 90)]
    assert vals[0] < vals[1] < vals[2]


def test_q_str_frame_sampling(scene):
    src, robot, obj = scene
    calls = []

    def dist(a, b):
        calls.append(len(a))
        return l1(a, b)

    X.q_str(src, src, X.region_mask("lighting", robot, obj), dist, max_frames=3, batch=2)
    assert sum(calls) == 3


def test_p_yes_and_q_fid():
    p = X.p_yes_from_top_logprobs({"Yes": math.log(0.6), "No": math.log(0.2), "The": math.log(0.2)})
    assert p == pytest.approx(0.75)
    assert X.p_yes_from_top_logprobs({" yes": 0.0}) == 1.0
    assert X.p_yes_from_top_logprobs({"maybe": 0.0}) is None
    assert X.q_fid(0.9, 0.1)[M.Q_FID] == pytest.approx(0.8)
    assert X.q_fid(None, 0.1)[M.Q_FID] is None


def test_sample_indices():
    assert X.sample_indices(5, 8).tolist() == [0, 1, 2, 3, 4]
    idx = X.sample_indices(80, 8)
    assert len(idx) == 8 and idx[0] == 5 and idx[-1] == 75


class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_vlm_judge_request_and_flags(monkeypatch, scene):
    pytest.importorskip("cv2")
    requests = pytest.importorskip("requests")
    src = scene[0]
    seen = []

    def post(self, url, json, timeout):
        seen.append(json)
        n_img = sum(c["type"] == "image_url" for c in json["messages"][0]["content"])
        assert n_img == min(T, V.NUM_FRAMES)
        assert json["temperature"] == 0.0 and json["chat_template_kwargs"] == {"enable_thinking": False}
        tops = [{"token": "Yes", "logprob": math.log(0.9)}, {"token": "No", "logprob": math.log(0.1)}]
        return _Resp({"choices": [{"logprobs": {"content": [{"token": "Yes", "logprob": math.log(0.9),
                                                              "top_logprobs": tops}]}}]})

    monkeypatch.setattr(requests.Session, "post", post)
    judge = V.VLMJudge(base_url="http://x/v1")
    pg, ps = judge.fidelity(src, src, "Is the countertop dark marble?")
    assert pg == pytest.approx(0.9) and ps == pytest.approx(0.9)
    assert X.q_fid(pg, ps)[M.Q_FID] == pytest.approx(0.0)
    flags, probs = judge.failure_flags(src)
    assert set(flags) == set(M.VLM_FAILURE_KEYS) and all(v == 1 for v in flags.values())
    assert "dark marble" in seen[0]["messages"][0]["content"][-1]["text"]


def test_metric_key_registry():
    assert len(set(M.W1_KEYS)) == len(M.W1_KEYS)
    assert set(M.HIGHER_IS_BETTER) == set(M.TRACKER_KEYS) | set(M.SEGMENT_KEYS) | set(M.EDIT_KEYS) | set(M.VLM_FAILURE_KEYS)
