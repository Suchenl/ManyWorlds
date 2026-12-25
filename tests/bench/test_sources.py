"""CPU unit tests for W4 source/GT/request helpers (no simulator, no dataset access)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from manyworlds.bench import requests as rq  # noqa: E402
from manyworlds.bench.schema import GT_KEYS  # noqa: E402
from manyworlds.bench.sources import common, droid  # noqa: E402
from manyworlds.bench.sources import robotwin as rt  # noqa: E402


def test_gt_roundtrip_packs_masks(tmp_path):
    T, H, W = 3, 5, 13
    rng = np.random.default_rng(0)
    m = rng.random((T, H, W)) > 0.5
    common.save_gt(tmp_path / "gt.npz", robot_mask=m, object_mask=~m, contact=np.array([0, 1, 0], bool))
    with np.load(tmp_path / "gt.npz") as z:
        assert z["robot_mask"].dtype == np.uint8 and z["robot_mask"].shape == (T, H, 2)
    g = common.load_gt(tmp_path / "gt.npz", W)
    assert np.array_equal(g["robot_mask"], m) and np.array_equal(g["object_mask"], ~m)


def test_save_gt_rejects_unknown_keys(tmp_path):
    with pytest.raises(KeyError):
        common.save_gt(tmp_path / "gt.npz", not_a_key=np.zeros(3))
    assert "gripper_aperture_m" in GT_KEYS


def test_project_opencv_convention():
    K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
    uv, z = common.project(np.array([[0.1, -0.2, 2.0]]), K, np.eye(4))
    assert np.allclose(uv[0], [55, 30]) and np.isclose(z[0], 2.0)
    assert common.in_frame(uv, z, 100, 80)[0]
    assert not common.in_frame(uv, -z, 100, 80)[0]


def test_mask_centroid_and_at_rest():
    m = np.zeros((2, 4, 4), bool)
    m[0, 1, 2] = True
    c = common.mask_centroid(m)
    assert np.allclose(c[0], [2, 1]) and np.isnan(c[1]).all()
    p = np.array([[0, 0, 0], [0, 0, 0], [0.01, 0, 0], [0.01, 0, 0]])
    assert common.at_rest(p, 1e-3).tolist() == [True, True, False, True]


def test_robotwin_cells_cover_scenes_and_cameras():
    configs, tasks = list(rt.CONFIGS), list(rt.TASKS)
    assert len(configs) == 11 and sum(rt.is_heterogeneous(c) for c in configs) == 6
    for ci in range(len(configs)):
        cells = [rt.cell_assignment(ci, ti) for ti in range(len(tasks))]
        assert {s for s, _ in cells} == set(rt.SCENES) and {c for _, c in cells} == set(rt.CAMERAS)
    for ti in range(len(tasks)):
        cells = [rt.cell_assignment(ci, ti) for ci in range(len(configs))]
        assert {s for s, _ in cells} == set(rt.SCENES) and {c for _, c in cells} == set(rt.CAMERAS)
    assert set(rt.TASKS.values()) >= {"pick_place", "articulated", "fine_contact", "bimanual", "other"}


def test_robotwin_embodiment_arg():
    assert rt.embodiment_arg("aloha") == ["aloha-agilex"]
    assert rt.embodiment_arg("franka_ur5") == ["franka-panda", "ur5-wsg", 0.8]
    assert "__" not in rt.source_id({"config": "piper_arx", "task": "click_bell", "scene": "clean",
                                     "tier": "broad", "rank": 0}, "head")


def test_panda_fk_home_pose():
    pts = droid.panda_fk(np.zeros(7))
    # q = 0: flange straight up above link0 offset by a4/a5/a7 -> x = 0.088, z = 0.333+0.316+0.384-0.107
    assert np.allclose(pts[8], [0.088, 0, 0.333 + 0.316 + 0.384 - 0.107], atol=1e-6)
    assert pts.shape == (10, 3)


def test_requests_frozen_and_general():
    reqs = rq.build_requests()
    assert len(reqs) == 15 and len({r.request_id for r in reqs}) == 15
    assert Counter(r.family for r in reqs) == {f: 3 for f in rq.FAMILIES}
    for r in reqs:
        assert r.text.endswith(rq.REALISM_CLAUSE) and "real-world footage" in r.text
        assert r.fidelity_question.endswith("?") and "__" not in r.request_id
    assert rq.requests_digest(reqs) == rq.requests_digest(rq.build_requests())


def _fake_sources(n: int) -> list[dict]:
    cams, types = ["head", "left", "right"], ["pick_place", "articulated", "fine_contact", "bimanual", "other"]
    return [{"source_id": f"rt-c{i % 11}-t{i % 20}-{cams[i % 3]}", "domain": "robotwin", "tier": "broad",
             "embodiment": "x", "interaction_type": types[i % 5], "camera": cams[i % 3], "task": f"t{i % 20}",
             "extra": {"config": f"c{i % 11}"}} for i in range(n)]


def test_latin_square_one_per_family_and_balanced():
    src = _fake_sources(220)
    rows = rq.build_assignments(src)
    assert len(rows) == 5 * len(src)
    per = Counter(r["source_id"] for r in rows)
    assert set(per.values()) == {5}
    fams = Counter((r["source_id"], r["request_id"].rsplit("_", 1)[0]) for r in rows)
    assert set(fams.values()) == {1}
    rep = rq.balance_report(src, rows)
    assert rep["domain"]["max_spread"] <= 1
    assert rep["interaction_type"]["max_spread"] <= 1 and rep["camera"]["max_spread"] <= 1


def test_extend_assignments_keeps_fixed_rows_and_balance():
    src = _fake_sources(220)
    core, new = src[:180], [{**s, "source_id": s["source_id"] + "-new"} for s in src[180:]]
    rows = rq.build_assignments(core)
    ext = rq.extend_assignments(core, rows, new)
    assert {r["source_id"] for r in ext} == {s["source_id"] for s in new}
    assert all(len({r["request_id"].rsplit("_", 1)[1] for r in ext if r["source_id"] == s["source_id"]}) == 3
               for s in new)
    rep = rq.balance_report(core + new, rows + ext)
    assert rep["domain"]["max_spread"] <= 2 and rep["interaction_type"]["max_spread"] <= 2


def test_clip_window_keeps_contact():
    contact = np.zeros(600, bool)
    contact[300:340] = True
    a, b = rq.clip_window(contact, 20.0, 600)
    assert b - a == 200 and a <= 300 and b >= 340
    a, b = rq.clip_window(np.zeros(50, bool), 20.0, 50)
    assert (a, b) == (0, 50)


def test_pool_fallback_is_deterministic(monkeypatch):
    from manyworlds.bench.sources import pool

    monkeypatch.setattr(pool, "_w2_reserved", None)
    keys = [f"episode_{i:06d}" for i in range(400)]
    a = [pool.is_reserved_for_eval("droid", k) for k in keys]
    assert a == [pool.is_reserved_for_eval("droid", k) for k in keys]
    assert 0.35 < np.mean(a) < 0.65
