"""CPU-only tests for the W4b extra-source helpers (tiny synthetic fixtures, no dataset access)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from manyworlds.bench.schema import GT_KEYS  # noqa: E402
from manyworlds.bench.sources import common  # noqa: E402
from manyworlds.bench.sources_extra import agibot, base, rh20t, table30  # noqa: E402


def _opening(pattern: list[tuple[int, float]]) -> np.ndarray:
    return np.concatenate([np.full(n, v) for n, v in pattern])


def test_closed_from_opening_hysteresis_and_noise():
    x = _opening([(20, 0.08), (30, 0.01), (20, 0.08)])
    x = x + np.random.default_rng(0).normal(0, 0.002, len(x))
    closed, info = base.closed_from_opening(x, 0.01)
    assert closed[:20].sum() == 0 and closed[25:45].all() and not closed[-10:].any()
    assert len(base.close_onsets(closed)) == 1
    assert info["thresholds"][0][0] < info["thresholds"][0][1]


def test_closed_from_opening_static_gripper_is_unknown():
    closed, info = base.closed_from_opening(np.full(50, 0.05), 0.01)
    assert closed is None and info["thresholds"] == [None]


def test_closed_from_opening_per_arm():
    left = _opening([(10, 1.0), (10, 0.0), (10, 1.0)])
    right = np.full(30, 1.0)
    closed, info = base.closed_from_opening(np.stack([left, right], 1), 0.1)
    assert closed.shape == (30, 2)
    assert closed[12:18, 0].all() and not closed[:, 1].any()
    assert info["thresholds"][1] is None


def test_choose_window_leads_first_close():
    closed = np.zeros(1000, bool)
    closed[600:700] = True
    s, e = base.choose_window(1000, 10.0, closed, max_s=20.0, lead=0.3)
    assert e - s == 200 and s <= 600 < e and 600 - s == 60
    assert base.n_events(closed, s, e) == 1
    s, e = base.choose_window(100, 10.0, None, max_s=20.0)
    assert (s, e) == (0, 100)


def _tar_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_concat_file_index_and_read(tmp_path):
    members = {"t/data/episode_000000/videos/a.mp4": b"x" * 3000, "t/meta/task_info.json": b'{"robot_id": "ur5_1"}',
               "t/data/episode_000001/states/states.jsonl": b'{"gripper": 1}\n'}
    blob = _tar_bytes(members)
    parts = []
    for i, k in enumerate(range(0, len(blob), 1777)):
        p = tmp_path / f"t.tar-a{chr(97 + i)}"
        p.write_bytes(blob[k:k + 1777])
        parts.append(p)
    assert len(parts) > 2
    with io.BufferedReader(base.ConcatFile(parts)) as f:
        idx = base.index_tar(f)
        assert set(idx) == set(members)
        for name, data in members.items():
            assert base.read_member(f, idx[name]) == data
    with io.BufferedReader(base.ConcatFile(parts)) as f:
        early = base.index_tar(f, want=lambda n: n.endswith(".json"), stop=lambda i, m: len(i) == 1)
    assert list(early) == ["t/meta/task_info.json"]


def test_pick_round_robin_balances_groups():
    groups = {"a": [1, 2, 3, 4], "b": [5], "c": [6, 7]}
    out = base.pick_round_robin(groups, 5, salt="s")
    assert len(out) == 5 and {5, 6}.issubset(out) and out.count(1) == 1
    assert out == base.pick_round_robin(groups, 5, salt="s")


def test_interaction_type():
    assert base.interaction_type("Open the drawer") == "articulated"
    assert base.interaction_type("pick up the cup and place it") == "pick_place"
    assert base.interaction_type("press the button") == "fine_contact"


def test_write_extra_source_marks_pending_and_license(tmp_path):
    pytest.importorskip("imageio")
    T = 6
    frames = [np.full((16, 24, 3), 40 * i, np.uint8) for i in range(T)]
    gt = {"gripper_closed": np.array([0, 0, 1, 1, 1, 0], bool), "gripper_aperture_m": np.full(T, np.nan, np.float32),
          "object_centroid": np.full((T, 2), np.nan, np.float32)}
    sid = base.write_extra_source(
        domain="agibot", source_id="unit-agibot", frames=frames, fps=10.0, gt=gt, embodiment="agibot-g1", task="t",
        task_sentence="pick up the cup", interaction="pick_place", camera="head_color", camera_moving=False,
        gt_kind="calibrated", robot_description="r", extra={"cameras": ["head_color"], "calibrated_views": ["head_color"]},
        side_files={"camera.npz": {"K": np.eye(3)[None].repeat(T, 0)}}, out_root=tmp_path)
    rec = json.loads((tmp_path / sid / "source.json").read_text())
    assert rec["tier"] == "broad" and rec["num_frames"] == T and (rec["width"], rec["height"]) == (24, 16)
    ex = rec["extra"]
    assert ex["license_non_commercial"] is True and "NC" in ex["license"]
    assert set(ex["gt_pending"]) == set(GT_KEYS) - set(gt)
    assert Path(ex["camera_file"]).exists()
    loaded = common.load_gt(tmp_path / sid / "gt.npz", 24)
    assert loaded["gripper_closed"].tolist() == gt["gripper_closed"].tolist()


def test_write_extra_source_rejects_length_mismatch(tmp_path):
    frames = [np.zeros((8, 8, 3), np.uint8)] * 4
    with pytest.raises(ValueError):
        base.write_extra_source(
            domain="rh20t", source_id="bad", frames=frames, fps=10.0, gt={"gripper_closed": np.zeros(3, bool)},
            embodiment="e", task="t", task_sentence="", interaction="other", camera="c", camera_moving=False,
            gt_kind="calibrated", robot_description="r", extra={}, out_root=tmp_path)


def test_agibot_extrinsics_invert_camera_to_base():
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t = np.array([0.4, 0.0, 1.1])
    Tw = agibot.world_to_cam([{"extrinsic": {"rotation_matrix": R.tolist(), "translation_vector": t.tolist()}}])
    p_cam = np.array([0.1, -0.2, 0.9])
    p_base = R @ p_cam + t
    assert np.allclose(Tw[0, :3, :3] @ p_base + Tw[0, :3, 3], p_cam)
    K = agibot.intrinsics({"intrinsic": {"fx": 300.0, "fy": 400.0, "ppx": 320.0, "ppy": 240.0}})
    uv, z = common.project(p_base[None], K, Tw[0])
    assert np.allclose(uv[0], [320 + 300 * 0.1 / 0.9, 240 - 400 * 0.2 / 0.9], atol=1e-4) and np.isclose(z[0], 0.9)


def test_rh20t_nearest_timestamp():
    keys = np.array([0, 100, 200, 300])
    assert rh20t._nearest(keys, np.array([-5, 49, 51, 260, 999])).tolist() == [0, 0, 1, 3, 3]


def test_table30_gripper_conventions():
    rows = [{"gripper": v} for v in (0, 0, 255, 255, 0)]
    sig, ap, rule = table30._gripper("ur5", {"states.jsonl": rows})
    assert ap is None and sig.tolist() == [0, 0, -255, -255, 0]
    closed, _ = base.closed_from_opening(sig, 30.0)
    assert closed.tolist() == [False, False, True, True, False]
    L = [{"gripper": v} for v in (0.08, 0.01, 0.08)]
    R = [{"gripper": v} for v in (0.08, 0.08, 0.08)]
    sig, ap, _ = table30._gripper("aloha", {"left_states.jsonl": L, "right_states.jsonl": R})
    assert sig.shape == (3, 2) and ap is sig
