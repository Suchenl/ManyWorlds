"""Release packaging: TFRecord parsing, frame alignment, gate_rule_v4, LeRobot v2.1 writer / validator,
HDF5 conversion, and the action readers on a few real bench sources (skipped when absent)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from manyworlds.release.align import gen_to_source_index
from manyworlds.release.signals import Signals, clip_range, next_state
from manyworlds.release.tfrecord import parse_example, read_record

REPO = Path(__file__).resolve().parents[2]
SOURCES = REPO / "outputs" / "bench" / "sources"


# --------------------------------------------------------------------------- tfrecord

def _varint(n: int) -> bytes:
    out = b""
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def _ld(num: int, payload: bytes) -> bytes:
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _example(feats: dict) -> bytes:
    entries = b""
    for k, v in feats.items():
        if isinstance(v, list):
            f = _ld(1, b"".join(_ld(1, x) for x in v))
        elif v.dtype.kind == "f":
            f = _ld(2, _ld(1, np.asarray(v, "<f4").tobytes()))
        else:
            f = _ld(3, _ld(1, b"".join(_varint(int(x)) for x in v)))
        entries += _ld(1, _ld(1, k.encode()) + _ld(2, f))
    return _ld(1, entries)


def test_tfrecord_roundtrip(tmp_path):
    ex = {"steps/observation/image": [b"a", b"b", b"c"], "steps/action/world_vector": np.arange(9, dtype=np.float32),
          "steps/is_first": np.array([1, 0, -2])}
    path = tmp_path / "x.tfrecord"
    with open(path, "wb") as f:
        for rec in (b"skip-me", _example(ex)):
            f.write(struct.pack("<Q", len(rec)) + b"\0" * 4 + rec + b"\0" * 4)
    got = parse_example(read_record(path, 1))
    assert got["steps/observation/image"] == [b"a", b"b", b"c"]
    np.testing.assert_array_equal(got["steps/action/world_vector"], np.arange(9))
    np.testing.assert_array_equal(got["steps/is_first"], [1, 0, -2])


# --------------------------------------------------------------------------- alignment / signals

def test_alignment_rules():
    idx, rule = gen_to_source_index(5, 10, frame_indices=[0, 2, 5, 7, 9])
    assert rule == "generator_frame_indices" and idx.tolist() == [0, 2, 5, 7, 9]
    idx, rule = gen_to_source_index(5, 10, frame_indices=[0, 2])          # wrong length -> ratio rule
    assert rule == "ratio_linspace" and idx.tolist() == np.round(np.linspace(0, 9, 5)).astype(int).tolist()
    assert gen_to_source_index(4, 4)[1] == "identity"
    idx, _ = gen_to_source_index(243, 600)
    assert idx[0] == 0 and idx[-1] == 599 and np.all(np.diff(idx) >= 0)
    idx, _ = gen_to_source_index(39, 30)                                     # more generated than source frames
    assert idx.max() == 29 and len(idx) == 39


def test_signals_helpers():
    assert clip_range({"num_frames": 10, "extra": {"clip": {"start": 5, "end": 15}}}) == (5, 15)
    assert clip_range({"num_frames": 10, "extra": {}}) == (0, 10)
    assert clip_range({"num_frames": 10, "extra": {"dataset_clip": {"start": 7}}}) == (7, 17)
    assert clip_range({"num_frames": 10, "extra": {"clip": {"start": 5}, "dataset_clip": {"start": 7}}}) == (12, 22)
    np.testing.assert_array_equal(next_state(np.arange(4)[:, None])[:, 0], [1, 2, 3, 3])
    with pytest.raises(ValueError):
        Signals(np.zeros((3, 2)), np.zeros((3, 1)), ["a"], ["b"], "recorded")


def test_lerobot_v21_reader_concatenates_split_state(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from manyworlds.release.signals import lerobot_v21_episode

    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {"chunks_size": 1000, "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "features": {"observation.state.arm": {"dtype": "float64", "shape": [2], "names": ["j0", "j1"]},
                         "observation.state.gripper": {"dtype": "float64", "shape": [1], "names": None},
                         "action.arm": {"dtype": "float64", "shape": [2], "names": ["t0", "t1"]},
                         "frame_index": {"dtype": "int64", "shape": [1]}}}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    T = 8
    pd.DataFrame({"observation.state.arm": [np.array([t, -t], float) for t in range(T)],
                  "observation.state.gripper": [np.array([t * 0.1]) for t in range(T)],
                  "action.arm": [np.array([t + 1, t + 2], float) for t in range(T)],
                  "frame_index": np.arange(T)[::-1]}).to_parquet(root / "data" / "chunk-000" / "episode_000003.parquet")
    sig = lerobot_v21_episode(root, 3, 2, 6)
    assert sig.state.shape == (4, 3) and sig.action.shape == (4, 2)
    assert sig.state_names == ["j0", "j1", "observation.state.gripper[0]"]
    # rows are re-sorted by frame_index before clipping
    np.testing.assert_allclose(sig.state[:, 0], [5, 4, 3, 2])


# --------------------------------------------------------------------------- gate

def _gate_env(tmp_path, unit, metrics, view, p_edit=None):
    rep = tmp_path / "report"
    (rep / "vc").mkdir(parents=True)
    (rep / "gate_rule_v3.json").write_text(json.dumps({
        "keys": {"pck_0.05": {"theta": 0.628, "hib": True}, "obj_traj_err": {"theta": 0.3, "hib": False}},
        "view": {"theta": 0.1, "min_match_frac": 0.5, "struct_theta": 0.03, "struct_min_cc": 0.3},
        "view_jsonl": {"m_s": ["", "m"]}}))
    jl = tmp_path / "obj.jsonl"
    (rep / "gate_rule_v4.json").write_text(json.dumps({"object_edit": {"families": ["object"], "key": "p_edit",
                                                                         "theta": 0.93, "jsonl": str(jl)}}))
    if view is not None:
        (rep / "vc" / "m_s.jsonl").write_text(json.dumps({"unit": unit, "model": "m", **view}) + "\n")
    if p_edit is not None:
        jl.write_text(json.dumps({"root": "", "model": "m", "unit": unit, "p_edit": p_edit}) + "\n")
    sd = tmp_path / "scores"
    if metrics is not None:
        (sd / "m").mkdir(parents=True)
        (sd / "m" / f"{unit}.json").write_text(json.dumps({"metrics": metrics}))
    return rep, (sd,)


@pytest.mark.parametrize("case,metrics,view,family,p_edit,status,failed", [
    ("ok", {"pck_0.05": 0.7, "obj_traj_err": 0.1}, {"view_err": 0.01, "match_frac": 1.0}, "lighting", None, "accepted", []),
    ("pck", {"pck_0.05": 0.5, "obj_traj_err": 0.1}, {"view_err": 0.01, "match_frac": 1.0}, "scene", None, "rejected", ["pck_0.05"]),
    ("view", {"pck_0.05": 0.7, "obj_traj_err": float("nan")}, {"view_err": 0.2, "match_frac": 0.9}, "scene", None, "rejected", ["view_err"]),
    ("struct_ok", {"pck_0.05": 0.7}, {"view_err": None, "match_frac": 0.1, "struct_err": 0.02, "struct_cc": 0.5}, "material", None, "accepted", []),
    ("struct_bad", {"pck_0.05": 0.7}, {"view_err": None, "match_frac": 0.1}, "material", None, "rejected", ["struct_err"]),
    ("unscored", None, {"view_err": 0.01, "match_frac": 1.0}, "scene", None, "unscored", []),
    ("unscored_view_fail", None, {"view_err": 0.5, "match_frac": 1.0}, "scene", None, "rejected", ["view_err"]),
    ("object_ok", {"pck_0.05": 0.7}, {"view_err": 0.01, "match_frac": 1.0}, "object", 0.99, "accepted", []),
    ("object_low", {"pck_0.05": 0.7}, {"view_err": 0.01, "match_frac": 1.0}, "object", 0.5, "rejected", ["p_edit"]),
    ("object_nojudge", {"pck_0.05": 0.7}, {"view_err": 0.01, "match_frac": 1.0}, "object", None, "unscored", []),
])
def test_gate_v4(tmp_path, case, metrics, view, family, p_edit, status, failed):
    from manyworlds.release.gate import GATE_VERSION, evaluate

    unit = f"zz-test-{case}__{family}_mild"
    rep, dirs = _gate_env(tmp_path, unit, metrics, view, p_edit)
    g = evaluate("m", unit, family, "", report=rep, extra_score_dirs=dirs, motion="v7")
    assert g.status == status and g.failed == failed
    assert g.version == GATE_VERSION
    assert g.passed is {"accepted": True, "rejected": False, "unscored": None}[status]


_OK = {"pck_0.05": 0.7, "obj_traj_err": 0.1}
_VIEW = {"view_err": 0.01, "match_frac": 1.0}


@pytest.mark.parametrize("case,extra,family,status,failed", [
    ("edit_ok", {"p_edit": 0.8, "luma": 60.0}, "lighting", "accepted", []),
    ("edit_low", {"p_edit": 0.2, "luma": 60.0}, "scene", "rejected", ["p_edit"]),
    ("too_dark", {"p_edit": 0.99, "luma": 8.0}, "lighting", "rejected", ["luma"]),
    ("no_judge", {"luma": 60.0}, "material", "unscored", []),
    ("no_luma", {"p_edit": 0.99}, "clutter", "unscored", []),
    ("object_uses_093", {"p_edit": 0.8, "luma": 60.0}, "object", "rejected", ["p_edit"]),
])
def test_gate_v7_require_edit(tmp_path, case, extra, family, status, failed):
    from manyworlds.release.gate import GATE_VERSION, GATE_VERSION_EDIT, evaluate

    unit = f"zz-test-{case}__{family}_mild"
    rep, dirs = _gate_env(tmp_path, unit, {**_OK, **extra}, _VIEW)
    g = evaluate("m", unit, family, "", report=rep, extra_score_dirs=dirs, require_edit=True, motion="v7")
    assert (g.status, g.failed, g.version) == (status, failed, GATE_VERSION_EDIT)
    # without require_edit the v6 decision ignores the non-object p_edit and luma
    g6 = evaluate("m", unit, family, "", report=rep, extra_score_dirs=dirs, motion="v7")
    assert g6.version == GATE_VERSION and (family == "object" or g6.status == "accepted")


@pytest.mark.parametrize("case,pck,motion,tracker_skipped,status,failed,src", [
    ("v8_rescues", 0.3, {"motion_sym_pck03": 0.9, "motion_cov": 0.8}, False, "accepted", [], "v8"),
    ("v8_rejects", 0.9, {"motion_sym_pck03": 0.5, "motion_cov": 0.8}, False, "rejected", ["motion_sym_pck03"], "v8"),
    ("low_cov_v7", 0.3, {"motion_sym_pck03": 0.9, "motion_cov": 0.1}, False, "rejected", ["pck_0.05"],
     "v7_pck_fallback"),
    ("no_motion_v7", 0.9, None, False, "accepted", [], "v7_pck_fallback"),
    ("skip_tracker_pending", None, {"motion_sym_pck03": 0.9, "motion_cov": 0.1}, True, "unscored", [],
     "pending_v7_tracker"),
    ("skip_tracker_v8", None, {"motion_sym_pck03": 0.9, "motion_cov": 0.8}, True, "accepted", [], "v8"),
])
def test_gate_v8_motion(tmp_path, case, pck, motion, tracker_skipped, status, failed, src):
    from manyworlds.release.gate import GATE_VERSION_MOTION, evaluate

    unit = f"zz-test-{case}__lighting_mild"
    m = {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, **({"pck_0.05": pck} if pck is not None else {})}
    rep, dirs = _gate_env(tmp_path, unit, m, _VIEW)
    if tracker_skipped:
        sf = dirs[0] / "m" / f"{unit}.json"
        sf.write_text(json.dumps({"metrics": m, "extra": {"w1": {"timings": {"tracker_skipped": True}}}}))
    md = tmp_path / "motion_v8"
    if motion is not None:
        (md / "m").mkdir(parents=True)
        (md / "m" / f"{unit}.json").write_text(json.dumps(motion))
    g = evaluate("m", unit, "lighting", "", report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,),
                 motion_rescue=False)
    assert (g.status, g.failed, g.version, g.sources["motion"]) == (status, failed, GATE_VERSION_MOTION, src)


_IN = {"n_tracks": 12, "motion_cov": 0.8}


@pytest.mark.parametrize("case,sid,family,motion,pck,view,p_same,status,failed,path", [
    ("inside_reject", "zz-a", "lighting", {"motion_sym_pck03": 0.5, **_IN}, 0.9, _VIEW, 0.9,
     "rejected", ["motion_sym_pck03"], "inside_boundary"),
    ("inside_pass", "zz-a", "lighting", {"motion_sym_pck03": 0.9, **_IN}, 0.9, _VIEW, None, "accepted", [], "motion_pass"),
    ("out_rescued", "rm2-a", "lighting", {"motion_sym_pck03": 0.5, **_IN}, 0.9, _VIEW, 0.5, "accepted", [], "rescued"),
    ("out_confirmed", "zz-wrist", "scene", {"motion_sym_pck03": 0.5, **_IN}, 0.9, _VIEW, 0.1483,
     "rejected", ["motion_sym_pck03"], "vlm_confirms_reject"),
    ("out_pending", "zz-a", "robot_appearance", {"motion_sym_pck03": 0.5, **_IN}, 0.9, _VIEW, None,
     "unscored", [], "pending_motion_vlm"),
    ("out_few_kp_pending", "zz-a", "lighting", {"motion_sym_pck03": 0.5, "n_tracks": 3, "motion_cov": 0.8}, 0.9, _VIEW,
     None, "unscored", [], "pending_motion_vlm"),
    ("out_other_fail", "zz-a", "lighting", {"motion_sym_pck03": 0.5, "n_tracks": 12, "motion_cov": 0.4}, 0.9,
     {"view_err": 0.5, "match_frac": 1.0}, None, "rejected", ["motion_sym_pck03", "view_err"], "other_check_failed"),
    ("low_cov_pck_rescued", "zz-a", "lighting", {"motion_sym_pck03": 0.9, "n_tracks": 12, "motion_cov": 0.1}, 0.3,
     _VIEW, 0.6, "accepted", [], "rescued"),
    ("no_motion_file", "zz-a", "lighting", None, 0.3, _VIEW, 0.9, "rejected", ["pck_0.05"], "no_motion_keys"),
])
def test_gate_v8_rescue(tmp_path, case, sid, family, motion, pck, view, p_same, status, failed, path):
    from manyworlds.release.gate import GATE_VERSION_RESCUE, evaluate

    unit = f"{sid}-{case}__{family}_mild"
    m = {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, "pck_0.05": pck}
    rep, dirs = _gate_env(tmp_path, unit, m, view)
    md, vd = tmp_path / "motion_v8", tmp_path / "motion_vlm"
    if motion is not None:
        (md / "m").mkdir(parents=True)
        (md / "m" / f"{unit}.json").write_text(json.dumps(motion))
    if p_same is not None:
        (vd / "m").mkdir(parents=True)
        (vd / "m" / f"{unit}.json").write_text(json.dumps({"p_same_motion": p_same}))
    kw = dict(report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,))
    g = evaluate("m", unit, family, "", motion_vlm_dirs=(vd,), **kw)
    assert (g.status, g.failed, g.version, g.sources["motion_rescue"]) == (status, failed, GATE_VERSION_RESCUE, path)
    assert ("p_same_motion" in g.skipped) == (path == "pending_motion_vlm")
    # pure v8 never accepts what the rescue rejects, and differs only where the rescue decided
    p = evaluate("m", unit, family, "", motion_rescue=False, **kw)
    assert p.status == ("rejected" if path in ("rescued", "pending_motion_vlm") else status)


_T_OK = {"v9_warp_robot": 6.0, "v9_warp_bg_rel": 0.01}


@pytest.mark.parametrize("case,motion,ghost,temporal,status,failed,v9src", [
    ("ok", 0.9, 0.05, _T_OK, "accepted", [], "scored"),
    ("ghost_arm", 0.9, 0.2, _T_OK, "rejected", ["p_arm"], "scored"),
    ("ghost_below", 0.9, 0.1999, _T_OK, "accepted", [], "scored"),
    ("warp_robot", 0.9, 0.05, {**_T_OK, "v9_warp_robot": 20.1}, "rejected", ["v9_warp_robot"], "scored"),
    ("warp_robot_at_bar", 0.9, 0.05, {**_T_OK, "v9_warp_robot": 20.0}, "accepted", [], "scored"),
    ("warp_bg", 0.9, 0.05, {**_T_OK, "v9_warp_bg_rel": 0.09}, "rejected", ["v9_warp_bg_rel"], "scored"),
    ("both", 0.9, 0.9, {**_T_OK, "v9_warp_robot": 30.0}, "rejected", ["p_arm", "v9_warp_robot"], "scored"),
    ("no_ghost", 0.9, None, _T_OK, "unscored", [], "pending_ghost"),
    ("ghost_error", 0.9, "error", _T_OK, "unscored", [], "pending_ghost"),
    ("no_temporal", 0.9, 0.05, None, "unscored", [], "pending_temporal"),
    ("temporal_nan_skips", 0.9, 0.05, {"v9_warp_robot": None, "v9_warp_bg_rel": 0.01}, "accepted", [], "scored"),
    ("v8r_reject_wins", 0.5, None, None, "rejected", ["motion_sym_pck03"], "pending_ghost,pending_temporal"),
])
def test_gate_v9(tmp_path, case, motion, ghost, temporal, status, failed, v9src):
    from manyworlds.release.gate import GATE_VERSION_RESCUE, GATE_VERSION_V9, evaluate

    unit = f"zz-a-{case}__lighting_mild"
    rep, dirs = _gate_env(tmp_path, unit, {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, "pck_0.05": 0.9}, _VIEW)
    md = tmp_path / "motion_v8"
    (md / "m").mkdir(parents=True)
    (md / "m" / f"{unit}.json").write_text(json.dumps({"motion_sym_pck03": motion, **_IN}))
    gf = tmp_path / "ghost.jsonl"
    rows = [{"unit": unit, "run": "other", "p_arm": 0.9}]  # another run's record must not leak
    if ghost == "error":
        rows.append({"unit": unit, "run": "m", "error": "Timeout"})
    elif ghost is not None:
        rows += [{"unit": unit, "run": "m", "error": "Timeout"}, {"unit": unit, "run": "m", "p_arm": ghost}]
    gf.write_text("".join(json.dumps(r) + "\n" for r in rows))
    td = tmp_path / "mv9"
    if temporal is not None:
        (td / "m" / unit).mkdir(parents=True)
        (td / "m" / unit / "gen.json").write_text(json.dumps({"metrics": temporal}))
    kw = dict(report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,))
    g = evaluate("m", unit, "lighting", "", rule="v9", ghost_files=(gf,), temporal_dirs=(td,), ghost_scope="all", **kw)
    assert (g.status, g.failed, g.version, g.sources["v9"]) == (status, failed, GATE_VERSION_V9, v9src)
    # v8r is the default and ignores the v9 keys; v9 never accepts what v8r does not
    r = evaluate("m", unit, "lighting", "", **kw)
    assert r.version == GATE_VERSION_RESCUE and "v9" not in r.sources and "p_arm" not in r.thresholds
    assert r.status == ("rejected" if case == "v8r_reject_wins" else "accepted")
    assert evaluate("m", unit, "lighting", "", rule="v8r", **kw).to_dict() == r.to_dict()
    one = evaluate("m", unit, "lighting", "", ghost=True, ghost_files=(gf,), ghost_scope="all", **kw)
    assert one.version == GATE_VERSION_RESCUE + "+ghost" and "v9_warp_robot" not in one.thresholds


@pytest.mark.parametrize("sid,arms,status,scope", [
    ("zz-hid", "right_hidden", "rejected", "hidden_right"),
    ("zz-both", "both", "accepted", "both_or_single"),
    ("zz-nogt", None, "accepted", "no_gt"),
])
def test_gate_v9_ghost_hidden_arm_scope(tmp_path, sid, arms, status, scope):
    from manyworlds.release.gate import evaluate

    unit = f"{sid}__robot_appearance_mild"
    rep, dirs = _gate_env(tmp_path, unit, {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, "pck_0.05": 0.9}, _VIEW)
    md = tmp_path / "motion_v8"
    (md / "m").mkdir(parents=True)
    (md / "m" / f"{unit}.json").write_text(json.dumps({"motion_sym_pck03": 0.9, **_IN}))
    sd = tmp_path / "sources"
    if arms is not None:
        (sd / sid).mkdir(parents=True)
        vis = np.zeros((40, 6), bool)
        vis[:, :3 if arms == "right_hidden" else 6] = True
        np.savez(sd / sid / "gt.npz", keypoint_names=np.array([f"{s}:j{k}" for s in ("left", "right") for k in range(3)]),
                 keypoint_visible=vis)
    gf = tmp_path / "ghost.jsonl"
    gf.write_text(json.dumps({"unit": unit, "run": "m", "p_arm": 0.6}) + "\n")
    td = tmp_path / "mv9"
    (td / "m" / unit).mkdir(parents=True)
    (td / "m" / unit / "gen.json").write_text(json.dumps({"metrics": _T_OK}))
    g = evaluate("m", unit, "robot_appearance", "", report=rep, extra_score_dirs=dirs, require_edit=True,
                 motion_dirs=(md,), rule="v9", ghost_files=(gf,), temporal_dirs=(td,), ghost_source_dirs=(sd,))
    assert (g.status, g.sources["ghost_scope"], "p_arm" in g.thresholds) == (status, scope, arms == "right_hidden")


@pytest.mark.parametrize("case,luma,dr,status,failed,src", [
    ("bright", 60.0, None, "accepted", [], None),
    ("dark_visible", 10.0, 40.0, "accepted", [], "visible"),
    ("dark_at_bar", 8.0, 25.0, "accepted", [], "visible"),
    ("dark_robot_hidden", 10.0, 24.9, "rejected", ["luma"], "robot_not_visible"),
    ("too_dark", 7.9, 90.0, "rejected", ["luma"], "too_dark"),
    ("dark_no_record", 10.0, "missing", "unscored", [], "pending_exposure"),
])
def test_gate_v9_exposure(tmp_path, case, luma, dr, status, failed, src):
    from manyworlds.release.gate import evaluate

    unit = f"zz-a-{case}__lighting_strong"
    rep, dirs = _gate_env(tmp_path, unit, {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": luma, "pck_0.05": 0.9}, _VIEW)
    md = tmp_path / "motion_v8"
    (md / "m").mkdir(parents=True)
    (md / "m" / f"{unit}.json").write_text(json.dumps({"motion_sym_pck03": 0.9, **_IN}))
    ef = tmp_path / "feats.jsonl"
    rows = [{"run": "other", "unit": unit, "robot_dr": 99.0}]
    if dr not in (None, "missing"):
        rows.append({"run": "m", "unit": unit, "robot_dr": dr})
    ef.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kw = dict(report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,))
    g = evaluate("m", unit, "lighting", "", exposure_vis=True, exposure_files=(ef,), **kw)
    assert (g.status, g.failed, g.sources.get("exposure")) == (status, failed, src)
    assert g.version.endswith("+exposure")
    # v8r keeps the absolute floor
    r = evaluate("m", unit, "lighting", "", **kw)
    assert r.status == ("accepted" if luma >= 15 else "rejected")


_T10 = {**_T_OK, "v9_keep_lpips_black": 0.05}


@pytest.mark.parametrize("case,sid,family,motion,p_same,arms,p_arm,temporal,v9,v10k,failed10k", [
    ("ok", "zz-a", "lighting", 0.9, None, None, 0.05, _T10, "accepted", "accepted", []),
    ("rescue_dropped", "rm2-a", "lighting", 0.5, 0.5, None, 0.05, _T10, "accepted", "rejected", ["motion_sym_pck03"]),
    ("ghost_all_sources", "zz-a", "lighting", 0.9, None, "both", 0.5, _T10, "accepted", "rejected", ["p_arm"]),
    ("ghost_all_no_gt", "zz-a", "lighting", 0.9, None, None, 0.5, _T10, "accepted", "rejected", ["p_arm"]),
    ("ghost_all_below", "zz-a", "lighting", 0.9, None, "both", 0.4999, _T10, "accepted", "accepted", []),
    ("ghost_hidden_keeps_v9_bar", "zz-a", "lighting", 0.9, None, "right_hidden", 0.2, _T10, "rejected", "rejected",
     ["p_arm"]),
    ("ghost_all_pending", "zz-a", "lighting", 0.9, None, "both", None, _T10, "accepted", "unscored", []),
    ("material_bg", "zz-a", "material", 0.9, None, None, 0.05, {**_T10, "v9_warp_bg_rel": 0.05}, "accepted", "rejected",
     ["v9_warp_bg_rel"]),
    ("material_bg_at_bar", "zz-a", "material", 0.9, None, None, 0.05, {**_T10, "v9_warp_bg_rel": 0.043}, "accepted",
     "accepted", []),
    ("lighting_bg_v9_bar", "zz-a", "lighting", 0.9, None, None, 0.05, {**_T10, "v9_warp_bg_rel": 0.05}, "accepted",
     "accepted", []),
    ("keep", "zz-a", "robot_appearance", 0.9, None, None, 0.05, {**_T10, "v9_keep_lpips_black": 0.16}, "accepted",
     "rejected", ["v9_keep_lpips_black"]),
    ("keep_none_skips", "zz-a", "robot_appearance", 0.9, None, None, 0.05, {**_T_OK, "v9_keep_lpips_black": None},
     "accepted", "accepted", []),
])
def test_gate_v10(tmp_path, case, sid, family, motion, p_same, arms, p_arm, temporal, v9, v10k, failed10k):
    """Expectations are for v10k; v10 is the same without the keep check."""
    from manyworlds.release.gate import GATE_VERSION_V10, GATE_VERSION_V10K, evaluate

    unit = f"{sid}-{case}__{family}_mild"
    rep, dirs = _gate_env(tmp_path, unit, {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, "pck_0.05": 0.9}, _VIEW)
    md, vd = tmp_path / "motion_v8", tmp_path / "motion_vlm"
    (md / "m").mkdir(parents=True)
    (md / "m" / f"{unit}.json").write_text(json.dumps({"motion_sym_pck03": motion, **_IN}))
    if p_same is not None:
        (vd / "m").mkdir(parents=True)
        (vd / "m" / f"{unit}.json").write_text(json.dumps({"p_same_motion": p_same}))
    sd = tmp_path / "sources"
    sd.mkdir()
    if arms is not None:
        (sd / unit.split("__")[0]).mkdir()
        vis = np.zeros((40, 6), bool)
        vis[:, :3 if arms == "right_hidden" else 6] = True
        np.savez(sd / unit.split("__")[0] / "gt.npz",
                 keypoint_names=np.array([f"{s}:j{k}" for s in ("left", "right") for k in range(3)]), keypoint_visible=vis)
    gf = tmp_path / "ghost.jsonl"
    gf.write_text(json.dumps({"unit": unit, "run": "m", "p_arm": p_arm}) + "\n" if p_arm is not None else "")
    td = tmp_path / "mv9"
    (td / "m" / unit).mkdir(parents=True)
    (td / "m" / unit / "gen.json").write_text(json.dumps({"metrics": temporal}))
    kw = dict(report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,), motion_vlm_dirs=(vd,),
              ghost_files=(gf,), temporal_dirs=(td,), ghost_source_dirs=(sd,))
    g9 = evaluate("m", unit, family, "", rule="v9", **kw)
    gk = evaluate("m", unit, family, "", rule="v10k", **kw)
    assert (g9.status, gk.status, gk.failed, gk.version) == (v9, v10k, failed10k, GATE_VERSION_V10K)
    keep_only = failed10k == ["v9_keep_lpips_black"]
    g = evaluate("m", unit, family, "", rule="v10", **kw)
    assert (g.status, g.failed, g.version) == (("accepted", [], GATE_VERSION_V10) if keep_only
                                               else (v10k, failed10k, GATE_VERSION_V10))
    assert "v9_keep_lpips_black" not in g.thresholds
    # v10k never accepts what v10 does not, v10 never what v9 does not
    assert g.status == "accepted" or gk.status != "accepted"
    assert g9.status == "accepted" or g.status != "accepted"


@pytest.mark.parametrize("case,p_leak,p_arm,status,failed", [
    ("ok", 0.1, 0.05, "accepted", []),
    ("leak", 0.3, 0.05, "rejected", ["p_leak"]),
    ("below", 0.2999, 0.05, "accepted", []),
    ("pending", None, 0.05, "unscored", []),
    ("v10_reject_stays", 0.1, 0.6, "rejected", ["p_arm"]),
    ("both", 0.9, 0.6, "rejected", ["p_arm", "p_leak"]),
])
def test_gate_v11(tmp_path, case, p_leak, p_arm, status, failed):
    from manyworlds.release.gate import GATE_VERSION_V11, evaluate

    unit = f"zz-a-{case}__lighting_mild"
    rep, dirs = _gate_env(tmp_path, unit, {"obj_traj_err": 0.1, "p_edit": 0.8, "luma": 60.0, "pck_0.05": 0.9}, _VIEW)
    md = tmp_path / "motion_v8"
    (md / "m").mkdir(parents=True)
    (md / "m" / f"{unit}.json").write_text(json.dumps({"motion_sym_pck03": 0.9, **_IN}))
    sd = tmp_path / "sources"
    sd.mkdir()
    gf = tmp_path / "ghost.jsonl"
    gf.write_text(json.dumps({"unit": unit, "run": "m", "p_arm": p_arm}) + "\n")
    td = tmp_path / "mv9"
    (td / "m" / unit).mkdir(parents=True)
    (td / "m" / unit / "gen.json").write_text(json.dumps({"metrics": _T10}))
    ld = tmp_path / "leak"
    ld.mkdir()
    if p_leak is not None:
        (ld / "leak_x.jsonl").write_text(json.dumps({"key": f"m|{unit}", "p_leak": p_leak}) + "\n")
    kw = dict(report=rep, extra_score_dirs=dirs, require_edit=True, motion_dirs=(md,), motion_vlm_dirs=(tmp_path / "vlm",),
              ghost_files=(gf,), temporal_dirs=(td,), ghost_source_dirs=(sd,))
    g10 = evaluate("m", unit, "lighting", "", rule="v10", **kw)
    g = evaluate("m", unit, "lighting", "", rule="v11", leak_dir=ld, **kw)
    assert (g.status, sorted(g.failed), g.version) == (status, failed, GATE_VERSION_V11)
    assert g.sources.get("leak") == ("pending_leak" if p_leak is None else "scored")
    assert g10.status == "accepted" or g.status != "accepted"
    assert g10.status == ("rejected" if p_arm >= 0.5 else "accepted")


def test_v9_thresholds_match_proposals():
    from manyworlds.release.gate import DEFAULT_V9

    root = Path(__file__).resolve().parents[2] / "outputs" / "tmp" / "metrics_v9" / "proposal.json"
    if not root.exists():
        pytest.skip("metrics_v9 proposal not available")
    joint = json.loads(root.read_text())["joint"]["theta"]
    # the robot bar is relaxed from the proposal's 17.19 to 20 (outputs/tmp/gatev9/REPORT.md)
    assert DEFAULT_V9["temporal"]["keys"] == {**joint, "v9_warp_robot": 20.0}
    assert DEFAULT_V9["ghost"] == {**DEFAULT_V9["ghost"], "key": "p_arm", "theta": 0.2, "scope": "hidden_arm"}


def test_rescue_theta_matches_motion_check():
    from manyworlds.bench.metrics.motion_check import VLM_RESCUE_THETA
    from manyworlds.release.gate import DEFAULT_V8_RESCUE

    assert DEFAULT_V8_RESCUE["theta"] == VLM_RESCUE_THETA


# --------------------------------------------------------------------------- writer / validator / hdf5

def _video(path: Path, n: int, h: int = 32, w: int = 48, fps: int = 24):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as c:
        try:
            s = c.add_stream("libx264", rate=fps)
        except Exception:
            s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for i in range(n):
            img = np.full((h, w, 3), (i * 10) % 255, np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def test_writer_validate_and_hdf5(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    h5py = pytest.importorskip("h5py")
    from manyworlds.release.hdf5 import check_hdf5, lerobot_to_hdf5
    from manyworlds.release.lerobot_v21 import LeRobotV21Writer, probe_video, validate

    vids = []
    for i, n in enumerate((10, 7)):
        p = tmp_path / f"v{i}.mp4"
        _video(p, n)
        vids.append((p, n))
    vinfo = probe_video(vids[0][0])
    assert vinfo["frames"] == 10 and vinfo["fps"] == 24
    w = LeRobotV21Writer(tmp_path / "ds", fps=24, robot_type="toy", video_key="observation.images.rendered",
                         video_info=vinfo, state_names=["s0", "s1"], action_names=["a0"])
    for p, n in vids:
        idx, _ = gen_to_source_index(n, 20)
        w.add_episode(p, np.random.rand(n, 2), np.random.rand(n, 1), "pick the cube",
                      extra_cols={"source_frame_index": idx, "source_timestamp": idx / 15.0},
                      meta={"source_id": "toy", "gate": {"status": "accepted"}})
    w.finalize({"subset": "release"})
    res = validate(tmp_path / "ds")
    assert res["ok"], res["errors"]
    assert res["episodes"] == 2 and res["frames"] == 17
    info = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_tasks"] == 1
    stats = [json.loads(l) for l in (tmp_path / "ds" / "meta" / "episodes_stats.jsonl").read_text().splitlines()]
    assert np.asarray(stats[0]["stats"]["observation.images.rendered"]["mean"]).shape == (3, 1, 1)
    with pytest.raises(FileExistsError):
        LeRobotV21Writer(tmp_path / "ds", fps=24, robot_type="toy", video_key="k", video_info=vinfo,
                         state_names=["s0"], action_names=["a0"])

    for images in (False, True):
        out = tmp_path / f"ds_{images}.hdf5"
        lerobot_to_hdf5(tmp_path / "ds", out, images=images)
        assert check_hdf5(out, tmp_path / "ds")["ok"]
        with h5py.File(out, "r") as h:
            assert h["data"].attrs["num_demos"] == 2
            assert h["data/demo_1/actions"].shape == (7, 1)
            assert ("rendered_image" in h["data/demo_0/obs"]) == images
            assert [x.decode() for x in h["mask/accepted"][()]] == ["demo_0", "demo_1"]


def test_validate_detects_frame_mismatch(tmp_path):
    pytest.importorskip("pyarrow")
    from manyworlds.release.lerobot_v21 import LeRobotV21Writer, probe_video, validate

    p = tmp_path / "v.mp4"
    _video(p, 6)
    w = LeRobotV21Writer(tmp_path / "ds", fps=24, robot_type="toy", video_key="observation.images.rendered",
                         video_info=probe_video(p), state_names=["s"], action_names=["a"])
    idx = np.arange(5)
    w.add_episode(p, np.zeros((5, 1)), np.zeros((5, 1)), "t", extra_cols={"source_frame_index": idx, "source_timestamp": idx * 1.0})
    w.finalize()
    res = validate(tmp_path / "ds")
    assert not res["ok"] and any("video 6 frames" in e for e in res["errors"])


# --------------------------------------------------------------------------- real sources (shared storage)

REAL = ["rc-AdjustToasterOvenTemperature-ep000011-left", "droid-ep000019-exterior1",
        "coin-agibotg1picksupbatteryb-ep000126-camhighcenterfisheye", "rm2-graborangecapacitorfromleftshelftorightd-1011094249-top"]


@pytest.mark.parametrize("sid", REAL)
def test_read_signals_real_source(sid):
    pytest.importorskip("pandas")
    pytest.importorskip("h5py")
    if not (SOURCES / sid / "source.json").exists():
        pytest.skip("bench source not available")
    from manyworlds.release.signals import SignalsUnavailable, load_source, read_signals

    src = load_source(sid, SOURCES)
    try:
        sig = read_signals(src)
    except SignalsUnavailable as err:
        if "No such file" in str(err) or "missing" in str(err):
            pytest.skip(f"raw dataset not mounted: {err}")
        raise
    assert sig.state.shape[0] == sig.action.shape[0] == src["num_frames"]
    assert np.isfinite(sig.state).all()
    staged = src["extra"].get("robot_state_file")
    if staged and Path(staged).exists():            # the builder's own copy of the clipped state
        z = np.load(staged)
        ref = z["state"] if "state" in z else z["arm_joints"]
        np.testing.assert_allclose(sig.state[:, :ref.shape[1]], ref, atol=1e-6)
