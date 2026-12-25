import json

import cv2
import numpy as np

from manyworlds.release import gate as G
from manyworlds.verify import object_edit, view


def _score(tmp_path, unit, metrics, model="m"):
    d = tmp_path / model
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{unit}.json").write_text(json.dumps({"model": model, "source_id": unit.split("__")[0],
                                                "request_id": unit.split("__")[1], "metrics": metrics}))


GOOD = {"pck_0.05": 0.9, "obj_traj_err": 0.05, "view_err": 0.01, "match_frac": 1.0}


def test_gate_reads_view_and_edit_from_score_file(tmp_path):
    _score(tmp_path, "s-1__object_mild", {**GOOD, "p_edit": 0.97})
    _score(tmp_path, "s-2__object_mild", {**GOOD, "p_edit": 0.5})
    _score(tmp_path, "s-3__scene_mild", {**GOOD, "view_err": 0.3})
    ok = G.evaluate("m", "s-1__object_mild", "object", root="_none", extra_score_dirs=(tmp_path,))
    assert ok.status == "accepted"
    bad = G.evaluate("m", "s-2__object_mild", "object", root="_none", extra_score_dirs=(tmp_path,))
    assert bad.status == "rejected" and "p_edit" in bad.failed
    moved = G.evaluate("m", "s-3__scene_mild", "scene", root="_none", extra_score_dirs=(tmp_path,))
    assert moved.status == "rejected" and "view_err" in moved.failed


def test_scorer_error_is_unscored(tmp_path):
    def rec(unit, errors, metrics):
        _score(tmp_path, unit, metrics)
        p = tmp_path / "m" / f"{unit}.json"
        d = json.loads(p.read_text())
        d["extra"] = {"w1": {"timings": {"errors": errors}}}
        p.write_text(json.dumps(d))

    kw = dict(root="_none", extra_score_dirs=(tmp_path,))
    rec("e-1__lighting_mild", {"cowtracker": "OutOfMemoryError"}, {k: v for k, v in GOOD.items() if k != "pck_0.05"})
    rec("e-2__lighting_mild", {"gripper": "KeyError: 't504'"}, GOOD)
    rec("e-3__lighting_mild", {"cowtracker": "OutOfMemoryError"}, {**GOOD, "view_err": 0.5})
    assert G.evaluate("m", "e-1__lighting_mild", "lighting", **kw).status == "unscored"
    assert G.evaluate("m", "e-2__lighting_mild", "lighting", **kw).status == "accepted"
    assert G.evaluate("m", "e-3__lighting_mild", "lighting", **kw).status == "rejected"


def test_require_view(tmp_path):
    _score(tmp_path, "s-4__scene_mild", {"pck_0.05": 0.9, "obj_traj_err": 0.05})
    kw = dict(root="_none", extra_score_dirs=(tmp_path,))
    assert G.evaluate("m", "s-4__scene_mild", "scene", **kw).status == "accepted"
    assert G.evaluate("m", "s-4__scene_mild", "scene", require_view=True, **kw).status == "unscored"


def test_pck_ceiling_rule(tmp_path):
    def rec(unit, pck, ceil, real=True):
        _score(tmp_path, unit, {**GOOD, "pck_0.05": pck})
        p = tmp_path / "m" / f"{unit}.json"
        d = json.loads(p.read_text())
        d["extra"] = {"w1": {"source_policy": {"real": real}, "timings": {"pck_ceiling": {"pck_0.05": ceil}}}}
        p.write_text(json.dumps(d))

    kw = dict(root="_none", extra_score_dirs=(tmp_path,))
    rec("r-1__lighting_mild", 0.50, 0.55)
    rec("r-2__lighting_mild", 0.40, 0.55)
    rec("r-3__lighting_mild", 0.02, 0.03)
    rec("r-4__lighting_mild", 0.50, 1.00)
    rec("s-5__lighting_mild", 0.50, 0.55, real=False)
    assert G.evaluate("m", "r-1__lighting_mild", "lighting", **kw).status == "accepted"
    assert "pck_0.05" in G.evaluate("m", "r-2__lighting_mild", "lighting", **kw).failed
    low = G.evaluate("m", "r-3__lighting_mild", "lighting", **kw)
    assert low.status == "accepted" and "pck_0.05" in low.skipped
    assert "pck_0.05" in G.evaluate("m", "r-4__lighting_mild", "lighting", **kw).failed
    assert G.evaluate("m", "s-5__lighting_mild", "lighting", **kw).status == "accepted"


def _video(path, frames):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def test_view_check_identity_and_shift(tmp_path):
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((240, 320, 3)) * 255).astype(np.uint8), (0, 0), 1.2)
    frames = [np.roll(base, i, axis=1) for i in range(16)]
    _video(tmp_path / "src.mp4", frames)
    _video(tmp_path / "shift.mp4", [np.roll(f, 40, axis=1) for f in frames])
    same = view.check(tmp_path / "src.mp4", tmp_path / "src.mp4")
    assert same["match_frac"] >= 0.5 and same["view_err"] < 0.02
    moved = view.check(tmp_path / "src.mp4", tmp_path / "shift.mp4")
    assert moved["view_err"] is None or moved["view_err"] > 0.05 or moved["match_frac"] < 0.5


def test_edit_text_from_prompt():
    p = "- The requested visual variation is: Make the mug bright red. The result must look real."
    assert object_edit.edit_text(p) == "Make the mug bright red."
    assert object_edit.edit_text("", 'Is the "mug" red? The result must') == "Is the 'mug' red?"
