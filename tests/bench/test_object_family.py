import numpy as np
import pytest

from manyworlds.bench import metrics as M
from manyworlds.bench import object_family as OF
from manyworlds.bench.metrics import preservation as P
from manyworlds.bench.metrics import transformation as X
from manyworlds.bench.schema import EditRequest

T, H, W = 8, 64, 64


def boxes(t0=0, size=10, dx=0, scale=1.0):
    m = np.zeros((T, H, W), bool)
    s = int(round(size * scale))
    for t in range(t0, T):
        x = 10 + 3 * t + dx
        m[t, 20:20 + s, x:x + s] = True
    return m


def centroid(m):
    return P.mask_centroids(m)


def test_pick_color_avoids_source_hue():
    assert OF.pick_color(None) == "cobalt blue"
    assert OF.pick_color((0.0, 0.0, 0.5)) == "cobalt blue"         # grey
    assert OF.pick_color((215.0, 0.8, 0.6)) == "bright red"        # already blue
    assert OF.pick_color((10.0, 0.8, 0.6)) == "cobalt blue"        # red / orange


def test_pick_material_avoids_source_material():
    assert OF.pick_material("apple") == "brushed stainless steel"
    assert OF.pick_material("stove knob") == "light oak wood"
    assert OF.pick_material("cabinet door") == "brushed stainless steel"
    assert OF.pick_material("small silver circuit breaker") == "light oak wood"


def test_object_color_hsv_reads_mask_pixels():
    f = np.zeros((T, H, W, 3), np.uint8)
    m = boxes()
    f[m] = (0, 0, 255)
    h, s, v = OF.object_color_hsv(f, m)
    assert abs(h - 240) < 1e-6 and s > 0.99 and v > 0.99


def test_recheck_swap():
    ok = {"new_object": "tennis ball", "size_ratio_est": 1.0, "grasp_type": "top_pinch", "old_grasp_type": "top_pinch"}
    assert OF.recheck_swap(ok, "apple") == ("tennis ball", [])
    assert OF.recheck_swap(dict(ok, new_object="none"), "apple")[0] is None
    assert "synonym_of_old" in OF.recheck_swap(dict(ok, new_object="green apples"), "apple")[1]
    assert "synonym_of_old" in OF.recheck_swap(dict(ok, new_object="coffee cup"), "cup")[1]
    assert OF.recheck_swap(dict(ok, size_ratio_est=1.5), "apple")[0] is None
    assert OF.recheck_swap(dict(ok, grasp_type="handle"), "apple")[0] is None
    assert OF.recheck_swap(dict(ok, new_object="kitchen knife"), "spatula")[1][-1].startswith("blacklist")
    door = dict(ok, new_object="framed glass-panel cabinet door")
    assert OF.recheck_swap(door, "cabinet door", part=True)[0] == "framed glass-panel cabinet door"
    assert OF.recheck_swap(dict(ok, new_object="cabinet doors"), "cabinet door", part=True)[0] is None


def test_fill_request_has_no_placeholders():
    t = {r: EditRequest(f"object_{r}", "object", r, txt, q) for r, txt, q in [
        ("mild", "Recolor the {OLD_OBJECT} a solid, saturated cobalt blue.", "Is the {OLD_OBJECT} colored cobalt blue?"),
        ("moderate", "Make the {OLD_OBJECT} look as if it were made of brushed stainless steel, with fine linear "
                     "brushing and soft metallic reflections.", "Does the {OLD_OBJECT} look like it is made of brushed metal?"),
        ("strong", "Replace the {OLD_OBJECT} with a {NEW_OBJECT}.", "Is it a {NEW_OBJECT} rather than a {OLD_OBJECT}?")]}
    r = OF.fill_request(t["mild"], "apple", color="bright red")
    assert r.text == "Recolor the apple a solid, saturated bright red." and "bright red" in r.fidelity_question
    r = OF.fill_request(t["moderate"], "stove knob", material="light oak wood")
    assert "light oak wood, with visible natural wood grain" in r.text and "made of wood" in r.fidelity_question
    r = OF.fill_request(t["strong"], "apple", new_object="tennis ball")
    assert r.fidelity_question == "Is it a tennis ball rather than a apple?"
    with pytest.raises(ValueError):
        OF.fill_request(t["strong"], "apple")


def test_object_swap_metrics_same_object_perfect():
    gt = boxes()
    s = P.object_swap_metrics(gt, gt, centroid(gt), P.diagonal(H, W))
    assert s[M.OBJ_PRESENCE_SWAP] == 1.0 and s[M.OBJ_SCALE_RATIO] == pytest.approx(1.0)
    assert s[M.OBJ_BBOX_IOU_NORM] == pytest.approx(1.0) and s[M.OBJ_TRAJ_ERR] == pytest.approx(0.0)
    assert s[M.OBJ_PRESENCE] is None


def test_object_swap_metrics_scaled_and_offset_object():
    gt = boxes()
    gen = boxes(size=10, scale=1.2, dx=2)   # bigger, constant offset: scale ~1.2, normalised shape ~1, traj ~0
    s = P.object_swap_metrics(gen, gt, centroid(gt), P.diagonal(H, W), contact=np.ones(T, bool))
    assert s[M.OBJ_SCALE_RATIO] == pytest.approx(1.2, abs=0.01)
    assert s[M.OBJ_BBOX_IOU_NORM] > 0.95 and s[M.OBJ_TRAJ_ERR] < 1e-6 and s[M.OBJ_PRESENCE_SWAP] == 1.0


def test_object_swap_metrics_missing_object():
    gt = boxes()
    s = P.object_swap_metrics(np.zeros_like(gt), gt, centroid(gt), P.diagonal(H, W))
    assert s[M.OBJ_PRESENCE_SWAP] == 0.0 and s[M.OBJ_TRAJ_ERR] == 1.0 and s[M.OBJ_SCALE_RATIO] is None
    late = boxes(t0=4)
    s = P.object_swap_metrics(late, gt, centroid(gt), P.diagonal(H, W))
    assert s[M.OBJ_PRESENCE_SWAP] == pytest.approx(0.5)


def test_segment_scores_default_unchanged_by_swap_flag():
    gt_obj = boxes()
    gt = {"robot_mask": np.zeros((T, H, W), bool), "object_mask": gt_obj, "object_centroid": centroid(gt_obj)}
    a = P.segment_scores(gt, None, None, gt_obj)
    assert set(a) == {M.ROBOT_MASK_IOU, M.ROBOT_MASK_IOU_TEXT, M.ROBOT_CONTOUR_DIST, M.OBJ_TRAJ_ERR, M.OBJ_PRESENCE,
                      M.OBJ_SHAPE_ERR}
    b = P.segment_scores(gt, None, None, gt_obj, object_swap=True)
    assert set(M.OBJECT_SWAP_KEYS) <= set(b) and b[M.OBJ_PRESENCE] is None


def test_region_mask_object_branch():
    robot = np.zeros((T, H, W), bool)
    robot[:, :10] = True
    src_o, gen_o = boxes(), boxes(dx=20)
    r = X.region_mask("object", robot, src_o, gen_object_mask=gen_o)
    assert (r >= (src_o | gen_o)).all() and not r[:, :5, :5].any()
    assert not X.region_mask("object", robot, None).any()
    with pytest.raises(ValueError):
        X.region_mask("unknown", robot, None)


def test_gate_keys_object_strong_only():
    for real in (False, True):
        assert M.gate_keys(real) == M.gate_keys(real, "material", "strong") == M.gate_keys(real, "object", "mild")
        k = M.gate_keys(real, "object", "strong")
        assert M.OBJ_PRESENCE not in k and M.OBJ_SHAPE_ERR not in k and set(M.OBJECT_SWAP_KEYS) <= set(k)
