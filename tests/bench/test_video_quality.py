import numpy as np
import pytest

from manyworlds.bench.metrics import motion_check as MC
from manyworlds.bench.metrics import temporal_negatives as N
from manyworlds.bench.metrics import video_quality as VQ
from manyworlds.bench.metrics.preservation import dilate

T, H, W = 12, 48, 64


@pytest.fixture()
def scene():
    rng = np.random.default_rng(0)
    src = rng.integers(30, 220, (T, H, W, 3), dtype=np.uint8)
    robot = np.zeros((T, H, W), bool)
    robot[:, 10:30, 12:30] = True
    obj = np.zeros((T, H, W), bool)
    obj[:, 34:40, 44:52] = True
    return src, robot, obj


def l1(a, b):
    return np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(len(a), -1).mean(1) / 255.0


def test_disk_dilate_matches_preservation(scene):
    _, robot, obj = scene
    for r in (0, 1, 4):
        assert (VQ.disk_dilate(robot | obj, r) == dilate(robot | obj, r)).all()
        assert (VQ.disk_dilate((robot | obj)[0], r) == dilate((robot | obj)[0], r)).all()


def test_worst_window():
    x = np.ones(20)
    x[5:9] = 0.0
    assert VQ.worst_window(x, w=4, hib=True) == 0.0
    assert VQ.worst_window(x, w=8, hib=True) == pytest.approx(0.5)
    assert VQ.worst_window(1 - x, w=4, hib=False) == 1.0
    assert VQ.worst_window(np.full(5, np.nan)) is None
    assert VQ.worst_window(np.array([1.0, 3.0]), w=8) == 2.0
    y = np.ones(20)
    y[:10] = np.nan
    y[12] = 0.0
    assert VQ.worst_window(y, w=4) == pytest.approx(2 / 3)
    assert VQ.worst_window(y, w=4, min_valid=1.0) == pytest.approx(0.75)


def test_pooled_worst_window():
    hits, counts = np.array([2, 2, 0, 0, 2, 2.0]), np.array([2, 2, 2, 2, 2, 2.0])
    assert VQ.pooled_worst_window(hits, counts, w=2) == 0.0
    assert VQ.pooled_worst_window(hits, counts, w=3) == pytest.approx(1 / 3)
    assert VQ.pooled_worst_window(hits, counts, w=10) == pytest.approx(8 / 12)
    assert VQ.pooled_worst_window(np.zeros(3), np.zeros(3)) is None


def test_psnr_ssim_inside_mask_only(scene):
    src, robot, _ = scene
    assert np.all(VQ.masked_psnr(src, src, robot) == VQ.PSNR_CAP)
    assert np.allclose(VQ.masked_ssim(VQ.gray(src), VQ.gray(src), robot), 1.0)
    out = src.copy()
    out[~robot] = 255 - out[~robot]
    assert np.all(VQ.masked_psnr(out, src, robot) == VQ.PSNR_CAP)
    noisy = src.copy()
    noisy[robot] = np.clip(noisy[robot].astype(int) + 20, 0, 255)
    p = VQ.masked_psnr(noisy, src, robot)
    assert np.all(p < 25) and np.all(p > 15)
    small = np.zeros_like(robot)
    assert np.isnan(VQ.masked_psnr(src, src, small)).all()


def test_masked_means_match_loop(scene):
    src, robot, _ = scene
    rng = np.random.default_rng(5)
    gen = np.clip(src.astype(int) + rng.integers(-30, 30, src.shape), 0, 255).astype(np.uint8)
    mask = rng.random(robot.shape) < 0.3
    ref = [10 * np.log10(255.0 ** 2 / np.mean((gen[t][mask[t]].astype(float) - src[t][mask[t]]) ** 2)) for t in range(T)]
    assert np.allclose(VQ.masked_psnr(gen, src, mask), ref, atol=1e-4)
    g, s = VQ.gray(gen), VQ.gray(src)
    ref = [VQ.ssim_map(g[t], s[t])[mask[t]].mean() for t in range(T)]
    assert np.allclose(VQ.masked_ssim(g, s, mask), ref, atol=1e-5)


def test_luma_normalized_ignores_gain(scene):
    src, robot, _ = scene
    dark = (src.astype(np.float32) * 0.6 + 10).astype(np.uint8)
    g, s = VQ.gray(dark), VQ.gray(src)
    raw = VQ.masked_psnr(dark, src, robot)
    gl = VQ.match_luma(g, s, robot)
    ln = VQ.masked_psnr(np.repeat(gl[..., None], 3, -1), np.repeat(s[..., None], 3, -1), robot)
    assert np.all(ln > raw + 10)
    assert np.all(VQ.masked_ssim(gl, s, robot) > 0.95)


def test_paint_black_and_keep_region(scene):
    src, robot, obj = scene
    b = VQ.paint_black(src, ~robot)
    assert (b[~robot] == 0).all() and (b[robot] == src[robot]).all()
    k = VQ.keep_region("robot_appearance", robot, obj)
    assert not (k & robot).any() and k.any()
    ko = VQ.keep_region("object", robot, obj)
    assert not (ko & obj).any() and (ko & robot).any()
    assert VQ.keep_region("lighting", robot, obj) is None
    assert VQ.keep_region("object", robot, None) is None


def test_fidelity_curves_family_rules(scene):
    src, robot, obj = scene
    c = VQ.fidelity_curves(src, src, robot, "scene", obj, l1)
    assert np.allclose(c["robot_lpips_black"], 0) and "keep_lpips_black" not in c
    edited = src.copy()
    edited[robot] = 255 - edited[robot]
    c = VQ.fidelity_curves(edited, src, robot, "robot_appearance", obj, l1)
    assert np.allclose(c["keep_lpips_black"], 0)
    s = VQ.summarize(c, "robot_appearance")
    assert s["v9_robot_psnr"] < 20 and s["v9_robot_lpips_black_ww"] > 0
    assert s["v9_keep_lpips_black"] == 0.0
    s = VQ.summarize(VQ.fidelity_curves(src, src, robot, "lighting", obj, l1), "lighting")
    assert s["v9_keep_lpips_black"] is None and s["v9_robot_ssim"] == pytest.approx(1.0)


def test_gate_applicable_by_family():
    for k in ("v9_robot_psnr", "v9_robot_ssim_ww", "robot_lpips_black"):
        assert not VQ.gate_applicable(k, "lighting") and not VQ.gate_applicable(k, "robot_appearance")
        assert all(VQ.gate_applicable(k, f) for f in ("material", "clutter", "object", "scene"))
    assert VQ.gate_applicable("v9_robot_ssim_ln", "lighting") and VQ.gate_applicable("v9_robot_psnr_ln", "lighting")
    assert not VQ.gate_applicable("v9_robot_psnr_ln", "robot_appearance")
    for f in ("lighting", "robot_appearance", "scene", "object"):
        assert VQ.gate_applicable("v9_robot_depth_err_ww", f) and VQ.gate_applicable("v9_robot_edge_f", f)
    assert not VQ.gate_applicable("v9_object_depth_err", "object")
    assert not VQ.gate_applicable("v9_ghost_depth", "clutter") and VQ.gate_applicable("v9_ghost_motion", "clutter")


def test_fit_scale_shift_recovers_affine_with_outliers():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, 500)
    y = 3 * x + 0.5
    y[:20] += 10
    a, b = VQ.fit_scale_shift(x, y)
    assert a == pytest.approx(3, abs=1e-6) and b == pytest.approx(0.5, abs=1e-6)
    assert VQ.fit_scale_shift(np.ones(5), np.full(5, 2.0)) == (1.0, 1.0)


def test_edge_f():
    img = np.zeros((40, 40), np.float32)
    img[:, 20:] = 200
    e = VQ.edge_map(img)
    region = np.ones_like(e)
    assert VQ.edge_f(e, e, region, 1.0) == 1.0
    assert VQ.edge_f(e, np.roll(e, 1, 1), region, 1.5) == 1.0
    assert VQ.edge_f(e, np.roll(e, 8, 1), region, 1.5) == 0.0
    assert VQ.edge_f(e, np.zeros_like(e), region, 1.0) == 0.0
    assert np.isnan(VQ.edge_f(np.zeros_like(e), np.zeros_like(e), region, 1.0))


def _depth(robot, near=2.0):
    d = np.ones(robot.shape, np.float32)
    d[robot] = near
    return d


def test_structure_curves_invariant_to_appearance_and_affine_depth(scene):
    src, robot, obj = scene
    ds = _depth(robot)
    recolor = src.copy()
    recolor[robot] = (255 - recolor[robot]) // 2 + 60
    c = VQ.structure_curves(recolor, src, 0.5 * ds + 3, ds, robot, obj, "robot_appearance")
    assert np.nanmax(c["robot_depth_err"]) < 1e-6 and np.nanmin(c["robot_depth_edge_f"]) == 1.0
    assert np.allclose(c["ghost_depth"], 0)
    moved = np.roll(robot, 10, 2)
    c = VQ.structure_curves(src, src, _depth(moved), ds, robot, obj, "lighting")
    assert np.nanmean(c["robot_depth_err"]) > 0.1 and np.nanmean(c["robot_depth_edge_f"]) < 0.7
    assert "object_depth_err" in c
    assert "object_depth_err" not in VQ.structure_curves(src, src, ds, ds, robot, obj, "object")


def test_structure_ghost_signals(scene):
    src, robot, obj = scene
    robot = np.zeros_like(robot)
    robot[:, 10:30, 4:16] = True
    ds = _depth(robot)
    ghost = robot.copy()
    ghost[:, 10:30, 50:62] = True
    zero = np.zeros((T - 1, H, W, 2), np.float32)
    fg = zero.copy()
    fg[:, 10:30, 50:62, 0] = 3.0
    c = VQ.structure_curves(src, src, _depth(ghost), ds, robot, None, "scene", fg, zero)
    out = ~VQ.support_region(robot, None)
    frac = (ghost[0] & out).sum() / out.sum()
    assert np.allclose(c["ghost_depth"], frac) and np.allclose(c["ghost_motion"], frac)
    c = VQ.structure_curves(src, src, ds, ds, robot, None, "scene", zero, zero)
    assert np.allclose(c["ghost_depth"], 0) and np.allclose(c["ghost_motion"], 0)


def test_backward_warp_shift():
    f = np.zeros((1, 10, 10), np.float32)
    f[0, :, 3] = 1.0
    flow = np.zeros((1, 10, 10, 2), np.float32)
    flow[..., 0] = -2.0
    w, inb = VQ.backward_warp(f, flow)
    assert w[0, 5, 5] == 1.0 and w[0, 5, 3] == 0.0
    assert not inb[0, :, :2].any() and inb[0, :, 2:].all()


def test_fb_consistency_flags_mismatch():
    bw = np.full((1, 8, 8, 2), 1.0, np.float32)
    assert VQ.fb_consistent(bw, -bw).sum() > 0
    assert not VQ.fb_consistent(bw * 5, bw * 5).any()


def test_temporal_curves_zero_for_copy_and_positive_for_flicker(scene):
    src, robot, obj = scene
    static = np.repeat(src[:1], T, 0)
    zero = np.zeros((T - 1, H, W, 2), np.float32)
    c = VQ.temporal_curves(static, static, zero, zero, robot, obj)
    for k in ("warp_robot", "warp_bg", "warp_robot_rel", "warp_bg_rel"):
        assert np.allclose(c[k], 0)
    fl = N.flicker(static, 0.2, np.random.default_rng(1))
    c = VQ.temporal_curves(fl, static, zero, zero, robot, obj)
    assert np.nanmean(c["warp_bg"]) > 3 and np.nanmean(c["warp_robot"]) > 3
    bright = np.clip(static.astype(int) + 30, 0, 255).astype(np.uint8)
    c = VQ.temporal_curves(bright, static, zero, zero, robot, obj)
    assert np.allclose(c["warp_bg"], 0)


def test_sym_pck_curve_matches_motion_check():
    rng = np.random.default_rng(3)
    Tm, Kp, diag = 10, 4, 100.0
    base = rng.uniform(10, 90, (Tm, Kp, 2)).astype(np.float32)

    def tracks(x):
        return {"kf": x, "kfv": np.ones((Tm, Kp)), "kb": x, "kbv": np.ones((Tm, Kp)), "fb": x, "bf": x}

    gen = base.copy()
    gen[6:, :2] += 5.0
    vis = np.ones((Tm, Kp), bool)
    h, c = VQ.sym_pck_curve(tracks(gen), tracks(base), vis, diag)
    names = [f"k{i}" for i in range(Kp)]
    ref = MC.symmetric_scores(tracks(gen), tracks(base), vis, names, diag)["sym_pck03"]
    assert h.sum() / c.sum() == pytest.approx(ref)
    s = VQ.summarize({"motion_hits": h, "motion_counts": c})
    assert s["v9_motion_sym_pck03"] == pytest.approx(ref)
    assert s["v9_motion_sym_pck03_ww"] < s["v9_motion_sym_pck03"]


def test_negatives_deterministic_and_local(scene):
    src, robot, _ = scene
    for name in [N.variant_name(k, m) for k, m in N.variants()]:
        a, ma = N.make(name, src, robot, 7)
        b, _ = N.make(name, src, robot, 7)
        assert a.shape == src.shape and a.dtype == np.uint8 and (a == b).all()
        assert not (a == src).all(), name
        if ma["kind"] in ("robot_blur", "robot_noise", "robot_jitter"):
            far = ~VQ.disk_dilate(robot, N.MASK_DILATE + 12)
            assert (a[far] == src[far]).all(), name
        if "t0" in ma and ma["kind"] != "freeze":
            assert (a[: ma["t0"]] == src[: ma["t0"]]).all()


def test_ghost_and_invariance_controls(scene):
    src, robot, _ = scene
    robot = np.zeros_like(robot)
    robot[:, 10:30, 4:16] = True
    for name in [N.variant_name(k, m) for k, m in N.extra_variants()]:
        a, meta = N.make(name, src, robot, 3)
        assert a.shape == src.shape and a.dtype == np.uint8 and not (a == src).all(), name
        assert (a == N.make(name, src, robot, 3)[0]).all()
    g, meta = N.make("ghost@1", src, robot, 0)
    sup = VQ.support_region(robot, None, N.GHOST_SUPPORT_FRAC)
    assert (g[:, sup] == src[:, sup]).all() and meta["ghost_frac"] > 0.01
    r, _ = N.make("robot_recolor@120", src, robot, 0)
    far = ~VQ.disk_dilate(robot, N.MASK_DILATE + 1)
    assert (r[far] == src[far]).all() and not (r[robot] == src[robot]).all()
    for k in ("ghost", "robot_recolor", "relight"):
        assert k not in N.NEG_TYPES


def test_identity_control(scene):
    src, robot, _ = scene
    assert (N.make("identity@0", src, robot, 1)[0] == src).all()
    assert "identity" not in N.NEG_TYPES


def test_freeze_then_jump(scene):
    src, robot, _ = scene
    out = N.freeze(src, 4, 3)
    assert all((out[t] == src[3]).all() for t in range(3, 7))
    assert (out[7:] == src[7:]).all() and (out[:3] == src[:3]).all()
    a, meta = N.make("freeze@4", src, robot, 0)
    assert T // 4 <= meta["t0"] <= T - 5


def test_jitter_alternate_frames(scene):
    src, robot, _ = scene
    out = N.robot_jitter(src, robot, 2)
    assert (out[0::2] == src[0::2]).all() and not (out[1::2] == src[1::2]).all()


def test_torch_backend_matches_numpy(scene):
    pytest.importorskip("torch")
    import cv2

    from manyworlds.bench.metrics.video_quality_torch import TorchVQ

    src, robot, obj = scene
    smooth = np.stack([cv2.GaussianBlur(f, (0, 0), 3) for f in src])
    rng = np.random.default_rng(2)
    gen = np.clip(smooth.astype(int) + rng.integers(-8, 8, src.shape), 0, 255).astype(np.uint8)
    gen = (gen.astype(np.float32) * 0.8 + 20).astype(np.uint8)
    ops = TorchVQ(device="cpu")
    for fam in ("scene", "object", "robot_appearance"):
        a = VQ.fidelity_curves(gen, smooth, robot, fam, obj, l1)
        b = ops.fidelity_curves(gen, smooth, robot, fam, obj, l1)
        assert set(a) == set(b)
        for k in a:
            assert np.allclose(a[k], b[k], atol=1e-3, equal_nan=True), (fam, k)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bw = np.stack([np.stack([0.7 * np.sin(yy / 7 + t), 0.4 * np.cos(xx / 9 - t)], -1) for t in range(T - 1)])
    fw = -bw
    a = VQ.temporal_curves(gen, smooth, bw, fw, robot, obj)
    b = ops.temporal_curves(gen, smooth, bw, fw, robot, obj)
    for k in a:
        assert np.allclose(a[k], b[k], atol=0.05, equal_nan=True), k


def test_upsample_flow_scales_vectors():
    f = np.zeros((2, 8, 16, 2), np.float32)
    f[..., 0], f[..., 1] = 1.0, -2.0
    u = VQ.upsample_flow(f, (16, 32))
    assert u.shape == (2, 16, 32, 2) and np.allclose(u[..., 0], 2.0) and np.allclose(u[..., 1], -4.0)
    assert VQ.upsample_flow(f, (8, 16)) is f
