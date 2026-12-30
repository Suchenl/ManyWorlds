"""CPU-only tests for the W2 realism pipeline (no GPU, no model weights, no video decoding)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism import jedi as J  # noqa: E402
from manyworlds.bench.realism import pool as P  # noqa: E402
from manyworlds.bench.realism import probe as PR  # noqa: E402
from manyworlds.bench.realism.preprocess import CANON, cache_path, central_window, filter_chain, uniform_indices  # noqa: E402
from manyworlds.bench.realism.scoring import merge_metrics  # noqa: E402

POOL = REPO / "configs/bench/realism_pool.json"


def test_hash_split_is_deterministic_and_near_fraction():
    keys = [f"episode_{i:06d}" for i in range(20000)]
    a = [P.is_reserved_for_eval("droid", k) for k in keys]
    assert a == [P.is_reserved_for_eval("droid", k) for k in keys]
    assert abs(np.mean(a) - P.RESERVE_FRACTION) < 0.02
    assert not P.is_reserved_for_eval("libero", keys[0])  # only eval-source domains are reserved


@pytest.mark.skipif(not POOL.exists(), reason="pool not built")
def test_pool_excludes_reserved_and_is_two_class():
    cfg = json.loads(POOL.read_text())
    dom = {"droid": "droid", "robomind2": "robomind2", "robotwin2": "robotwin", "robocasa365": "robocasa365"}
    for e in cfg["entries"]:
        if e["source"] in dom:
            assert not P.is_reserved_for_eval(dom[e["source"]], e["episode_key"]), e["id"]
    labels = {e["label"] for e in cfg["entries"]}
    assert labels == {0, 1}
    res = cfg["reserved_for_eval"]
    assert res["fraction"] >= 0.3
    for d in ("droid", "robomind2", "robotwin"):
        assert res["counts"][d] > 0
    assert len({e["id"] for e in cfg["entries"]}) == len(cfg["entries"])


def test_jedi_matches_official_mmd_poly():
    a = np.arange(1, 10).reshape(3, 3).astype(float)
    b = np.array([[7, 6, 5], [4, 3, 2], [1, 1, 8], [0, 2, 5]], dtype=float)
    kxx, kyy, kxy = (J.poly_kernel(u, v, degree=3, coef0=1) for u, v in ((a, a), (b, b), (a, b)))
    from sklearn.metrics.pairwise import polynomial_kernel

    ref = polynomial_kernel(a, a, 3, None, 1).mean() + polynomial_kernel(b, b, 3, None, 1).mean() - 2 * polynomial_kernel(a, b, 3, None, 1).mean()
    assert np.isclose(kxx.mean() + kyy.mean() - 2 * kxy.mean(), ref)
    x = np.random.default_rng(0).normal(size=(50, 8))
    assert abs(J.jedi(x, x)) < 1e-9
    y = x + 3.0
    assert J.jedi(x, y) > J.jedi(x, x + 0.1) > 0


def test_jedi_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    r = J.jedi_bootstrap(rng.normal(size=(60, 16)), rng.normal(0.5, 1, size=(40, 16)), n_boot=200)
    assert r["ci_low"] <= r["jedi"] <= r["ci_high"] + 1e-6
    s = J.split_half(rng.normal(size=(80, 16)), n_rep=5)
    assert s["n_half"] == 40


def test_probe_fit_and_leave_one_out():
    rng = np.random.default_rng(0)
    n = 400
    y = np.repeat([1, 0], n // 2)
    emb = np.array(["a", "b"] * (n // 4) + ["c", "d"] * (n // 4), dtype=object)
    x = rng.normal(size=(n, 16))
    x[:, 0] += 3 * y            # style direction
    x[:, 1] += (emb == "a") * 2  # identity direction, should not matter much
    split = np.array(["holdout" if i % 5 == 0 else "train" for i in range(n)])
    groups = list(zip(y, emb))
    w = PR.group_weights(y, groups)
    assert np.isclose(w.sum(), n)
    p = PR.fit(x[split == "train"], y[split == "train"], w[split == "train"], C=0.1)
    assert PR.auroc(y[split == "holdout"], p.decision(x[split == "holdout"])) > 0.95
    loo = PR.leave_one_out(x, y, emb, split, w, 0.1, groups=groups)
    assert set(loo) == {"a", "b", "c", "d"}
    assert all(v["auroc"] > 0.9 for v in loo.values())
    assert 0.0 <= float(p.p_real(x[0])[0]) <= 1.0


def test_probe_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 4)), np.array([0, 1] * 20)
    p = PR.fit(x, y, C=1.0)
    p.save(tmp_path / "p.json")
    q = PR.Probe.load(tmp_path / "p.json")
    assert np.allclose(p.decision(x), q.decision(x))


def test_merge_metrics_keeps_foreign_keys(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"model": "m", "source_id": "s", "request_id": "r", "metrics": {"pck_0.02": 0.9},
                                "usable": None, "extra": {}}))
    merge_metrics("m", "s", "r", {"p_real": 0.7, "phyjudge_PTV": 4.0}, extra={"canonical": "x"}, path=path)
    rec = json.loads(path.read_text())
    assert rec["metrics"] == {"pck_0.02": 0.9, "p_real": 0.7, "phyjudge_PTV": 4.0}
    assert rec["extra"]["realism"]["canonical"] == "x"
    with pytest.raises(KeyError):
        merge_metrics("m", "s", "r", {"pck_0.02": 0.1}, path=path)


def test_canonical_helpers():
    assert f"fps={CANON.fps}" in filter_chain() and f"scale={CANON.bottleneck}" in filter_chain()
    assert CANON.bottleneck < 180 and CANON.size % 16 == 0
    assert list(uniform_indices(100, 16))[0] == 0 and list(uniform_indices(100, 16))[-1] == 99
    assert list(central_window(5, 8)) == [0, 1, 2, 3, 4, 4, 4, 4]
    assert len(central_window(40, 16)) == 16
    assert cache_path("a/b c").name == "a__b__c.mp4"


def test_forensic_spec_is_detector_only():
    from manyworlds.bench.realism.preprocess import FORENSIC, FORENSIC_CACHE, SPECS, encoder_args

    fc, ce = filter_chain(FORENSIC), encoder_args(FORENSIC)
    assert "fps=" not in fc and "flags=area" not in fc and "scale=256:256:flags=lanczos" in fc
    assert ce[ce.index("-crf") + 1] == "18" and "-b:v" not in ce
    assert "-crf" not in encoder_args() and "scale=224:224:flags=bicubic" in filter_chain()
    assert SPECS["forensic"] == (FORENSIC, FORENSIC_CACHE) and SPECS["canon"][0] is CANON
    cfg = REPO / "outputs/bench/realism_models/p_auth_detector.json"
    if cfg.exists():
        assert json.loads(cfg.read_text())["preprocess"]["spec"] == "forensic"


def test_forensic_canonicalize_roundtrip(tmp_path):
    import subprocess

    from manyworlds.bench.realism.preprocess import FORENSIC, canonicalize_file, decode, ffmpeg_exe

    try:
        exe = ffmpeg_exe()
    except Exception:  # noqa: BLE001
        pytest.skip("no ffmpeg")
    src = tmp_path / "src.mp4"
    subprocess.run([exe, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=6",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    out = canonicalize_file(src, tmp_path / "f.mp4", c=FORENSIC)
    v = decode(out, 0)
    assert v.shape[1:] == (256, 256, 3)
    assert 95 <= len(v) <= 101  # native 25 fps kept, capped at 4 s
