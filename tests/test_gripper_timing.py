"""Controlled aperture shifts, off-grid inputs and abstentions."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from manyworlds.verify.gripper_timing import audit, estimate, needs_review


def pulse(n=81):
    return ((np.arange(n) < 25) | (np.arange(n) > 47)).astype(float)


def fingers(widths, edited=False):
    for width in widths:
        frame = np.full((240, 320), 50 if edited else 20, np.uint8)
        s = int(22 + 30 * width)
        for x in (160 - s, 160 + s):
            frame[50:140, x-6:x+6] = 240
        if edited:
            frame[200:220, 40:100] = 200
        yield frame


@pytest.mark.parametrize("k", [-16, -6, -3, 3, 6, 12, 16])
def test_lag_sign_and_hold(k):
    a = pulse()
    delayed = a[np.clip(np.arange(len(a)) - k, 0, len(a)-1)]
    result = audit(fingers(a), fingers(delayed, True), np.c_[a, a*0])
    assert result["lag"] == k
    assert result["boundary"] == (abs(k) == 16)
    # Without the persistent brightness and background edit the pulse is exact.
    clean = audit(fingers(a), fingers(delayed), a)
    assert clean["lag"] == k and clean["score"] == pytest.approx(1.0)
    assert 0.90 < result["score"] <= clean["score"]


def test_no_timing_evidence():
    a = pulse()
    result = audit(fingers(a), fingers(a, True), a)
    assert result["lag"] is None
    assert estimate(a, a*0)["reason"] == "no_aperture_change"
    assert estimate(a[:30], a[:30])["reason"] == "too_short"
    assert estimate(a*0, a)["reason"] == "constant_residual"
    # Odd and even offsets repeat on this signal. Don't report the first peak.
    assert estimate(np.arange(81) % 2, np.arange(81) % 2)["lag"] is None


def test_review_has_three_outcomes_and_strict_cutoff():
    assert needs_review(dict(lag=None, score=0.99), 0.8) is None
    assert needs_review(dict(lag=5, score=0.8), 0.8) is False
    assert needs_review(dict(lag=-4, score=0.81), 0.8) is True
    with pytest.raises(ValueError):
        needs_review(dict(lag=5, score=0.8), 1.1)


def test_input_validation_and_no_mutation():
    a = pulse()
    y = a.copy()
    estimate(y, a)
    np.testing.assert_array_equal(y, a)
    with pytest.raises(ValueError):
        estimate(y, a[:-1])
    with pytest.raises(ValueError):
        estimate(y, a, max_lag=0)
    with pytest.raises(ValueError):
        estimate(y, np.full_like(a, np.nan))
    with pytest.raises(ValueError):
        audit([], [], [])
    with pytest.raises(ValueError):
        audit(fingers(a[:2]), fingers(a[:3]), a)
    with pytest.raises(ValueError):
        audit([np.zeros((3,4))], [np.zeros((4,4))], a)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_file_cli(tmp_path):
    a = pulse()
    for name, widths in [("a", a), ("b", np.roll(a, 6))]:
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "gray",
                        "-video_size", "320x240", "-i", "-", "-c:v", "ffv1",
                        str(tmp_path / (name + ".mkv"))],
                       input=b"".join(f.tobytes() for f in fingers(widths)), check=True)
    p = tmp_path / "width.json"
    p.write_text(json.dumps(a.tolist()))
    output = subprocess.check_output([sys.executable, "-m", "manyworlds.verify.gripper_timing",
                                      str(tmp_path/"a.mkv"), str(tmp_path/"b.mkv"), str(p)])
    assert json.loads(output)["lag"] == 6
