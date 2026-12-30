"""Ground-truth shifts, confidence thresholds and frame mapping for the timing audit."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from manyworlds.verify import timing


@pytest.fixture
def clip():
    # Asymmetric moving targets with varying speeds give unique spatial and energy peaks.
    a = np.zeros((128, 54, 96), np.uint8)
    for i in range(len(a)):
        x = int(40 + 32 * np.sin(0.002 * i**2))
        y = int(20 + 16 * np.cos(0.13 * i))
        a[i, y:y+7, x:x+10] = 200
    return a


@pytest.mark.parametrize("delay", [0, 2, -4, 4, -8, 8, 16])
def test_signed_delay(clip, delay):
    delayed = clip[np.clip(np.arange(len(clip)) - delay, 0, len(clip) - 1)]
    result = timing.audit(clip, delayed, center=0)
    assert result["lag"] == result["lag_sp"] == delay
    assert result["whole_clip"] is (abs(delay) >= 4)
    if abs(delay) <= 12:
        assert result["windowed"] is (abs(delay) >= 4)
    assert result["search_boundary"] is (delay == 16)
    json.dumps(result, allow_nan=False)


def test_thresholds_and_center():
    def check(e, s, c=0):
        return timing.flags(e, 0.8, s, 0.7, [], center=c)["whole_clip"]
    assert check(4, 6)
    assert not check(4, 7)
    assert not check(-4, 4)
    assert not check(-4, -4, -1)
    assert check(3, 3, -1)
    assert not timing.flags(4, -0.1, 4, 0.8, [], center=0)["whole_clip"]
    with pytest.raises(ValueError):
        check(0, 0, 2)


def test_windows_need_two_successive_hits():
    def local(windows):
        return timing.flags(0, 1, 0, 1, windows, center=0)["windowed"]
    a, b = [0, 4, 0.3, 6, 0.5], [8, -6, 0.9, -5, 0.8]
    assert local([a]) is None
    assert local([a, b])
    assert not local([a, [8, 4, 0.299, 4, 0.9], b])
    assert not local([a, [8, 4, 0.9, 4, 0.499]])
    assert not local([a, [8, 4, 1.0, 7, 1.0]])


def test_missing_motion_is_not_a_zero_lag(clip):
    for src, gen in [(clip[:8], clip[:8]), (clip * 0, clip), (clip, clip * 0)]:
        result = timing.audit(src, gen, center=0)
        assert result["lag"] is None and result["whole_clip"] is None
        assert result["windowed"] is None


def test_mapping_requires_matching_grid(clip):
    with pytest.raises(ValueError):
        timing.audit(clip, clip[::2], center=0)
    with pytest.raises(ValueError):
        timing.audit(clip[:, :-1], clip[:, :-1], center=0)
    for idx in ([1], [-1, 0], [2, 1], [0, 128], [0.1, 2.0], [True, True]):
        with pytest.raises(ValueError):
            timing.align_source(clip, idx, 2)
    idx = [1, 3, 3, 9]
    np.testing.assert_array_equal(timing.align_source(clip, idx, len(idx)), clip[idx])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_cli_with_source_frame_map(clip, tmp_path, monkeypatch, capsys):
    def encode(path, frames):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-s", "96x54", "-i", "-", "-c:v", "ffv1", str(path)],
                       input=frames.tobytes(), check=True)
    source, render, indices = [tmp_path / f for f in ("s.mkv", "r.mkv", "indices.json")]
    encode(source, clip)
    encode(render, clip[::2])
    indices.write_text(json.dumps(list(range(0, len(clip), 2))))
    monkeypatch.setattr("sys.argv", ["timing", str(source), str(render), "--center", "0",
                                     "--indices", str(indices)])
    timing.main()
    result = json.loads(capsys.readouterr().out)
    assert result["frames"] == 64 and result["lag"] == result["lag_sp"] == 0
