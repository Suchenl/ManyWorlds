from manyworlds.video_prior.proxy import alpha_composite
import numpy as np


def test_alpha_composite_identity_and_opaque():
    r = np.zeros((4, 4, 3), dtype=np.float32); r[..., 0] = 1.0
    b = np.zeros((4, 4, 3), dtype=np.float32); b[..., 2] = 1.0
    a = np.zeros((4, 4), dtype=np.float32); a[:, :2] = 1.0
    p = alpha_composite(r, a, b)
    assert np.allclose(p[:, :2], r[:, :2])
    assert np.allclose(p[:, 2:], b[:, 2:])
    a1 = np.ones((4, 4), dtype=np.float32)
    assert np.allclose(alpha_composite(r, a1, b), r)
