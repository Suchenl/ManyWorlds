"""RoboTwin / SAPIEN camera conventions -> OpenCV ``K`` and ``T_C^W``.

Renderer camera convention (see ``camera.py``): +X right, +Y down, +Z forward.
RoboTwin hdf5 ``extrinsic_cv`` is already that world-to-camera 3x4.
SAPIEN entity pose used by RoboTwin ``envs/camera/camera.py`` is
``columns = [forward, left, up]`` (local +x/+y/+z).
"""
from __future__ import annotations

import numpy as np
import torch


def extrinsic_cv_to_T_C_W(extrinsic_cv: np.ndarray) -> np.ndarray:
    """Pad OpenCV ``[R|t]`` (3x4 or Tx3x4) to homogeneous 4x4 / Tx4x4."""
    E = np.asarray(extrinsic_cv, dtype=np.float64)
    if E.ndim == 2:
        if E.shape == (4, 4):
            return E
        if E.shape != (3, 4):
            raise ValueError(f"expected (3,4) or (4,4), got {E.shape}")
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = E
        return T
    if E.ndim != 3:
        raise ValueError(f"expected 2D or 3D extrinsic, got {E.shape}")
    out = np.broadcast_to(np.eye(4), (E.shape[0], 4, 4)).copy()
    if E.shape[-2:] == (4, 4):
        return E.astype(np.float64)
    if E.shape[-2:] != (3, 4):
        raise ValueError(f"expected (*,3,4) or (*,4,4), got {E.shape}")
    out[:, :3, :4] = E
    return out


def sapien_camera_pose_to_T_C_W(position, forward, left) -> np.ndarray:
    """Config.yml static camera (SAPIEN entity) -> OpenCV world-to-camera 4x4."""
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    fwd = np.asarray(forward, dtype=np.float64).reshape(3)
    lef = np.asarray(left, dtype=np.float64).reshape(3)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    lef = lef / (np.linalg.norm(lef) + 1e-12)
    up = np.cross(fwd, lef)
    up = up / (np.linalg.norm(up) + 1e-12)
    # OpenCV axes in world: X=right=-left, Y=down=-up, Z=forward
    R_w_cv = np.stack([-lef, -up, fwd], axis=1)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_w_cv.T
    T[:3, 3] = -R_w_cv.T @ pos
    return T


def as_torch_camera(K, T_C_W, *, device, dtype=torch.float32):
    K_t = torch.as_tensor(np.asarray(K, dtype=np.float64), device=device, dtype=dtype)
    T_t = torch.as_tensor(np.asarray(T_C_W, dtype=np.float64), device=device, dtype=dtype)
    if K_t.shape[-2:] != (3, 3):
        raise ValueError(f"K must be 3x3, got {tuple(K_t.shape)}")
    if T_t.shape[-2:] != (4, 4):
        raise ValueError(f"T_C_W must be 4x4, got {tuple(T_t.shape)}")
    return K_t, T_t
