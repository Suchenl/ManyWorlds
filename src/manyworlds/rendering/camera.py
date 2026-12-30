from __future__ import annotations

import math
import torch


def make_intrinsics_from_fov(
    height: int,
    width: int,
    fov_y_degrees: float,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create an OpenCV-style 3x3 pinhole intrinsic matrix.

    Camera convention used throughout this package:
      +X right, +Y down, +Z forward.
    Pixel centers use principal point ((W-1)/2, (H-1)/2).
    """
    fov_y = math.radians(float(fov_y_degrees))
    fy = 0.5 * (height - 1) / math.tan(0.5 * fov_y)
    fx = fy
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    return torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )


def _as_batched_matrix(x: torch.Tensor, batch: int, rows: int, cols: int) -> torch.Tensor:
    if x.ndim == 2:
        if tuple(x.shape) != (rows, cols):
            raise ValueError(f"expected {(rows, cols)}, got {tuple(x.shape)}")
        return x.unsqueeze(0).expand(batch, -1, -1)
    if x.ndim == 3:
        if tuple(x.shape[1:]) != (rows, cols):
            raise ValueError(f"expected (*,{rows},{cols}), got {tuple(x.shape)}")
        if x.shape[0] != batch:
            raise ValueError(f"batch mismatch: {x.shape[0]} vs {batch}")
        return x
    raise ValueError(f"expected rank-2 or rank-3 matrix tensor, got rank {x.ndim}")


def world_to_camera(vertices_world: torch.Tensor, T_C_W: torch.Tensor) -> torch.Tensor:
    """Transform world vertices to OpenCV camera coordinates.

    Args:
        vertices_world: (B, V, 3)
        T_C_W: (4,4) or (B,4,4), world -> camera.
    Returns:
        (B, V, 3), +X right, +Y down, +Z forward.
    """
    if vertices_world.ndim != 3 or vertices_world.shape[-1] != 3:
        raise ValueError("vertices_world must be (B,V,3)")
    B, V, _ = vertices_world.shape
    T = _as_batched_matrix(T_C_W, B, 4, 4).to(vertices_world)
    ones = torch.ones((B, V, 1), device=vertices_world.device, dtype=vertices_world.dtype)
    v_h = torch.cat([vertices_world, ones], dim=-1)
    v_c_h = torch.einsum("bij,bvj->bvi", T, v_h)
    return v_c_h[..., :3]


def camera_to_clip(
    vertices_camera: torch.Tensor,
    K: torch.Tensor,
    *,
    height: int,
    width: int,
    near: float,
    far: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Convert OpenCV camera coordinates to nvdiffrast/OpenGL clip coordinates.

    We keep camera +Z forward for readability, then analytically construct clip
    coordinates such that x/w and y/w match the pinhole projection. The y axis is
    flipped from OpenCV-down to OpenGL-up. z/w maps near -> -1, far -> +1.
    """
    if vertices_camera.ndim != 3 or vertices_camera.shape[-1] != 3:
        raise ValueError("vertices_camera must be (B,V,3)")
    if not (0.0 < near < far):
        raise ValueError(f"require 0 < near < far, got near={near}, far={far}")
    B = vertices_camera.shape[0]
    Kb = _as_batched_matrix(K, B, 3, 3).to(vertices_camera)
    X, Y, Z_raw = vertices_camera.unbind(dim=-1)
    Z = torch.where(Z_raw.abs() < eps, Z_raw.sign() * eps + (Z_raw == 0).to(Z_raw) * eps, Z_raw)
    fx = Kb[:, 0, 0].unsqueeze(-1)
    fy = Kb[:, 1, 1].unsqueeze(-1)
    cx = Kb[:, 0, 2].unsqueeze(-1)
    cy = Kb[:, 1, 2].unsqueeze(-1)
    x_clip = (2.0 * fx / (width - 1)) * X + (2.0 * cx / (width - 1) - 1.0) * Z
    y_clip = (-2.0 * fy / (height - 1)) * Y + (1.0 - 2.0 * cy / (height - 1)) * Z
    a = (far + near) / (far - near)
    b = -2.0 * far * near / (far - near)
    z_clip = a * Z + b
    w_clip = Z
    return torch.stack([x_clip, y_clip, z_clip, w_clip], dim=-1).contiguous()


def world_to_clip(
    vertices_world: torch.Tensor,
    K: torch.Tensor,
    T_C_W: torch.Tensor,
    *,
    height: int,
    width: int,
    near: float = 0.05,
    far: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World vertices -> (clip vertices, camera vertices)."""
    v_cam = world_to_camera(vertices_world, T_C_W)
    v_clip = camera_to_clip(v_cam, K, height=height, width=width, near=near, far=far)
    return v_clip, v_cam
