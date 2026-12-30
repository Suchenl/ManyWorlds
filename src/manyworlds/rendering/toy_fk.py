from __future__ import annotations

import torch
from torch import nn


def _eye(batch: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(batch, 1, 1)


def _rotz(theta: torch.Tensor) -> torch.Tensor:
    B = theta.shape[0]
    c, s = torch.cos(theta), torch.sin(theta)
    out = _eye(B, device=theta.device, dtype=theta.dtype)
    out[:, 0, 0] = c; out[:, 0, 1] = -s
    out[:, 1, 0] = s; out[:, 1, 1] = c
    return out


def _transx(distance: torch.Tensor) -> torch.Tensor:
    B = distance.shape[0]
    out = _eye(B, device=distance.device, dtype=distance.dtype)
    out[:, 0, 3] = distance
    return out


class PlanarRevoluteChain(nn.Module):
    """Tiny analytic FK used only for the renderer-gradient canary."""
    def __init__(self, link_lengths: list[float], base_xyz=(0.0, 0.0, 3.0)) -> None:
        super().__init__()
        if not link_lengths:
            raise ValueError("link_lengths must be non-empty")
        self.register_buffer("link_lengths", torch.tensor(link_lengths, dtype=torch.float32), persistent=True)
        self.register_buffer("base_xyz", torch.tensor(base_xyz, dtype=torch.float32), persistent=True)

    @property
    def dof(self) -> int:
        return int(self.link_lengths.numel())

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        if q.ndim == 1:
            q = q.unsqueeze(0)
        if q.ndim != 2 or q.shape[1] != self.dof:
            raise ValueError(f"q must be (B,{self.dof}), got {tuple(q.shape)}")
        B = q.shape[0]
        lengths = self.link_lengths.to(device=q.device, dtype=q.dtype)
        base_xyz = self.base_xyz.to(device=q.device, dtype=q.dtype)
        T = _eye(B, device=q.device, dtype=q.dtype)
        T[:, :3, 3] = base_xyz
        outputs = []
        for i in range(self.dof):
            T = T @ _rotz(q[:, i])
            outputs.append(T)
            T = T @ _transx(lengths[i].expand(B))
        return torch.stack(outputs, dim=1)

    def joint_positions(self, q: torch.Tensor) -> torch.Tensor:
        if q.ndim == 1:
            q = q.unsqueeze(0)
        T_links = self.forward(q)
        lengths = self.link_lengths.to(q)
        starts = T_links[:, :, :3, 3]
        last = T_links[:, -1]
        tip_local = torch.tensor([lengths[-1], 0.0, 0.0, 1.0], device=q.device, dtype=q.dtype)
        tip = torch.einsum("bij,j->bi", last, tip_local)[..., :3]
        return torch.cat([starts, tip[:, None, :]], dim=1)
