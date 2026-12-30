"""Production visual-link FK wrapping UniRobo-joint ``TorchFKNative``.

DoF FK is delegated to the imported native class. Visual-link poses reuse the
same Rodrigues / prismatic primitives and ``chain_to_link`` topology; they are
not a from-scratch FK rewrite.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .joint_imports import (
    import_chain_to_link,
    import_embodiment_spec,
    import_torch_fk_native,
)


def expand_command_q(spec, q: torch.Tensor) -> torch.Tensor:
    """Map hdf5 ``joint_action/vector`` (n_actuated) onto full token-width q."""
    if q.ndim == 1:
        q = q.unsqueeze(0)
    n_dof = len(spec.dofs)
    n_act = int(spec.n_actuated)
    if q.shape[-1] == n_dof:
        return q
    if q.shape[-1] != n_act:
        raise ValueError(
            f"q last dim must be n_actuated={n_act} or n_dof={n_dof}, got {q.shape[-1]}"
        )
    mask = torch.as_tensor(spec.actuated_mask, device=q.device, dtype=torch.bool)
    full = q.new_zeros(q.shape[0], n_dof)
    full[:, mask] = q
    return full


class ProductionRobotFK(nn.Module):
    """``q -> T_W_visual_link`` via imported TorchFKNative + visual-link chains."""

    def __init__(
        self,
        embodiment_dir: str | Path,
        visual_link_names: list[str],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        TorchFKNative = import_torch_fk_native()
        _, _, origin_to_T = import_embodiment_spec()
        chain_to_link = import_chain_to_link()
        self.embodiment_dir = Path(embodiment_dir)
        self.native = TorchFKNative(self.embodiment_dir, device=str(device), dtype=dtype)
        self.spec = self.native.spec
        self.visual_link_names = list(visual_link_names)
        if not self.visual_link_names:
            raise ValueError("visual_link_names must be non-empty")

        spec = self.spec
        name2dof: dict[str, int] = {}
        mimic_drive: dict[str, tuple[int, float, float]] = {}
        for k, dof in enumerate(spec.dofs):
            if dof.jtype in {"world_root", "robot_root", "instance_base"}:
                continue
            name2dof[dof.name] = k
            for mimic_name, mult, off in dof.mimic or []:
                mimic_drive[str(mimic_name)] = (k, float(mult), float(off))

        def _t(matrix):
            return torch.tensor(np.asarray(matrix, dtype=float), dtype=dtype, device=device)

        self._visual_chains: list[list[tuple]] = []
        for link in self.visual_link_names:
            elems = []
            for joint in chain_to_link(spec, link):
                axis = np.asarray(joint.axis, float)
                axis = axis / (np.linalg.norm(axis) + 1e-12)
                if joint.name in name2dof:
                    drive, mult, off = name2dof[joint.name], 1.0, 0.0
                elif joint.name in mimic_drive:
                    drive, mult, off = mimic_drive[joint.name]
                else:
                    drive, mult, off = -1, 1.0, 0.0
                kind = (
                    1 if joint.jtype in ("revolute", "continuous")
                    else 2 if joint.jtype == "prismatic" else 0
                )
                elems.append((
                    _t(origin_to_T(joint.origin_xyz, joint.origin_rpy)),
                    drive, _t(axis), kind, float(mult), float(off),
                ))
            self._visual_chains.append(elems)

        offset0 = spec.instance_base_pose[0] if spec.instance_base_pose else np.eye(4)
        self.register_buffer("_offset0", _t(offset0), persistent=False)
        self.register_buffer("_r0_world", _t(spec.r0_world), persistent=False)

    @property
    def n_visual_links(self) -> int:
        return len(self.visual_link_names)

    def expand_q(self, q: torch.Tensor) -> torch.Tensor:
        return expand_command_q(self.spec, q)

    def dof_T_W(self, q: torch.Tensor) -> torch.Tensor:
        """Simulator-world DoF poses ``(B, n_dof, 4, 4)`` from TorchFKNative."""
        q_full = self.expand_q(q)
        return self.native.t_root_for_dofs(q_full, robot_root_pose_w=self._r0_world.to(q_full))

    def link_T_W(self, q: torch.Tensor) -> torch.Tensor:
        """Simulator-world visual-link poses ``(B, L, 4, 4)``."""
        q_full = self.expand_q(q)
        physical = self._physical(q_full)
        return self._fk_visual(torch.cos(physical), torch.sin(physical), physical)

    def ee_positions(self, q: torch.Tensor) -> torch.Tensor:
        """World translation of ``spec.ee_links`` via visual-link or DoF poses."""
        T = self.dof_T_W(q)
        idxs = []
        for name in self.spec.ee_links:
            found = next(
                (i for i, d in enumerate(self.spec.dofs) if d.child_link == name),
                None,
            )
            if found is None:
                raise KeyError(f"ee link {name} is not a DoF child_link")
            idxs.append(found)
        return T[:, idxs, :3, 3]

    def _physical(self, q_full: torch.Tensor) -> torch.Tensor:
        from unirobo.domain.embodiment.fk_torch import _command_qpos_to_physical
        return _command_qpos_to_physical(self.spec, q_full)

    def _scaled_cs(self, cos, sin, mult: float, off: float):
        if abs(mult - 1.0) < 1e-12 and abs(off) < 1e-12:
            return cos, sin
        if abs(off) < 1e-12 and abs(abs(mult) - 1.0) < 1e-12:
            return cos, sin * (1.0 if mult > 0 else -1.0)
        theta = torch.atan2(sin, cos) * mult + off
        return torch.cos(theta), torch.sin(theta)

    def _fk_visual(self, cos, sin, disp) -> torch.Tensor:
        B = cos.shape[0]
        eye = torch.eye(4, dtype=cos.dtype, device=cos.device).expand(B, 4, 4)
        T_w_r = self._r0_world.to(device=cos.device, dtype=cos.dtype).expand(B, 4, 4)
        offset = self._offset0.to(device=cos.device, dtype=cos.dtype)
        outs = []
        for elems in self._visual_chains:
            T = eye
            for origin, drive, axis, kind, mult, off in elems:
                T = T @ origin.to(device=cos.device, dtype=cos.dtype)
                if drive < 0 or kind == 0:
                    continue
                if kind == 1:
                    c, s = self._scaled_cs(cos[:, drive], sin[:, drive], mult, off)
                    T = T @ self.native._rot_M(axis, c, s)
                elif kind == 2:
                    d = disp[:, drive] * mult + off
                    T = T @ self.native._trans_M(axis, d)
            outs.append(T_w_r @ offset @ T)
        return torch.stack(outs, 1)
