"""CPU import/shape checks for production FK wrapping TorchFKNative."""
import os
from pathlib import Path

import torch

from manyworlds.rendering.joint_imports import import_torch_fk_native, import_embodiment_spec
from manyworlds.rendering.production_fk import ProductionRobotFK, expand_command_q

EMB = Path(
    os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/"
    "RoboTwin/assets/embodiments/aloha-agilex")
)


def test_torch_fk_native_is_imported_class():
    TorchFKNative = import_torch_fk_native()
    assert TorchFKNative.__module__ == "unirobo.domain.embodiment.fk_torch"
    assert TorchFKNative.__name__ == "TorchFKNative"


def test_expand_command_q_aloha():
    _, load_embodiment, _ = import_embodiment_spec()
    spec = load_embodiment(EMB)
    q = torch.zeros(2, spec.n_actuated)
    full = expand_command_q(spec, q)
    assert full.shape == (2, len(spec.dofs))
    assert int(full[:, spec.actuated_mask].abs().sum()) == 0


def test_visual_fk_backprop_cpu():
    if not EMB.is_dir():
        return
    names = ["fl_link6", "fr_link6"]
    fk = ProductionRobotFK(EMB, names, device="cpu", dtype=torch.float32)
    q = torch.zeros(1, fk.spec.n_actuated, requires_grad=True)
    T = fk.link_T_W(q)
    assert T.shape == (1, 2, 4, 4)
    loss = T[..., :3, 3].square().sum()
    loss.backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()
    assert q.grad.abs().sum() > 0
