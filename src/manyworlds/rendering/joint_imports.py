"""Import UniRobo-joint production FK/spec without copying the tested modules.

TorchFKNative lives in UniRobo-joint. Its module imports ``pytorch_kinematics``
for the legacy ``TorchFK`` class; TorchFKNative itself does not use that
dependency. When pk is absent we register a stub so the tested native class
can be imported unchanged.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

_JOINT_SRC = Path(os.environ.get(
    "MANYWORLDS_JOINT_SRC", Path(__file__).resolve().parents[4] / "UniRobo-joint" / "src"
))


def ensure_unirobo_joint_on_path() -> Path:
    src = Path(_JOINT_SRC)
    if not src.is_dir():
        raise FileNotFoundError(f"UniRobo-joint src not found: {src}")
    text = str(src)
    if text not in sys.path:
        sys.path.insert(0, text)
    return src


def _allow_missing_pytorch_kinematics() -> None:
    if "pytorch_kinematics" in sys.modules:
        return
    try:
        import pytorch_kinematics  # noqa: F401
    except ImportError:
        sys.modules["pytorch_kinematics"] = types.ModuleType("pytorch_kinematics")


def import_torch_fk_native():
    """Return the joint-repo ``TorchFKNative`` class (imported, not forked)."""
    ensure_unirobo_joint_on_path()
    _allow_missing_pytorch_kinematics()
    from unirobo.domain.embodiment.fk_torch import TorchFKNative
    return TorchFKNative


def import_embodiment_spec():
    ensure_unirobo_joint_on_path()
    from unirobo.domain.embodiment.spec import (
        EmbodimentSpec,
        load_embodiment,
        origin_to_T,
    )
    return EmbodimentSpec, load_embodiment, origin_to_T


def import_chain_to_link():
    ensure_unirobo_joint_on_path()
    from unirobo.domain.embodiment.fk import chain_to_link
    return chain_to_link
