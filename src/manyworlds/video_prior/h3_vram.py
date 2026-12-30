"""H3 DiffSynth VRAM placement. GPU-resident by default; CPU offload is opt-in.

Official MiniMax-H3 examples park weights on CPU (`offload_device=cpu`,
`onload_device=cpu`). On B200 that mainly costs first-step host paging;
steady-state Ref2VA stays ~20s/step because the packed reference+target
sequence is the limiter. G2 / Ref2VA must not use CPU offload unless the
caller passes `--cpu-offload` or `H3_CPU_OFFLOAD=1`.
"""
from __future__ import annotations

import os
from typing import Any, Mapping


_CPU_OFFLOAD_ENV = "H3_CPU_OFFLOAD"
_HOST_DEVICES = {"cpu", "disk"}


def _env_cpu_offload() -> bool:
    return os.environ.get(_CPU_OFFLOAD_ENV, "").strip().lower() in {"1", "true", "yes"}


def h3_vram_config(*, cpu_offload: bool = False) -> dict[str, Any]:
    """Return DiffSynth ModelConfig VRAM kwargs.

    Default: offload/onload/preparing/computation all on CUDA, matching
    DiffSynth `enable_lora_hot_loading` (no host paging).
    """
    import torch

    cpu_offload = bool(cpu_offload) or _env_cpu_offload()
    parking = "cpu" if cpu_offload else "cuda"
    cfg = {
        "offload_dtype": torch.bfloat16,
        "offload_device": parking,
        "onload_dtype": torch.bfloat16,
        "onload_device": parking,
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    assert_h3_vram_placement(cfg, cpu_offload=cpu_offload)
    return cfg


def assert_h3_vram_placement(vram: Mapping[str, Any], *, cpu_offload: bool) -> None:
    """Refuse accidental CPU/disk parking unless the caller opted in."""
    parked = {
        key: vram.get(key)
        for key in ("offload_device", "onload_device")
        if _is_host_device(vram.get(key))
    }
    if parked and not cpu_offload:
        raise RuntimeError(
            "H3 VRAM config parks weights on CPU/disk "
            f"({parked}). Default is GPU-resident. Pass cpu_offload=True or "
            f"set {_CPU_OFFLOAD_ENV}=1 only when the GPU cannot hold the model."
        )
    if not cpu_offload:
        for key in ("preparing_device", "computation_device"):
            if _is_host_device(vram.get(key)):
                raise RuntimeError(
                    f"H3 VRAM config has {key}={vram.get(key)!r}; expected CUDA."
                )


def h3_vram_summary(vram: Mapping[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in vram.items()}


def _is_host_device(device: Any) -> bool:
    if device is None:
        return False
    text = str(device).split(":", 1)[0].lower()
    return text in _HOST_DEVICES
