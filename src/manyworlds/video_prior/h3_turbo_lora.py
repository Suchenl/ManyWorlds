"""Fuse public MiniMax-H3-Turbo Diffusers LoRA into a DiffSynth MiniMaxH3DiT.

The Turbo files are rank-128 PEFT adapters (`transformer_blocks.*.attn.to_q`),
not replacement DiTs. DiffSynth uses fused `blocks.*.attn.qkv_proj`. This
module maps names and interleaves Q/K/V deltas into that fused layout.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


_QKV = ("to_q", "to_k", "to_v")


def _delta(a: torch.Tensor, b: torch.Tensor, *, alpha: float, rank: int) -> torch.Tensor:
    return (float(alpha) / float(rank)) * torch.mm(b, a)


def _interleave_qkv(delta_q: torch.Tensor, delta_k: torch.Tensor, delta_v: torch.Tensor) -> torch.Tensor:
    """Match MiniMaxH3Attention: qkv.view(..., num_heads, 3, head_dim)."""
    out, inn = delta_q.shape
    if delta_k.shape != (out, inn) or delta_v.shape != (out, inn):
        raise ValueError(f"Q/K/V LoRA deltas must match, got {tuple(delta_q.shape)} {tuple(delta_k.shape)} {tuple(delta_v.shape)}")
    if out % 56 != 0:
        raise ValueError(f"Q out_features {out} is not divisible by 56 heads")
    head_dim = out // 56
    q = delta_q.view(56, head_dim, inn)
    k = delta_k.view(56, head_dim, inn)
    v = delta_v.view(56, head_dim, inn)
    return torch.stack((q, k, v), dim=1).reshape(56 * 3 * head_dim, inn)


def _pair(state: dict[str, torch.Tensor], prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    a = state[f"{prefix}.lora_A.default.weight"]
    b = state[f"{prefix}.lora_B.default.weight"]
    return a, b


def _rename_linear(key_prefix: str) -> str | None:
    """Map a Diffusers linear stem to a DiffSynth Linear module name."""
    if key_prefix.startswith("transformer_blocks."):
        rest = key_prefix[len("transformer_blocks.") :]
        idx, _, tail = rest.partition(".")
        if tail == "attn.to_out.0":
            return f"blocks.{idx}.attn.out_proj"
        if tail == "ff.net.0.proj":
            return f"blocks.{idx}.mlp.fc1"
        if tail == "ff.net.2":
            return f"blocks.{idx}.mlp.fc2"
        if tail.startswith("attn.to_"):
            return f"blocks.{idx}.attn.qkv_proj"
        return None
    if key_prefix.startswith("token_refiner.refiner_blocks."):
        rest = key_prefix[len("token_refiner.refiner_blocks.") :]
        idx, _, tail = rest.partition(".")
        if tail == "attn.to_out.0":
            return f"token_refiner.blocks.{idx}.attn.out_proj"
        if tail == "ff.net.0.proj":
            return f"token_refiner.blocks.{idx}.mlp.fc1"
        if tail == "ff.net.2":
            return f"token_refiner.blocks.{idx}.mlp.fc2"
        if tail.startswith("attn.to_"):
            return f"token_refiner.blocks.{idx}.attn.qkv_proj"
        return None
    return None


def turbo_lora_deltas(path: str | Path, *, alpha: float = 8.0) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state = load_file(str(path), device="cpu")
    stems = sorted({k.rsplit(".lora_", 1)[0] for k in state if ".lora_A.default.weight" in k})
    grouped: dict[str, dict[str, str]] = {}
    for stem in stems:
        leaf = stem.rsplit(".", 1)[-1]
        if leaf in _QKV:
            grouped.setdefault(stem.rsplit(".", 1)[0], {})[leaf] = stem
        else:
            grouped.setdefault(stem, {})["linear"] = stem

    deltas: dict[str, torch.Tensor] = {}
    for group_key, parts in grouped.items():
        if all(name in parts for name in _QKV):
            target = _rename_linear(parts["to_q"])
            if target is None:
                raise KeyError(f"unmapped QKV LoRA group {group_key}")
            pieces = []
            rank = None
            for name in _QKV:
                a, b = _pair(state, parts[name])
                rank = int(a.shape[0])
                pieces.append(_delta(a, b, alpha=alpha, rank=rank))
            deltas[target] = _interleave_qkv(*pieces)
            continue
        stem = parts["linear"]
        target = _rename_linear(stem)
        if target is None:
            raise KeyError(f"unmapped LoRA stem {stem}")
        a, b = _pair(state, stem)
        deltas[target] = _delta(a, b, alpha=alpha, rank=int(a.shape[0]))
    return deltas


def fuse_turbo_lora(module: torch.nn.Module, path: str | Path, *, alpha: float = 8.0) -> dict[str, Any]:
    """Add Turbo LoRA deltas into `module` weights. Returns a small audit dict."""
    deltas = turbo_lora_deltas(path, alpha=alpha)
    names = {name: child for name, child in module.named_modules()}
    fused = 0
    missing = []
    shape_mismatch = []
    for name, delta in deltas.items():
        child = names.get(name)
        if child is None or not hasattr(child, "weight"):
            missing.append(name)
            continue
        weight = child.weight
        if tuple(weight.shape) != tuple(delta.shape):
            shape_mismatch.append({"name": name, "weight": list(weight.shape), "delta": list(delta.shape)})
            continue
        weight.data.add_(delta.to(device=weight.device, dtype=weight.dtype))
        fused += 1
    if missing or shape_mismatch:
        raise RuntimeError(
            f"Turbo LoRA fuse incomplete: fused={fused} missing={missing[:8]} "
            f"shape_mismatch={shape_mismatch[:4]}"
        )
    return {"fused": fused, "alpha": alpha, "path": str(path), "n_deltas": len(deltas)}
