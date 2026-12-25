#!/usr/bin/env python3
"""RoboRender asset preflight: fail closed; no downloads or inference.

With --link, create symlinks only in ignored experiments/.../runs/. The
Control-specific diffusion model must come from Control, never Camera.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REV = "16850eba4cecf929fe4094aea0be803dacb73bd5"
SHARED = Path(os.path.expandvars("${MANYWORLDS_MODELS}"))
SPECS = [
    ("diffusion_pytorch_model.safetensors", 500_000_000, False),
    ("Wan2.1_VAE.pth", 50_000_000, True),
    ("models_t5_umt5-xxl-enc-bf16.pth", 100_000_000, True),
    ("models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", 50_000_000, True),
    ("google/umt5-xxl", 0, True),
]


def validate_safetensors(path: Path) -> None:
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 8 <= length <= 100_000_000:
            raise ValueError("invalid safetensors header size")
        meta = json.loads(f.read(length))
    ends = [int(v["data_offsets"][1]) for v in meta.values()
            if isinstance(v, dict) and "data_offsets" in v]
    if not ends or path.stat().st_size < 8 + length + max(ends):
        raise ValueError("truncated or empty safetensors payload")


def symlink_safe(dest: Path, src: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        if dest.resolve() != src.resolve():
            raise RuntimeError(f"Existing link differs: {dest}")
    elif dest.exists():
        raise RuntimeError(f"Refusing to replace file: {dest}")
    else:
        dest.symlink_to(src.resolve(), target_is_directory=src.is_dir())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--link", action="store_true")
    parser.add_argument("--setup-code", action="store_true",
                        help="Clone ONLY the official small GitHub code checkout if missing; no model downloads")
    opts = parser.parse_args()
    recorded_checkout = HERE / "upstream/RoboRender-Video-Model"
    former_checkout = ROOT / "upstream/RoboRender-Video-Model"
    override = os.environ.get("ROBORENDER_UPSTREAM")
    upstream_candidates = ([Path(override)] if override else
                           [recorded_checkout, former_checkout])
    control = Path(os.environ.get(
        "ROBORENDER_CONTROL", str(SHARED / "Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control")))
    camera = Path(os.environ.get(
        "ROBORENDER_CAMERA", str(SHARED / "Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control-Camera")))
    explicit_lora = os.environ.get("ROBORENDER_LORA")
    candidate_loras = ([Path(explicit_lora)] if explicit_lora else [
        recorded_checkout / "ckpt/roborender_lora.safetensors",
        former_checkout / "ckpt/roborender_lora.safetensors",
        SHARED / "Robotics/RoboRender-Video/roborender_lora.safetensors",
        SHARED / "RoboRender/roborender-video/roborender_lora.safetensors",
        SHARED / "RoboRender/roborender-video/ckpt/roborender_lora.safetensors",
    ])
    problems = []
    upstream = None
    checkout_checks = []
    for candidate in upstream_candidates:
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(candidate), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
            if revision == REV and (candidate / "infer.py").is_file():
                upstream = candidate
                break
            checkout_checks.append(f"{candidate}: revision {revision}; expected {REV}")
        except (OSError, subprocess.CalledProcessError):
            checkout_checks.append(f"{candidate}: no usable official Git checkout")
    if upstream is None and opts.setup_code and not override and not recorded_checkout.exists():
        # Only clone the SMALL, public code checkout in the existing ignored
        # experiment/upstream/ folder. Never download model checkpoints here.
        recorded_checkout.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["git", "clone", "https://github.com/robo-render/RoboRender-Video-Model.git",
                 str(recorded_checkout)], capture_output=True, text=True, check=True)
            subprocess.run(
                ["git", "-C", str(recorded_checkout), "checkout", "--detach", REV],
                capture_output=True, text=True, check=True)
            if not (recorded_checkout / "infer.py").is_file():
                raise RuntimeError("cloned checkout has no infer.py")
            upstream = recorded_checkout
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            problems.append(f"unable to stage pinned official CODE checkout: {e}")
    if upstream is None:
        problems.append("pinned upstream code checkout unavailable; examined: "
                        + "; ".join(checkout_checks)
                        + ". Set ROBORENDER_UPSTREAM or run with --setup-code.")
    lora = next((candidate for candidate in candidate_loras
                 if candidate.is_file() and candidate.stat().st_size >= 500_000_000),
                candidate_loras[0])
    # Check all direct imports used by the pinned upstream infer.py/core/*.
    # An incomplete environment must fail before allocating a large model.
    required_packages = (
        "torch", "safetensors", "imageio", "imageio_ffmpeg", "numpy", "PIL",
        "transformers", "einops", "tqdm", "ftfy", "regex", "sentencepiece",
    )
    for package in required_packages:
        try:
            if importlib.util.find_spec(package) is None:
                problems.append(f"missing Python dependency: {package}")
        except (ImportError, ValueError) as e:
            problems.append(f"unavailable Python dependency: {package} ({e})")
    selected = {}
    for name, threshold, shared_ok in SPECS:
        candidates = [control / name] + ([camera / name] if shared_ok else [])
        src = next((p for p in candidates if p.is_dir() or
                    (p.is_file() and p.stat().st_size >= threshold)), None)
        if src is None:
            problems.append(f"missing/incomplete asset {name}: {candidates}")
        else:
            selected[name] = src
    if not lora.is_file() or lora.stat().st_size < 500_000_000:
        detail = []
        for candidate in candidate_loras:
            state = (f"{candidate.stat().st_size} bytes" if candidate.is_file()
                     else "not found")
            detail.append(f"{candidate}: {state}")
        problems.append("LoRA absent/incomplete at the known candidate paths: "
                        + "; ".join(detail)
                        + ". If weights are staged elsewhere, set ROBORENDER_LORA="
                          "/absolute/path/roborender_lora.safetensors")
    for f in (selected.get("diffusion_pytorch_model.safetensors"), lora):
        if f is not None and f.is_file():
            try:
                validate_safetensors(f)
            except (ValueError, OSError, json.JSONDecodeError) as e:
                problems.append(f"invalid safetensors asset {f}: {e}")
    # The pinned tokenizer uses AutoTokenizer.from_pretrained(path). A directory
    # can exist while missing all indexed files. Resolve it *offline*, without
    # initiating a Hub request or modifying the installed transformers version.
    tokenizer_dir = selected.get("google/umt5-xxl")
    if tokenizer_dir is not None and importlib.util.find_spec("transformers") is not None:
        try:
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(
                str(tokenizer_dir), local_files_only=True, trust_remote_code=False
            )
        except Exception as e:
            problems.append(f"offline tokenizer load failed: {tokenizer_dir}: {e}")
    model_links = HERE / "runs/roborender_robotwin_head_raw/model_links"
    report = {
        "status": "BLOCKED" if problems else "READY",
        "upstream": str(upstream) if upstream else None,
        "checked_code_locations": [str(x) for x in upstream_candidates],
        "lora": str(lora),
        "control_specific_dit": str(selected.get("diffusion_pytorch_model.safetensors", "")),
        "selected": {k: str(v) for k, v in selected.items()},
        "model_dir": str(model_links), "problems": problems,
    }
    if not problems and opts.link:
        for name, src in selected.items():
            symlink_safe(model_links / name, src)
        symlink_safe(model_links.parent / "roborender_lora.safetensors", lora)
        report["links_created"] = True
    print(json.dumps(report, indent=2))
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
