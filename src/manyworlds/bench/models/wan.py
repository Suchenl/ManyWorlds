"""Wan2.1-VACE-14B (source-video track) and Wan2.2-Animate-2-14B (action track).

Adapters build jobs on the Cursor host; backends run inside the helios env
(DiffSynth-Studio-h3-v2 ships both pipelines) on a remote GPU.
"""
from __future__ import annotations
import os

import glob
import time
from pathlib import Path
from typing import Any

from manyworlds.bench.schema import EditRequest, SourceRecord

from .base import (
    Generator,
    MissingInput,
    find_control,
    find_robot_only,
    fit_resolution,
    linspace_indices,
    text_prompt,
    wan_frame_count,
)

WAN_ROOT = Path(os.path.expandvars("${MANYWORLDS_MODELS}/Wan-AI"))
DEPTH_ESTIMATOR = Path(os.path.expandvars("${MANYWORLDS_MODELS}/Depth-Anything-V2-Base-hf"))


class VaceGenerator(Generator):
    tracks = ("source_video", "source_video_ref")
    backend = "wan_vace"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        kind = self.cfg["control"]
        control, provenance = find_control(source, kind)
        if control is None:
            provenance = "estimated_depth_anything_v2" if kind == "depth" else provenance
            if kind != "depth":
                raise MissingInput(f"{source.source_id}: no {kind} control and no estimator for it")
        height, width = fit_resolution(self.cfg["resolution"], source.width, source.height)
        n_out = wan_frame_count(source.num_frames, int(self.cfg["max_frames"]))
        idx = linspace_indices(source.num_frames, n_out)
        refs = list(request.reference_images) if self.track == "source_video_ref" else []
        prompt = text_prompt(self.prompts[self.cfg["prompt"]], source, request)
        negative = self.prompts[self.cfg["negative_prompt"]]
        job = {
            "source_video": source.video_path, "control_kind": kind, "control_video": control,
            "reference_images": refs, "frame_indices": idx, "height": height, "width": width,
            "prompt": prompt, "negative_prompt": negative, "steps": int(self.cfg["steps"]),
            "cfg_scale": float(self.cfg["cfg_scale"]), "seed": int(self.cfg["seed"]), "fps": int(self.cfg["fps"]),
            "out": str((out_dir / "output.mp4").resolve()),
        }
        fields = {
            "prompt": prompt,
            "inputs": {"source_video": source.video_path, "controls": {kind: {"path": control, "provenance": provenance}},
                       "reference_images": refs, "negative_prompt": negative},
            "extra": {"checkpoint": "Wan-AI/Wan2.1-VACE-14B", "resolution": [height, width], "frames": n_out,
                      "fps": int(self.cfg["fps"]), "steps": int(self.cfg["steps"]), "cfg_scale": float(self.cfg["cfg_scale"]),
                      "frame_indices": idx,
                      "frame_policy": "single" if n_out == source.num_frames else "single_subsampled"},
        }
        return job, fields


class Animate2Generator(Generator):
    tracks = ("action_only",)
    backend = "wan_animate2"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        driving = find_robot_only(source)
        ref, ref_prov = self.reference_image(source, request)
        height, width = fit_resolution(self.cfg["resolution"], source.width, source.height)
        prompt = text_prompt(self.prompts[self.cfg["prompt"]], source, request)
        prompt_ref = self.prompts[self.cfg["prompt_ref"]]
        negative = self.prompts[self.cfg["negative_prompt"]]
        idx = list(range(source.num_frames))
        job = {
            "driving_video": driving, "reference_image": ref, "frame_indices": idx, "height": height, "width": width,
            "prompt": prompt, "prompt_ref": prompt_ref, "negative_prompt": negative,
            "steps": int(self.cfg["steps"]), "cfg_scale": float(self.cfg["cfg_scale"]), "seed": int(self.cfg["seed"]),
            "clip_len": int(self.cfg["clip_len"]), "first_num": int(self.cfg["first_num"]), "fps": int(self.cfg["fps"]),
            "out": str((out_dir / "output.mp4").resolve()),
        }
        fields = {
            "prompt": prompt,
            "inputs": {"driving_video": driving, "driving_video_kind": "robot_only_fk", "reference_image": ref,
                       "reference_image_provenance": ref_prov, "prompt_ref": prompt_ref, "negative_prompt": negative},
            "extra": {"checkpoint": "Wan-AI/Wan2.2-Animate-2-14B wan_animate_2_bf16 (base)", "resolution": [height, width],
                      "frames": len(idx), "fps": int(self.cfg["fps"]), "steps": int(self.cfg["steps"]),
                      "cfg_scale": float(self.cfg["cfg_scale"]), "frame_indices": idx, "frame_policy": "chunk",
                      "clip_len": int(self.cfg["clip_len"])},
        }
        return job, fields


# ---------------------------------------------------------------- GPU side


def _mc(path: str | Path, **vram: Any):
    from diffsynth.core.loader.config import ModelConfig

    files = sorted(glob.glob(str(path))) if any(c in str(path) for c in "*?[") else [str(path)]
    if not files or not Path(files[0]).exists():
        raise FileNotFoundError(path)
    return ModelConfig(path=files if len(files) > 1 else files[0], skip_download=True, **vram)


def _vram(offload: bool) -> tuple[dict[str, Any], float | None]:
    """Official DiffSynth low-VRAM recipe (examples/wanvideo/model_inference_low_vram), CPU instead of disk."""
    if not offload:
        return {}, None
    import torch

    cfg = {"offload_dtype": torch.bfloat16, "offload_device": "cpu", "onload_dtype": torch.bfloat16, "onload_device": "cpu",
           "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
           "computation_dtype": torch.bfloat16, "computation_device": "cuda"}
    free, _total = torch.cuda.mem_get_info("cuda")
    return cfg, free / 1024 ** 3 - 2


def _peak_gb() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)


class _WanBackend:
    def _meta(self, t0: float, frames: int, height: int, width: int) -> dict[str, Any]:
        import torch

        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": _peak_gb(), "frames": frames,
                "height": height, "width": width, "gpu_name": torch.cuda.get_device_name(), "checkpoint": self.checkpoint}


class WanVaceBackend(_WanBackend):
    checkpoint = "Wan-AI/Wan2.1-VACE-14B"

    def __init__(self, offload: bool = False) -> None:
        import torch
        from diffsynth.pipelines.wan_video import WanVideoPipeline

        root = WAN_ROOT / "Wan2.1-VACE-14B"
        vram, limit = _vram(offload)
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda",
            model_configs=[_mc(root / "diffusion_pytorch_model*.safetensors", **vram),
                           _mc(root / "models_t5_umt5-xxl-enc-bf16.pth", **vram), _mc(root / "Wan2.1_VAE.pth", **vram)],
            tokenizer_config=_mc(root / "google" / "umt5-xxl"), vram_limit=limit,
        )
        self._depth = None

    def _estimate_depth(self, frames):
        from transformers import pipeline

        if self._depth is None:
            self._depth = pipeline("depth-estimation", model=str(DEPTH_ESTIMATOR), device=0)
        return [self._depth(f)["depth"].convert("RGB") for f in frames]

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import torch

        from .media import load_image, read_frames, write_video

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        size = (job["width"], job["height"])
        idx = job["frame_indices"]
        if job.get("control_video"):
            control = read_frames(job["control_video"], idx, size)
        else:
            control = self._estimate_depth(read_frames(job["source_video"], idx, size))
        refs = [load_image(p, size) for p in job.get("reference_images") or []]
        video = self.pipe(
            prompt=job["prompt"], negative_prompt=job["negative_prompt"], vace_video=control,
            vace_reference_image=(refs if len(refs) > 1 else refs[0]) if refs else None,
            height=job["height"], width=job["width"], num_frames=len(idx), num_inference_steps=job["steps"],
            cfg_scale=job["cfg_scale"], seed=job["seed"], tiled=True,
        )
        write_video(video, job["out"], job["fps"])
        return self._meta(t0, len(video), job["height"], job["width"])


class WanAnimate2Backend(_WanBackend):
    checkpoint = "Wan-AI/Wan2.2-Animate-2-14B wan_animate_2_bf16"

    def __init__(self, offload: bool = False) -> None:
        import torch
        from diffsynth.pipelines.wan_video import WanVideoPipeline

        root = WAN_ROOT / "Wan2.2-Animate-2-14B"
        vm = root / "videomodel" / "Wan-AI"
        vram, limit = _vram(offload)
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda",
            model_configs=[_mc(root / "wan_animate_2" / "wan_animate_2_bf16.safetensors", **vram),
                           _mc(vm / "models_t5_umt5-xxl-enc-bf16.pth", **vram),
                           _mc(vm / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", **vram),
                           _mc(WAN_ROOT / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth", **vram)],
            tokenizer_config=_mc(vm / "umt5-xxl"), vram_limit=limit,
        )

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import torch

        from .media import load_image, read_frames, write_video

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        size = (job["width"], job["height"])
        driving = read_frames(job["driving_video"], job["frame_indices"], size)
        ref = load_image(job["reference_image"], size)
        kwargs = dict(prompt=job["prompt"], negative_prompt=job["negative_prompt"], animate2_prompt_ref=job["prompt_ref"],
                      height=job["height"], width=job["width"], num_inference_steps=job["steps"],
                      cfg_scale=job["cfg_scale"], seed=job["seed"], tiled=True)
        frames = generate_long_video(self.pipe, ref, driving, job["clip_len"], job["first_num"], **kwargs)
        write_video(frames, job["out"], job["fps"])
        return self._meta(t0, len(frames), job["height"], job["width"])


def generate_long_video(pipe, reference_image, cond_images, clip_len, first_num=1, **kwargs):
    """Official DiffSynth Wan-Animate-2 multi-clip recipe (examples/.../Wan2.2-Animate-2-14B.py)."""
    def zigzag_padding(array, target_len):
        if len(array) == 1:
            return [array[0]] * target_len
        i, flip, out = 0, False, []
        while len(out) < target_len:
            out.append(array[i])
            i += -1 if flip else 1
            if i == 0 or i == len(array) - 1:
                flip = not flip
        return out[:target_len]

    real_len = len(cond_images)
    step = clip_len - first_num
    num_clips = 1 if real_len <= clip_len else (real_len - clip_len + step - 1) // step + 1
    target_len = clip_len + (num_clips - 1) * step
    if real_len < target_len:
        cond_images = zigzag_padding(cond_images, target_len)
    frames, prev_tail = [], None
    for c in range(num_clips):
        seg = cond_images[c * step:c * step + clip_len]
        out = pipe(animate2_reference_image=reference_image, animate2_reference_video=seg,
                   animate2_refert_images=None if c == 0 else prev_tail, num_frames=clip_len, **kwargs)
        prev_tail = out[-first_num:]
        frames.extend(out if c == 0 else out[first_num:])
    return frames[:real_len]
