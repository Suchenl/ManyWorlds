"""Shared first-frame editor (Qwen-Image-Edit-2511 via DiffSynth, helios env).

Produces the single edited first frame that image-conditioned runs share; see
EditedFirstFrame in base.py.
"""
from __future__ import annotations
import os

import time
from pathlib import Path
from typing import Any

QWEN_EDIT = Path(os.path.expandvars("${MANYWORLDS_MODELS}/Qwen/Qwen-Image-Edit-2511"))


class QwenImageEditBackend:
    checkpoint = "Qwen/Qwen-Image-Edit-2511"

    def __init__(self) -> None:
        import torch
        from diffsynth.pipelines.qwen_image import QwenImagePipeline

        from .wan import _mc

        self.pipe = QwenImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda",
            model_configs=[_mc(QWEN_EDIT / "transformer" / "diffusion_pytorch_model*.safetensors"),
                           _mc(QWEN_EDIT / "text_encoder" / "model*.safetensors"),
                           _mc(QWEN_EDIT / "vae" / "diffusion_pytorch_model.safetensors")],
            tokenizer_config=_mc(QWEN_EDIT / "tokenizer"),
            processor_config=_mc(QWEN_EDIT / "processor"),
        )

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import torch

        from .media import read_frames

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        frame = read_frames(job["source_video"], [int(job.get("frame_index", 0))])[0]
        w, h = frame.size
        # Qwen-Image-Edit works at ~1 MP; edit there and resize back to the source size.
        s = (1024 * 1024 / (w * h)) ** 0.5
        image = self.pipe(job["prompt"], edit_image=[frame], seed=job["seed"], num_inference_steps=job["steps"],
                          height=round(h * s / 16) * 16, width=round(w * s / 16) * 16,
                          edit_image_auto_resize=True, zero_cond_t=True)
        image = image.resize((w, h))
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".partial.png")
        image.save(tmp)
        tmp.replace(out)
        return {"elapsed_sec": round(time.time() - t0, 1), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
                "checkpoint": self.checkpoint, "height": h, "width": w}
