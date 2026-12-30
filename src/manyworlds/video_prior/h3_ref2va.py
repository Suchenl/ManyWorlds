"""Shared MiniMax-H3 Ref2VA load + generate. One-shot CLI and the resident server both use this."""
from __future__ import annotations

import glob
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
H3_ROOT = Path(os.path.expandvars("${MANYWORLDS_MODELS}/MiniMax-H3"))
TURBO_LORA_DEFAULT = Path(
    os.path.expandvars("${MANYWORLDS_MODELS}/MiniMax-H3-Turbo/"
    "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors")
)


def offline() -> None:
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MODELSCOPE_OFFLINE", "1")


def model_config(path_or_glob: str, **vram):
    from diffsynth.core.loader.config import ModelConfig

    files = sorted(glob.glob(path_or_glob)) if any(ch in path_or_glob for ch in "*?[]") else [path_or_glob]
    if not files or not Path(files[0]).exists():
        raise FileNotFoundError(f"missing local checkpoint: {path_or_glob}")
    return ModelConfig(path=files if len(files) > 1 else files[0], skip_download=True, **vram)


def align_frame_count(n: int) -> int:
    current = max(int(n), 1)
    while current % 17 != 5:
        current += 1
    return current


def load_robot_frames(src: Path, height: int, width: int, num_frames: int) -> list[Image.Image]:
    paths = sorted(src.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no png in {src}")
    src_imgs = [Image.open(p).convert("RGB").resize((width, height), Image.Resampling.BILINEAR) for p in paths]
    idx = np.linspace(0, len(src_imgs) - 1, num_frames)
    return [src_imgs[int(round(i))] for i in idx]


def load_reference_frames(src: Path, height: int, width: int, num_frames: int) -> list[Image.Image]:
    """Load either a PNG frame directory or an encoded reference video."""
    if src.is_dir():
        return load_robot_frames(src, height, width, num_frames)
    if not src.exists():
        raise FileNotFoundError(src)
    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise RuntimeError("imageio is required for encoded video references") from exc
    reader = imageio.get_reader(str(src))
    try:
        frames = [
            Image.fromarray(frame).convert("RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            for frame in reader
        ]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"reference video has no frames: {src}")
    idx = np.linspace(0, len(frames) - 1, num_frames)
    return [frames[int(round(i))] for i in idx]


def save_mp4(frames, path: Path, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from diffsynth.utils.data import save_video

    save_video(list(frames), str(path), fps=fps, quality=8)


def patch_presentation() -> None:
    from diffsynth.models import minimax_h3_text_encoder as h3enc
    import diffsynth.pipelines.minimax_h3_audio_video as h3pipe

    def _presentation_ref2va_qwen3(
        tokenizer, prompt, condition_labels, image_token_counts, video_block_token_counts, video_block_timestamps
    ):
        if not prompt:
            raise ValueError("prompt must be non-empty")
        presentation = h3enc._Presentation()
        image_seen = video_seen = 0
        for cond_type, ordinal in condition_labels:
            if cond_type == "image":
                image_seen += 1
                count = int(image_token_counts[image_seen - 1])
                presentation.text(h3enc._text_ids(tokenizer, f"<Picture {ordinal}>: "))
                presentation.vision(h3enc._vision_block_ids(tokenizer, h3enc.IMAGE_PAD, count))
            elif cond_type == "audio":
                presentation.text(h3enc._text_ids(tokenizer, f"<Audio {ordinal}>: "))
            elif cond_type == "video":
                video_seen += 1
                counts = video_block_token_counts[video_seen - 1]
                total = int(sum(int(c) for c in counts))
                presentation.text(h3enc._text_ids(tokenizer, f"<Video {ordinal}>: "))
                presentation.vision(h3enc._vision_block_ids(tokenizer, h3enc.VIDEO_PAD, total))
            else:
                raise ValueError(f"unsupported ref2va condition type {cond_type!r}")
        presentation.text(h3enc._text_ids(tokenizer, prompt))
        return presentation.build()

    h3enc.presentation_ref2va = _presentation_ref2va_qwen3
    h3pipe.presentation_ref2va = _presentation_ref2va_qwen3


def attention_implementation() -> str | None:
    import importlib

    try:
        return importlib.import_module("diffsynth.core.attention.attention").ATTENTION_IMPLEMENTATION
    except ImportError:
        return None


def load_pipeline(*, cpu_offload: bool = False, lora: str | None = None, lora_alpha: float = 8.0):
    import torch
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
    from manyworlds.video_prior.h3_vram import h3_vram_config, h3_vram_summary

    offline()
    patch_presentation()
    vram = h3_vram_config(cpu_offload=cpu_offload)
    h3 = str(H3_ROOT)
    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            model_config(os.path.join(h3, "Ref2VA/text_encoder/model*.safetensors"), **vram),
            model_config(os.path.join(h3, "Ref2VA/transformer/model*.safetensors"), **vram),
            model_config(os.path.join(h3, "Ref2VA/video_vae/source/model.safetensors"), **vram),
            model_config(os.path.join(h3, "Ref2VA/audio_vae/model.safetensors"), **vram),
        ],
        processor_config=model_config(os.path.join(h3, "Ref2VA/processor")),
        vram_limit=float(os.environ.get("H3_VRAM_LIMIT_GB", torch.cuda.mem_get_info("cuda")[1] / 1024 ** 3 - 2)),
    )
    lora_audit = None
    if lora:
        from manyworlds.video_prior.h3_turbo_lora import fuse_turbo_lora

        lora_audit = fuse_turbo_lora(pipe.dit, lora, alpha=lora_alpha)
    return pipe, lora_audit, h3_vram_summary(vram)


def generate_ref2va(
    pipe,
    *,
    prompt: str,
    robot_frames: list[Image.Image],
    picture: Image.Image | None,
    height: int,
    width: int,
    num_frames: int,
    steps: int,
    seed: int,
    pictures: list[Image.Image] | None = None,
    extra_videos: list[list[Image.Image]] | None = None,
):
    """Run H3 with stable reference ordering.

    Images become <Picture 1..N>. The compiled target-camera Visual Action is
    always <Video 1>. Additional anchor/reference videos become <Video 2..N>.
    This invariant is relied on by camera-transfer and multiview prompts.
    """
    refs = []
    all_pictures = list(pictures or [])
    if picture is not None:
        all_pictures.insert(0, picture)
    for pic in all_pictures:
        refs.append({"type": "image", "image": pic})
    refs.append({"type": "video", "video": robot_frames})
    for video in extra_videos or []:
        refs.append({"type": "video", "video": video})
    return pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=steps,
        seed=seed,
        cfg_scale=1.0,
        references=refs,
    )


def run_ref2va_job(
    pipe,
    *,
    robot_rgb_dir: str,
    out: str,
    prompt: str,
    picture: str | None = None,
    picture_refs: list[str] | None = None,
    video_refs: list[str] | None = None,
    height: int = 480,
    width: int = 640,
    num_frames: int = 124,
    steps: int = 40,
    seed: int = 42,
    lora: str | None = None,
    lora_alpha: float | None = None,
    lora_audit: dict[str, Any] | None = None,
    vram_config: dict[str, Any] | None = None,
    cpu_offload: bool = False,
) -> dict[str, Any]:
    n_frames = align_frame_count(num_frames)
    # Historical argument name kept for API compatibility. The primary motion
    # reference may now be either a PNG frame directory (Visual Action) or an
    # encoded source video (direct-edit condition).
    robot = load_reference_frames(Path(robot_rgb_dir), height, width, n_frames)
    pic = None
    if picture:
        pic = Image.open(picture).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    pics = [
        Image.open(path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        for path in (picture_refs or [])
    ]
    videos = [
        load_reference_frames(Path(path), height, width, n_frames)
        for path in (video_refs or [])
    ]
    out_path = Path(out)
    ref_mp4 = out_path.with_name(out_path.stem + "_source.mp4")
    save_mp4(robot, ref_mp4, 24)

    t0 = time.time()
    err = None
    video = audio = None
    try:
        video, audio = generate_ref2va(
            pipe,
            prompt=prompt,
            robot_frames=robot,
            picture=pic,
            pictures=pics,
            extra_videos=videos,
            height=height,
            width=width,
            num_frames=n_frames,
            steps=steps,
            seed=seed,
        )
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    if video is not None:
        save_mp4(video, out_path, 24)
        try:
            from diffsynth.utils.data.audio_video import write_video_audio

            write_video_audio(
                video=video,
                audio=audio,
                output_path=str(out_path.with_name(out_path.stem + "_av.mp4")),
                fps=24,
                audio_sample_rate=32000,
            )
        except Exception as exc:
            print("audio mux skipped:", exc, flush=True)

    summary = {
        "mode": "ref2va",
        "checkpoint_task_family": "MiniMax-H3-Ref2VA-Turbo-4step" if lora else "MiniMax-H3-Ref2VA",
        "model_path": str(H3_ROOT),
        "motion_reference": robot_rgb_dir,
        "reference_frames_dir": robot_rgb_dir if Path(robot_rgb_dir).is_dir() else None,
        "reference_video": str(ref_mp4),
        "picture": picture,
        "picture_refs": list(picture_refs or []),
        "video_refs": list(video_refs or []),
        "references": (
            ["image"] * (int(bool(picture)) + len(picture_refs or []))
            + ["video"]
            + ["video"] * len(video_refs or [])
        ),
        "output_path": str(out_path) if video is not None else None,
        "prompt": prompt,
        "resolution": [height, width],
        "frames": n_frames,
        "fps": 24,
        "steps": steps,
        "seed": seed,
        "cpu_offload": bool(cpu_offload),
        "lora": lora,
        "lora_alpha": lora_alpha if lora else None,
        "lora_audit": lora_audit,
        "vram_config": vram_config,
        "attention": attention_implementation(),
        "elapsed_sec": round(time.time() - t0, 1),
        "error": err,
        "host": os.uname().nodename,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "note": "Ref2VA via resident server or one-shot CLI. Not SDEdit.",
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        "REF2VA_SUMMARY",
        json.dumps({k: summary[k] for k in ("error", "elapsed_sec", "output_path", "frames")}),
        flush=True,
    )
    print("REF2VA", "PASS" if video is not None and err is None else "FAIL", flush=True)
    return summary
