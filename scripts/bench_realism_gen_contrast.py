#!/usr/bin/env python
"""Out-of-comparison generated robot videos for detector selection (image-to-video from real first frames).

First frames come from real pool entries only (never eval-reserved): --split holdout (default) builds the
detector-selection contrast set; --split train builds robot-domain *training* fakes for the p_auth head
(outputs/bench/realism_contrast_train), using only out-of-comparison, non-Wan generators.
Remote GPU only, diffusers env, one process per GPU:
  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd $REPO && CUDA_VISIBLE_DEVICES=k \
      python scripts/bench_realism_gen_contrast.py \
      --gen wan2_2_ti2v_5b --shard k --num-shards 8 --n 100'
"""

from __future__ import annotations
import os

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.pool import load_pool, unit_hash  # noqa: E402
from manyworlds.bench.realism.preprocess import ffmpeg_exe, iter_frames  # noqa: E402

M = os.path.expandvars("${MANYWORLDS_MODELS}")
W = f"{M}/Wan-AI"
GENS = {
    "wan2_2_ti2v_5b": {"kind": "wan", "path": f"{W}/Wan2.2-TI2V-5B-Diffusers", "steps": 40, "guidance": 5.0, "frames": 81, "fps": 24},
    "wan2_2_i2v_a14b": {"kind": "wan", "path": f"{W}/Wan2.2-I2V-A14B-Diffusers", "steps": 30, "guidance": 3.5, "frames": 49, "fps": 16},
    "cogvideox1_5_i2v": {"kind": "cog", "path": f"{M}/zai-org/CogVideoX1.5-5B-I2V", "steps": 50, "guidance": 6.0, "frames": 49,
                         "fps": 16, "hw": (480, 848)},
    "ltx2_i2v": {"kind": "ltx2", "path": f"{M}/Lightricks/LTX-2", "steps": 40, "guidance": 4.0, "frames": 97, "fps": 24,
                 "hw": (512, 768)},
}
H, WID = 480, 832
NEG = "static image, cartoon, rendering, CGI, simulation, blurry, low quality, distorted robot, extra limbs, text, watermark"


def first_frame(e) -> np.ndarray:
    import subprocess

    import cv2

    loc = e.locator
    if loc["kind"] == "mp4":
        cmd = [ffmpeg_exe(), "-loglevel", "error", "-nostdin"]
        if loc.get("start") is not None:
            cmd += ["-ss", f"{float(loc['start']):.3f}"]
        cmd += ["-i", loc["path"], "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
        buf = subprocess.run(cmd, check=True, capture_output=True).stdout
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    return next(iter_frames(loc, 1))


def crop_resize(img: np.ndarray, H: int = H, WID: int = WID):
    from PIL import Image

    img = np.asarray(img)
    h, w = img.shape[:2]
    tgt = WID / H
    if w / h > tgt:
        nw = int(round(h * tgt))
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else:
        nh = int(round(w / tgt))
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    return Image.fromarray(np.ascontiguousarray(img)).resize((WID, H), Image.BICUBIC)


def load_pipe(cfg):
    import torch
    from diffusers.utils import import_utils

    import_utils._xformers_available = False  # the venv's xformers build does not match its torch

    if cfg["kind"] == "wan":
        from diffusers import WanImageToVideoPipeline
        from diffusers.pipelines.wan import pipeline_wan_i2v

        if not hasattr(pipeline_wan_i2v, "ftfy"):  # ftfy absent from the shared env; prompts here are plain ASCII
            from types import SimpleNamespace

            pipeline_wan_i2v.ftfy = SimpleNamespace(fix_text=lambda t: t)
        return WanImageToVideoPipeline.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16).to("cuda")
    if cfg["kind"] == "cog":
        from diffusers import CogVideoXImageToVideoPipeline

        pipe = CogVideoXImageToVideoPipeline.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16).to("cuda")
        pipe.vae.enable_tiling()
        return pipe
    from diffusers import LTX2ImageToVideoPipeline

    pipe = LTX2ImageToVideoPipeline.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe


def task_text(e) -> str:
    k = e.episode_key.split("/")
    if e.source == "robomind2":
        return k[0].replace("_", " ")
    if e.source == "bridge_v2" and len(k) > 1:
        return k[1].replace("_", " ")
    return "a tabletop manipulation task"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--gen", choices=sorted(GENS))
    ap.add_argument("--extract-first-frames", action="store_true",
                    help="only write first-frame PNGs (needs cv2/h5py; run with an env that has them)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--split", choices=["holdout", "train"], default="holdout")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or str(REPO / ("outputs/bench/realism_contrast" if args.split == "holdout"
                                       else "outputs/bench/realism_contrast_train"))

    entries, _ = load_pool(args.pool)
    cands = [e for e in entries if e.label == 1 and e.split == args.split]
    if args.split == "train":
        assert args.gen is None or GENS[args.gen]["kind"] != "wan", "no Wan-family fakes in training data"
    ff_dir = Path(args.out) / "first_frames"
    safe_of = {e.id: re.sub(r"[^A-Za-z0-9._-]+", "__", e.id) for e in cands}
    if args.extract_first_frames:
        from PIL import Image

        ff_dir.mkdir(parents=True, exist_ok=True)
        for e in cands:
            p = ff_dir / f"{safe_of[e.id]}.png"
            if not p.exists():
                Image.fromarray(np.ascontiguousarray(first_frame(e))).save(p)
        print("first frames:", len(cands), ff_dir)
        return

    import torch
    from diffusers.utils import export_to_video
    from PIL import Image

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA has no execution plan for these shapes on B200

    cands.sort(key=lambda e: unit_hash("contrast", e.id, salt=args.gen))
    # spread over sources: round-robin
    by_src: dict[str, list] = {}
    for e in cands:
        by_src.setdefault(e.source, []).append(e)
    chosen = []
    while len(chosen) < args.n and any(by_src.values()):
        for s in sorted(by_src):
            if by_src[s] and len(chosen) < args.n:
                chosen.append(by_src[s].pop(0))
    mine = chosen[args.shard::args.num_shards]
    cfg = GENS[args.gen]
    out_dir = Path(args.out) / args.gen
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = load_pipe(cfg)
    h, w = cfg.get("hw", (H, WID))
    man = out_dir / f"manifest.shard{args.shard}.jsonl"
    with man.open("a") as f:
        for i, e in enumerate(mine):
            safe = safe_of[e.id]
            mp4 = out_dir / f"{safe}.mp4"
            if mp4.exists():
                continue
            prompt = (f"Real camera footage of a robot performing {task_text(e)}. "
                      "The robot arm moves smoothly and manipulates the objects; natural lighting, photorealistic.")
            t0 = time.time()
            gen = torch.Generator("cuda").manual_seed(int(unit_hash("seed", e.id) * 2**31))
            image = crop_resize(Image.open(ff_dir / f"{safe}.png").convert("RGB"), h, w)
            kw = dict(image=image, prompt=prompt, negative_prompt=NEG, height=h, width=w, num_frames=cfg["frames"],
                      num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"], generator=gen)
            if cfg["kind"] == "ltx2":
                video = pipe(**kw, frame_rate=float(cfg["fps"]), output_type="np", return_dict=False)[0][0]
                video = [np.clip(f, 0, 1) for f in video]
            else:
                video = pipe(**kw).frames[0]
            export_to_video(video, str(mp4), fps=cfg["fps"])
            row = {"id": f"{args.gen}/{e.id}", "path": str(mp4), "generator": args.gen, "first_frame_from": e.id,
                   "source": e.source, "embodiment": e.embodiment, "prompt": prompt, "seconds": time.time() - t0}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(mine)}] {row['id']} {row['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
