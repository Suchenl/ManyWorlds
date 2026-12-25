#!/usr/bin/env python
"""Reference images for the source-video + reference-image track (W9; also the Q_ref target).

One content-neutral image per request, shared by every model and every source of that request:
scene = empty backdrop in the target style, lighting = empty neutral surface under the target light,
material / robot appearance = material swatch, clutter = the props alone on white. No robot, no pose,
no task objects. Text-to-image with Qwen-Image-2512 (DiffSynth, helios env) on a remote GPU.

    python scripts/bench_w9_refimages.py --seeds 0,1,2,3        # candidates -> <out>/candidates/
    python scripts/bench_w9_refimages.py --select               # <out>/<request_id>.png + manifest.json

Selection rule (fixed before looking): seed 0 unless its candidate fails QC (robot / person / text in the
image, or the requested content missing); then the lowest passing seed. Overrides go in SELECT_OVERRIDES
with the reason, and are recorded in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

OUT = REPO / "outputs" / "bench" / "refimages" / "v1"
MODEL = Path(os.path.expandvars("${MANYWORLDS_MODELS}/Qwen/Qwen-Image-2512"))
STEPS, CFG, SIZE = 50, 4.0, (1328, 1328)
STYLE = " Photorealistic real-world photograph, natural camera sensor noise, sharp focus."
NEGATIVE = ("robot, robotic arm, machine arm, gripper, person, people, hand, face, text, letters, watermark, logo, "
            "cartoon, illustration, painting, CGI, 3D render, video game, blurry, low quality, distorted")

PROMPTS = {
    "scene_mild": "An empty interior wall painted in deep forest-green matte paint, seen straight on, filling the "
                  "whole frame, even soft indoor light, no furniture and no objects.",
    "scene_moderate": "The background of a rustic farmhouse room: an exposed red-brick wall with warm wooden "
                      "shelving mounted on it, sparsely decorated, seen straight on, no table in front, no people.",
    "scene_strong": "The interior of an industrial workshop: bare concrete walls, steel shelving with hand tools, "
                    "and a large factory hall in the background, seen straight on from standing height, empty "
                    "floor in front, no people.",
    "lighting_mild": "An empty plain light-grey matte tabletop in front of a plain light-grey wall, lit by warm, "
                     "soft late-afternoon indoor light with a gentle orange tint, natural brightness.",
    "lighting_moderate": "An empty plain light-grey matte tabletop in front of a plain light-grey wall, lit by "
                         "strong low-angle golden sunlight coming through a window from the left side, casting "
                         "long, sharp window-frame shadows across the tabletop.",
    "lighting_strong": "An empty plain light-grey matte tabletop in a dark room at night, lit only by a single "
                       "cool-blue lamp from directly above, dark surroundings, the tabletop still clearly visible.",
    "material_mild": "A flat material swatch of light oak wood grain, top-down view, the texture fills the entire "
                     "frame, evenly lit.",
    "material_moderate": "A flat material swatch split vertically in two halves: the left half is polished black "
                         "granite, the right half is brushed stainless steel; top-down view, the materials fill the "
                         "entire frame, evenly lit.",
    "material_strong": "A flat material swatch split vertically in two halves: the left half is black-and-white "
                       "checkered floor tiles, the right half is a glossy red lacquer panel; top-down view, the "
                       "materials fill the entire frame, evenly lit.",
    "clutter_mild": "One small potted succulent in a terracotta pot, standing alone on a plain white background, "
                    "studio product photo.",
    "clutter_moderate": "Three everyday items standing side by side on a plain white background: a potted plant, a "
                        "paper-towel roll and a glass bottle; studio product photo.",
    "clutter_strong": "Many everyday household items grouped on a plain white background: a fruit bowl with fruit, a "
                      "stack of books, several glass jars, kitchen utensils and a kettle; studio product photo.",
    "robot_appearance_mild": "A material sample: a curved metal panel painted in matte olive green, industrial "
                             "painted-metal finish, on a plain neutral grey background, studio lighting.",
    "robot_appearance_moderate": "A material sample: a curved metal panel with a glossy cherry-red car-paint finish "
                                 "lying next to a piece of dark black rubber, on a plain neutral grey background, "
                                 "studio lighting.",
    "robot_appearance_strong": "A material sample: a hand-carved piece of warm-brown polished wood next to a "
                               "polished brass ring, on a plain neutral grey background, studio lighting.",
}
KIND = {"scene": "empty_scene_style", "lighting": "empty_neutral_scene_under_target_light", "material": "material_swatch",
        "clutter": "props_only_on_white", "robot_appearance": "material_swatch"}
SELECT_OVERRIDES: dict[str, tuple[int, str]] = {}


def generate(seeds: list[int], out: Path, ids: list[str]) -> None:
    import torch
    from diffsynth.core.loader.config import ModelConfig
    from diffsynth.pipelines.qwen_image import QwenImagePipeline

    def mc(pattern: str) -> ModelConfig:
        files = sorted(str(p) for p in MODEL.glob(pattern))
        return ModelConfig(path=files if len(files) > 1 else files[0], skip_download=True)

    pipe = QwenImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[mc("transformer/diffusion_pytorch_model*.safetensors"), mc("text_encoder/model*.safetensors"),
                       mc("vae/diffusion_pytorch_model.safetensors")],
        tokenizer_config=ModelConfig(path=str(MODEL / "tokenizer"), skip_download=True))
    cand = out / "candidates"
    cand.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        for seed in seeds:
            p = cand / f"{rid}__seed{seed}.png"
            if p.exists():
                continue
            t0 = time.time()
            img = pipe(PROMPTS[rid] + STYLE, negative_prompt=NEGATIVE, cfg_scale=CFG, seed=seed,
                       num_inference_steps=STEPS, height=SIZE[1], width=SIZE[0])
            tmp = p.with_name(p.stem + ".partial.png")
            img.save(tmp)
            tmp.replace(p)
            print(json.dumps({"ok": p.name, "s": round(time.time() - t0, 1)}), flush=True)


def select(out: Path, publish: bool = False) -> None:
    reqs = {r["request_id"]: r for r in json.loads((REPO / "configs" / "bench" / "requests_v1.json").read_text())["requests"]}
    rows = {}
    for rid, prompt in PROMPTS.items():
        seed, why = SELECT_OVERRIDES.get(rid, (0, "default seed 0 (passed QC)"))
        src = out / "candidates" / f"{rid}__seed{seed}.png"
        dst = out / f"{rid}.png"
        shutil.copyfile(src, dst)
        fam = reqs[rid]["family"]
        rows[rid] = {"request_id": rid, "family": fam, "strength": reqs[rid]["strength"], "path": str(dst.resolve()),
                     "sha1": hashlib.sha1(dst.read_bytes()).hexdigest(), "kind": KIND[fam],
                     "prompt": prompt + STYLE, "negative_prompt": NEGATIVE, "seed": seed, "selection": why,
                     "model": "Qwen/Qwen-Image-2512 (local MODEL_Weights/_public_models/Qwen/Qwen-Image-2512), DiffSynth "
                              "QwenImagePipeline bf16", "steps": STEPS, "cfg_scale": CFG, "size": list(SIZE),
                     "edit_text": reqs[rid]["text"].split(" The result must")[0]}
    (out / "manifest.json").write_text(json.dumps({
        "version": "refimages_v1", "rule": "one content-neutral reference per request, shared by all models and all "
        "sources; no robot, no robot pose, no task objects", "selection_rule": __doc__.split("Selection rule")[1].strip(),
        "requests": rows}, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(rows)} references -> {out}")
    if publish:
        from manyworlds.bench.w9_inputs import REFERENCES, atomic_write_text

        REFERENCES.mkdir(parents=True, exist_ok=True)
        for rid, row in rows.items():
            dst = REFERENCES / f"{rid}.png"
            tmp = REFERENCES / f".{rid}.png.{os.getpid()}.tmp"
            shutil.copyfile(row["path"], tmp)
            tmp.replace(dst)
            atomic_write_text(REFERENCES / f"{rid}.json", json.dumps({
                "paths": [f"{rid}.png"], "provenance": "w9_reference_v1", "kind": row["kind"], "model": row["model"],
                "seed": row["seed"], "prompt": row["prompt"], "sha1": row["sha1"],
                "manifest": str((out / "manifest.json").resolve())}, indent=2) + "\n")
        print(f"published {len(rows)} references -> {REFERENCES}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--ids", default="")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--publish", action="store_true", help="with --select: copy to outputs/bench/references/ + markers")
    args = ap.parse_args()
    out = Path(args.out)
    if args.select:
        select(out, args.publish)
        return 0
    ids = args.ids.split(",") if args.ids else list(PROMPTS)
    generate([int(s) for s in args.seeds.split(",")], out, ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
