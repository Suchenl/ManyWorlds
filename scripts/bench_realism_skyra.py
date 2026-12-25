#!/usr/bin/env python
"""Skyra-RL (CVPR'26, Qwen2.5-VL-7B) zero-shot on the robot contrast set, official prompt / 16 uniform frames at
short side 256 (= FORENSIC spec). Continuous p_fake = P(Fake) / (P(Fake) + P(Real)) at the <answer> token.
Fairness: Skyra's SFT data contains Wan2.1-1.3B and Wan2.2-TI2V-5B, so it is reference-only, not eligible.
Remote GPU only (vLLM, tp=1, one engine per GPU via --shard)."""

from __future__ import annotations
import os

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/Skyra/eval/inference_end2end"))

from bench_realism_released_detectors import OUT, items, read_video  # noqa: E402

MODEL = os.path.expandvars("${MANYWORLDS_MODELS}/JoeLeelyf/Skyra-RL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()
    import os

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from model_engine import SYSTEM_PROMPT

    root = str(REPO)
    rows = [r for r in items(f"{root}/configs/bench/realism_pool.json",
                             f"{root}/outputs/bench/realism_cache/pool.forensic_canon.jsonl",
                             [f"{root}/outputs/bench/realism_contrast/contrast_videos.forensic.canon.jsonl"])
            if r["split"] == "holdout"]
    k, n = args.shard
    rows = rows[k::n]
    proc = AutoProcessor.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", limit_mm_per_prompt={"image": 16, "video": 0}, max_model_len=16384,
              gpu_memory_utilization=0.8)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=20)
    tok = proc.tokenizer
    reqs = []
    for r in rows:
        v, fps = read_video(r["path"])
        idx = [int(round(i * (len(v) - 1) / 15)) for i in range(16)] if len(v) > 16 else list(range(len(v)))
        content = [{"type": "text", "text": "Here are the video frames and their corresponding timestamps:"}]
        for j in idx:
            content += [{"type": "text", "text": f"\n[T={j / fps:.2f}s] "}, {"type": "image"}]
        content.append({"type": "text", "text": "\n\nPlease analyze the video frames, determine if the video is real or fake, and provide your reasoning."})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": [Image.fromarray(v[j]) for j in idx]}})
    outs = llm.generate(reqs, sampling_params=sp)
    res = {}
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        text = c.text
        p = None
        # verdict token: first token after "<answer" whose text contains real/fake (BPE may merge ">Real")
        acc = ""
        for tid, lp in zip(c.token_ids, c.logprobs):
            cur = tok.decode([tid]).lower()
            if "<answer" in acc and ("real" in cur or "fake" in cur):
                cand = {}
                for lid, l in lp.items():
                    s = tok.decode([lid]).lower()
                    for k_ in ("fake", "real"):
                        if k_ in s:
                            cand[k_] = max(cand.get(k_, -1e9), l.logprob)
                floor = min(l.logprob for l in lp.values()) - 1.0  # class outside top-k: bounded below its logprob
                f, rl = math.exp(cand.get("fake", floor)), math.exp(cand.get("real", floor))
                p = f / (f + rl)
                break
            acc += cur
        ans = text.split("<answer>")[-1].split("</answer>")[0].strip().lower() if "<answer>" in text else ""
        if p is None:
            p = 1.0 if "fake" in ans else 0.0 if "real" in ans else 0.5
        res[r["id"]] = {"p_fake": p, "answer": ans, "n_tokens": len(c.token_ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"skyra.{k}of{n}.json").write_text(json.dumps(res))
    print("done", len(res), "mean_p_fake", float(np.mean([v["p_fake"] for v in res.values()])), flush=True)


if __name__ == "__main__":
    main()
