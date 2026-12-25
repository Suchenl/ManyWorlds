#!/usr/bin/env python
"""VideoVeritas (ICML'26, Qwen3-VL-8B) zero-shot on the robot contrast set: official system / user prompt, video input
at 3 fps (FORENSIC 256 px, <=4 s). Greedy decoding; p_fake from the verdict token's logprobs (see bench_realism_skyra).
Training data: GenBuster-200K (CogVideoX / EasyAnimate / HunyuanVideo / LTX) + TalkingheadBench + perception pretext
data; no Wan in the documented detection data. Remote GPU only."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from bench_realism_released_detectors import OUT, items, read_video  # noqa: E402

MODEL = os.path.expandvars("${MANYWORLDS_MODELS}/EricTanh/VideoVeritas")
SYSTEM = ("You are an expert video analyst.\nPlease think about the question as if you were a human pondering deeply. "
          "It\u2019s encouraged to include self-reflection or verification in the reasoning process. Finally, give a "
          "final verdict within <answer> </answer> tags.")
USER = "Is this video real or fake?"


def verdict_p(c, tok) -> float | None:
    acc = ""
    for tid, lp in zip(c.token_ids, c.logprobs):
        cur = tok.decode([tid]).lower()
        if "<answer" in acc and ("real" in cur or "fake" in cur):
            cand = {}
            for lid, l in lp.items():
                s = tok.decode([lid]).lower()
                for k in ("fake", "real"):
                    if k in s:
                        cand[k] = max(cand.get(k, -1e9), l.logprob)
            floor = min(l.logprob for l in lp.values()) - 1.0
            f, r = math.exp(cand.get("fake", floor)), math.exp(cand.get("real", floor))
            return f / (f + r)
        acc += cur
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.8)
    args = ap.parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    root = str(REPO)
    rows = [r for r in items(f"{root}/configs/bench/realism_pool.json",
                             f"{root}/outputs/bench/realism_cache/pool.forensic_canon.jsonl",
                             [f"{root}/outputs/bench/realism_contrast/contrast_videos.forensic.canon.jsonl"])
            if r["split"] == "holdout"]
    k, n = args.shard
    rows = rows[k::n][: args.limit or None]
    proc = AutoProcessor.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", limit_mm_per_prompt={"image": 0, "video": 1}, max_model_len=16384,
              gpu_memory_utilization=args.gpu_mem)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=20)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": USER}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    reqs = []
    for r in rows:
        v, fps = read_video(r["path"])
        idx = np.arange(0, len(v), fps / 3).round().astype(int)
        idx = idx[idx < len(v)]
        if len(idx) % 2:  # Qwen3-VL temporal patch = 2 frames
            idx = np.append(idx, idx[-1])
        meta = {"fps": 3.0, "duration": len(idx) / 3.0, "total_num_frames": len(idx), "frames_indices": list(range(len(idx))),
                "video_backend": "opencv", "do_sample_frames": False}
        reqs.append({"prompt": prompt, "multi_modal_data": {"video": [(v[idx], meta)]},
                     "mm_processor_kwargs": {"do_sample_frames": False}})
    outs = llm.generate(reqs, sampling_params=sp)
    tok = proc.tokenizer
    res = {}
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        ans = c.text.split("<answer>")[-1].split("</answer>")[0].strip().lower() if "<answer>" in c.text else ""
        p = verdict_p(c, tok)
        if p is None:
            p = 1.0 if "fake" in ans else 0.0 if "real" in ans else 0.5
        res[r["id"]] = {"p_fake": p, "answer": ans, "n_tokens": len(c.token_ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f".{k}of{n}" + (f".limit{args.limit}" if args.limit else "")
    (OUT / f"videoveritas{tag}.json").write_text(json.dumps(res))
    print("done", len(res), "mean_p_fake", float(np.mean([v["p_fake"] for v in res.values()])), flush=True)
    if args.limit:
        print(outs[0].outputs[0].text[-600:])


if __name__ == "__main__":
    main()
