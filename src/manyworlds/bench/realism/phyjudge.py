"""PhyJudge-9B (PhyGround, arXiv 2605.10806) client: Qwen3.5-9B + LoRA served by vLLM (OpenAI API).

Follows the official PhyGround path (evals/vlm_eval.py + scripts/serve_judge.sh): the LoRA is served
under the name "phyjudge", prompts come from PhyGround's own PromptConfig (training prompts, which the
adapter was fine-tuned on), physical-law criteria from evals/physics_criteria.CRITERIA, parsing from
evals/vlm_common.parse_single_general_score. Video goes in as one mp4 data URL, downscaled to 360p.
Deviations, both for reproducibility: 4 fps (official default leaves fps native) and greedy decoding
(the model card's infer.py is greedy; vlm_eval samples at temperature 1.0).
Keys written: phyjudge_persistence, phyjudge_PTV, phyjudge_<law> for solid-body laws, phyjudge_solid_mean.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PHYGROUND = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/PhyGround"))
GENERAL_AXES = ("persistence", "PTV")
SOLID_LAWS = ("gravity", "inertia", "momentum", "impenetrability", "collision", "material")
DEFAULT_PORT = 29673


def _phyground():
    if str(PHYGROUND) not in sys.path:
        sys.path.insert(0, str(PHYGROUND))
    from evals.physics_criteria import CRITERIA
    from evals.prompts import PromptConfig
    from evals.vlm_common import parse_single_general_score

    return PromptConfig, CRITERIA, parse_single_general_score


def video_data_url(path: str | Path, fps: int = 4, max_height: int = 360) -> str:
    from .preprocess import ffmpeg_exe

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out = tmp.name
    try:
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-nostdin", "-i", str(path),
                        "-vf", f"fps={fps},scale=-2:{max_height}", "-an", "-c:v", "libx264", "-preset", "fast",
                        "-crf", "28", "-pix_fmt", "yuv420p", out], check=True, capture_output=True)
        return "data:video/mp4;base64," + base64.b64encode(Path(out).read_bytes()).decode()
    finally:
        os.unlink(out)


class PhyJudge:
    def __init__(self, api_base: str = f"http://127.0.0.1:{DEFAULT_PORT}/v1", model: str = "phyjudge",
                 prompt_config: str = "subq+human.yaml", fps: int = 4, max_tokens: int = 64, retries: int = 3):
        from openai import OpenAI

        PromptConfig, self.criteria, self.parse = _phyground()
        self.cfg = PromptConfig.load(prompt_config)
        self.client = OpenAI(base_url=api_base, api_key="dummy", timeout=300)
        self.model, self.fps, self.max_tokens, self.retries = model, fps, max_tokens, retries

    def _ask(self, url: str, text: str, key: str) -> tuple[int | None, str]:
        raw = ""
        for _ in range(self.retries):
            r = self.client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens, temperature=0.0,
                messages=[{"role": "system", "content": self.cfg.system_prompt},
                          {"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}},
                                                       {"type": "text", "text": text}]}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            raw = r.choices[0].message.content or ""
            score, _ = self.parse(raw, key)
            if score is not None:
                return int(score), raw
        return None, raw

    def score(self, video_path: str | Path, caption: str, laws: tuple[str, ...] = SOLID_LAWS) -> dict:
        url = video_data_url(video_path, fps=self.fps)
        jobs = [(k, self.cfg.build_training_prompt(caption, k)) for k in GENERAL_AXES]
        jobs += [(law, self.cfg.build_physical_prompt(caption, law, self.criteria[law])) for law in laws]
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            res = list(ex.map(lambda kv: (kv[0], *self._ask(url, kv[1], kv[0])), jobs))
        return _collect(res, laws, caption)


def _collect(res, laws, caption) -> dict:
    metrics = {f"phyjudge_{k}": (None if s is None else float(s)) for k, s, _ in res}
    solid = [metrics[f"phyjudge_{law}"] for law in laws if metrics.get(f"phyjudge_{law}") is not None]
    metrics["phyjudge_solid_mean"] = float(sum(solid) / len(solid)) if solid else None
    return {"metrics": metrics, "raw": {k: r for k, _, r in res}, "caption": caption}


def sample_frames(path: str | Path, fps: int = 4, max_height: int = 360):
    import numpy as np
    from PIL import Image

    from .preprocess import ffmpeg_exe

    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        w0, h0 = s.codec_context.width, s.codec_context.height
    h = min(max_height, h0) // 2 * 2
    w = int(round(w0 * h / h0 / 2)) * 2
    raw = subprocess.run([ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path), "-vf",
                          f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return [Image.fromarray(f) for f in arr]


class PhyJudgeHF:
    """Same prompts/parsing as PhyJudge, but runs the adapter in-process like the model card's infer.py
    (transformers + PEFT, greedy). Used because vLLM 0.16 cannot load LoRA on Qwen3.5's fused GDN
    projections (in_proj_qkvz size mismatch); PEFT also keeps the visual-merger LoRA vLLM would drop.
    Thinking is off by default: with the template default the base model starts free-form reasoning and
    most answers miss the JSON within 64 tokens."""

    def __init__(self, base: str | Path, adapter: str | Path, prompt_config: str = "subq+human.yaml",
                 fps: int = 4, max_pixels: int = 360 * 640, max_new_tokens: int = 64,
                 enable_thinking: bool | None = False, device: str = "cuda"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        PromptConfig, self.criteria, self.parse = _phyground()
        self.cfg = PromptConfig.load(prompt_config)
        self.processor = AutoProcessor.from_pretrained(str(base))
        model = AutoModelForImageTextToText.from_pretrained(str(base), dtype=torch.bfloat16, device_map=device)
        self.model = PeftModel.from_pretrained(model, str(adapter)).eval()
        self.fps, self.max_pixels, self.max_new_tokens = fps, max_pixels, max_new_tokens
        self.enable_thinking = enable_thinking

    def _ask(self, frames, text: str, key: str) -> tuple[int | None, str]:
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "system", "content": self.cfg.system_prompt},
                    {"role": "user", "content": [
                        {"type": "video", "video": frames, "sample_fps": self.fps, "max_pixels": self.max_pixels},
                        {"type": "text", "text": text}]}]
        kw = {} if self.enable_thinking is None else {"enable_thinking": self.enable_thinking}
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        _, videos, vkw = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True,
                                             return_video_metadata=True)
        videos, metas = zip(*videos)
        inputs = self.processor(text=[prompt], videos=list(videos), video_metadata=list(metas),
                                return_tensors="pt", **vkw).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        raw = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        score, _ = self.parse(raw, key)
        return (None if score is None else int(score)), raw

    def score(self, video_path: str | Path, caption: str, laws: tuple[str, ...] = SOLID_LAWS) -> dict:
        frames = sample_frames(video_path, fps=self.fps)
        jobs = [(k, self.cfg.build_training_prompt(caption, k)) for k in GENERAL_AXES]
        jobs += [(law, self.cfg.build_physical_prompt(caption, law, self.criteria[law])) for law in laws]
        return _collect([(k, *self._ask(frames, t, k)) for k, t in jobs], laws, caption)
