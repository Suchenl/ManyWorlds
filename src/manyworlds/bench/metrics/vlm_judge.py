"""Qwen3.8-27B judge over an OpenAI-compatible vLLM endpoint: Q_fid yes-probabilities and the RBench-style
failure-mode checklist. Temperature 0, thinking disabled, one answer token, p_yes read from its top logprobs.

Serve on a remote GPU (never on the dev host), e.g.

    tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'CUDA_VISIBLE_DEVICES=<free gpu> \
      vllm serve \
      ${MANYWORLDS_MODELS}/Qwen/Qwen3.8-27B \
      --served-model-name ubench-judge --host 0.0.0.0 --port 18300 --max-model-len 32768 \
      --limit-mm-per-prompt "{\"image\": 16}" --max-logprobs 20'

and point ``UBENCH_VLM_URL`` (default model name ``ubench-judge``) at ``http://<node ip>:18300/v1``.
"""

from __future__ import annotations

import base64
import os

import numpy as np

from . import VLM_FLOATING_PENETRATION, VLM_ROBOT_DISTORTION
from .transformation import p_yes_from_top_logprobs, sample_indices

NUM_FRAMES = 8
ANSWER_SUFFIX = " Answer with a single word: Yes or No."

FAILURE_QUESTIONS = {
    VLM_FLOATING_PENETRATION: (
        "These are frames sampled in order from one robot video. Does any object or robot part float "
        "unsupported in the air, or pass through another solid object (penetration) in any frame?"
    ),
    VLM_ROBOT_DISTORTION: (
        "These are frames sampled in order from one robot video. Is the robot's structure distorted in any "
        "frame, e.g. bent or melted links, missing or duplicated parts, or a deformed gripper?"
    ),
}
FIDELITY_PREFIX = "These are frames sampled in order from one robot video. "
# object family / strong, report only
OBJECT_IDENTITY_QUESTION = "Does the object the robot is handling appear, disappear or change identity during the video?"


def encode_jpeg(frame: np.ndarray, max_side: int = 640, quality: int = 90) -> str:
    import cv2

    h, w = frame.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def build_messages(frames: np.ndarray, question: str) -> list[dict]:
    content = [{"type": "image_url", "image_url": {"url": encode_jpeg(f)}} for f in frames]
    content.append({"type": "text", "text": question.strip() + ANSWER_SUFFIX})
    return [{"role": "user", "content": content}]


class VLMJudge:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 300.0,
                 num_frames: int = NUM_FRAMES):
        self.base_url = (base_url or os.environ.get("UBENCH_VLM_URL", "http://127.0.0.1:18300/v1")).rstrip("/")
        self.model = model or os.environ.get("UBENCH_VLM_MODEL", "ubench-judge")
        self.timeout = timeout
        self.num_frames = num_frames
        import requests

        # Endpoints are cluster-internal; the dev host's HTTP proxy returns 502/504 for them.
        self.session = requests.Session()
        self.session.trust_env = False

    def p_yes(self, frames: np.ndarray, question: str) -> float | None:
        """frames: (T, H, W, 3) uint8 RGB video; ``num_frames`` evenly spaced frames are sent."""
        sel = frames[sample_indices(len(frames), self.num_frames)]
        body = {
            "model": self.model,
            "messages": build_messages(sel, question),
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        first = r.json()["choices"][0]["logprobs"]["content"][0]
        tops = {t["token"]: t["logprob"] for t in first.get("top_logprobs", [])}
        tops.setdefault(first["token"], first["logprob"])
        return p_yes_from_top_logprobs(tops)

    def fidelity(self, gen_frames: np.ndarray, src_frames: np.ndarray, question: str) -> tuple[float | None, float | None]:
        q = FIDELITY_PREFIX + question
        return self.p_yes(gen_frames, q), self.p_yes(src_frames, q)

    def failure_flags(self, frames: np.ndarray, threshold: float = 0.5) -> tuple[dict[str, int | None], dict[str, float | None]]:
        probs = {k: self.p_yes(frames, q) for k, q in FAILURE_QUESTIONS.items()}
        flags = {k: (None if p is None else int(p > threshold)) for k, p in probs.items()}
        return flags, probs
