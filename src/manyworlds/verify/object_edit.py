"""Object-edit VLM judge: is the requested object edit visible and applied to the right object?

K side-by-side images (LEFT = source frame, RIGHT = generated frame at the same moment) go to Qwen3-VL-32B on an
OpenAI-compatible endpoint; ``p_edit`` is p(Yes) from the first-token logprobs. Calibrated on the bench object pilot
(36 eye-labelled units; gate_rule_v4: ``p_edit >= 0.93``); the prompt below must not change without recalibrating.
"""

from __future__ import annotations

import base64
import math
import re
import threading
from pathlib import Path

import cv2
import numpy as np
import requests

K = 6
SIDE = 448
INTRO = ("Each image shows one moment of a robot video, in time order. In every image the LEFT half is the original "
         "video and the RIGHT half is an edited version of it at the same moment. ")
EDIT_Q = INTRO + ("The requested edit was: \"{edit}\" Comparing RIGHT with LEFT, is this edit clearly visible "
                  "in the RIGHT half and applied to the right thing?")
SUFFIX = " Answer with a single word: Yes or No."


def edit_text(prompt: str, fallback: str = "") -> str:
    """The edit description inside a compiled generator prompt (text before the shared realism clause)."""
    m = re.search(r"requested visual variation is: (.*?) The result must", prompt or "", re.S)
    return (m.group(1).strip() if m else re.split(r" The result must", fallback)[0].strip()).replace('"', "'")


def _read(p: Path, fracs) -> list:
    c = cv2.VideoCapture(str(p))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in fracs:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(round(f * (n - 1))))
        ok, x = c.read()
        out.append(x if ok else None)
    return out


def pair_images(src_mp4: Path, gen_mp4: Path) -> list[str]:
    fr = np.linspace(0.04, 0.96, K)
    imgs = []
    for a, b in zip(_read(src_mp4, fr), _read(gen_mp4, fr)):
        if a is None or b is None:
            continue
        h = int(round(SIDE * a.shape[0] / a.shape[1]))
        a = cv2.resize(a, (SIDE, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (SIDE, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b]),
                               [cv2.IMWRITE_JPEG_QUALITY, 88])
        imgs.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    return imgs


def _p_yes(tops: dict) -> float | None:
    y = sum(math.exp(v) for k, v in tops.items() if k.strip().lower().startswith("yes"))
    n = sum(math.exp(v) for k, v in tops.items() if k.strip().lower().startswith("no"))
    return None if y + n == 0 else y / (y + n)


class Judge:
    """Round-robin client over vLLM endpoints serving Qwen3-VL-32B as ``ubench-judge`` (no thinking kwargs)."""

    def __init__(self, urls: list[str], model: str = "ubench-judge"):
        self.urls, self.model, self.i, self.lock = urls, model, 0, threading.Lock()
        self.s = requests.Session()
        self.s.trust_env = False

    def ask(self, imgs: list[str], question: str) -> float | None:
        with self.lock:
            url = self.urls[self.i % len(self.urls)]
            self.i += 1
        content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs]
        content.append({"type": "text", "text": question + SUFFIX})
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
                "max_tokens": 1, "logprobs": True, "top_logprobs": 20}
        err = None
        for _ in range(3):
            try:
                r = self.s.post(f"{url}/chat/completions", json=body, timeout=600)
                r.raise_for_status()
                first = r.json()["choices"][0]["logprobs"]["content"][0]
                tops = {t["token"]: t["logprob"] for t in first.get("top_logprobs", [])}
                tops.setdefault(first["token"], first["logprob"])
                return _p_yes(tops)
            except Exception as e:  # noqa: BLE001 - retried, then reported as missing
                err = e
        raise RuntimeError(f"{url}: {err}")

    def p_edit(self, src_mp4: Path, gen_mp4: Path, edit: str) -> float | None:
        imgs = pair_images(src_mp4, gen_mp4)
        return self.ask(imgs, EDIT_Q.format(edit=edit)) if imgs else None
