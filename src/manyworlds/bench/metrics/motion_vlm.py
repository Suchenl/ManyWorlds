"""Side-by-side VLM motion judge used by the gate v8 rescue outside the applicability boundary
(motion_check.boundary_reject; outputs/tmp/kp_redesign/BOUNDARY_REPORT.md).

LEFT = source frame, RIGHT = generated frame at the same relative time; 8 frames with denser early sampling.
p(Yes) from the first-token logprobs of a vLLM server named ``ubench-judge`` serving Qwen3.8-27B. The rescue
threshold (motion_check.VLM_RESCUE_THETA) was frozen with exactly this prompt, frame sampling and model.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

MODEL = "Qwen3.8-27B"
SERVED = "ubench-judge"
REV = "vlm-same-motion-2026-10-09"
FR = (0.02, 0.06, 0.12, 0.25, 0.4, 0.55, 0.75, 0.95)
SIDE = 448
INTRO = ("Each image shows one moment of a robot video, in time order (the first images are close together near the "
         "start). In every image the LEFT half is the original video and the RIGHT half is an edited version of it at "
         "the same moment; colours, lighting, textures and objects may differ on purpose. ")
SAME_MOTION = INTRO + ("Ignore those appearance changes and look only at the robot. In every image, is the robot "
                       "arm and gripper on the RIGHT at the same image position, size and pose as on the LEFT?")
SUFFIX = " Answer with a single word: Yes or No."


def videos(root: Path, run: str, unit: str) -> tuple[Path, Path]:
    gdir = Path(root) / "generations" / run / unit
    g = json.loads((gdir / "generation.json").read_text())
    s = json.loads((Path(root) / "sources" / g["source_id"] / "source.json").read_text())
    gen = gdir / "output_canonical.mp4"
    return Path(s["video_path"]), gen if gen.exists() else Path(g["output_path"])


def read(p: Path, fr=FR) -> list:
    c = cv2.VideoCapture(str(p))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in fr:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(round(f * (n - 1))))
        ok, x = c.read()
        out.append(x if ok else None)
    return out


def images(src: Path, gen: Path) -> list[str]:
    imgs = []
    for a, b in zip(read(src), read(gen)):
        if a is None or b is None:
            continue
        h = int(round(SIDE * a.shape[0] / a.shape[1]))
        a = cv2.resize(a, (SIDE, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (SIDE, h), interpolation=cv2.INTER_AREA)
        im = np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b])
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        imgs.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    return imgs


def p_yes(tops: dict) -> float | None:
    y = sum(math.exp(v) for k, v in tops.items() if k.strip().lower().startswith("yes"))
    n = sum(math.exp(v) for k, v in tops.items() if k.strip().lower().startswith("no"))
    return None if y + n == 0 else y / (y + n)


def ask(sess, url: str, imgs: list[str], q: str = SAME_MOTION, tries: int = 3) -> float | None:
    """p(Yes); None when every try fails (the caller leaves the unit pending)."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs] + [{"type": "text", "text": q + SUFFIX}]
    body = {"model": SERVED, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
            "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(tries):
        try:
            r = sess.post(f"{url}/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            first = r.json()["choices"][0]["logprobs"]["content"][0]
            tops = {t["token"]: t["logprob"] for t in first.get("top_logprobs", [])}
            tops.setdefault(first["token"], first["logprob"])
            return p_yes(tops)
        except Exception:  # noqa: BLE001
            continue
    return None
