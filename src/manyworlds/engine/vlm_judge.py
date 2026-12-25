"""Frozen VLM judge for target fidelity and hard validity failures.

The judge sees a source strip, a generated strip and the requested visual
change. It is never told which conditioning route or backbone produced the
video. The rubric and tag taxonomy are fixed before any output is inspected.
"""
from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from dataclasses import dataclass

import numpy as np
from PIL import Image

JUDGED_TAGS = (
    "robot_identity_drift",
    "articulation_drift",
    "extra_robot_part",
    "missing_robot_part",
    "task_geometry_changed",
    "object_spawn_or_teleport",
    "camera_changed",
    "target_not_realized",
    "gross_visual_artifact",
)
HARD_TAGS = tuple(t for t in JUDGED_TAGS if t != "target_not_realized")

RUBRIC = """You are auditing a robot-video augmentation.
Image A is a strip of frames (left to right = time) from the ORIGINAL robot video. In it the robot
performs this task: "{task}".
Image B is the same number of frames from a GENERATED video that should show the same robot
performing the same task with the same motion from the same camera, with only this visual change applied:
"{target}"

First identify in A the task-relevant fixtures and objects the robot interacts with or must reach
(for example the cabinet, door, handle, sink, counter or the object being moved). Then check B.

Answer strictly in JSON with keys:
"task_objects_in_A": short list of the task-relevant fixtures/objects you identified in A,
"task_geometry_preserved": integer 0-10, whether those same fixtures/objects are present in B at the same
  image positions with compatible shape and size, so the robot is still doing the same task
  (0 = missing or replaced by an unrelated scene, 10 = all present and in place),
"target_fidelity": integer 0-10, how completely and faithfully B realizes the requested visual change
  (0 = not at all, 10 = fully and convincingly),
{tag_lines}
"notes": one short sentence.
Judge only what is visible. Do not reward changes that were not requested."""

TASK_GEOMETRY_MIN = 6

TAG_HELP = {
    "robot_identity_drift": "robot becomes a different robot model/embodiment",
    "articulation_drift": "arm pose/joint configuration clearly differs from A at the same time step",
    "extra_robot_part": "an additional arm, gripper or robot appears",
    "missing_robot_part": "part of the robot vanishes or is truncated unnaturally",
    "task_geometry_changed": "task objects/fixtures the robot interacts with are moved, removed or replaced",
    "object_spawn_or_teleport": "objects appear, vanish or jump between frames",
    "camera_changed": "camera viewpoint differs noticeably from A",
    "target_not_realized": "the requested visual change is absent",
    "gross_visual_artifact": "severe blur, melting, flicker or corruption",
}


@dataclass
class JudgeConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "unirobo-qwen"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: int = 300


def strip(frames: list[np.ndarray], height: int = 256) -> Image.Image:
    ims = [Image.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB") for f in frames]
    ims = [im.resize((round(im.width * height / im.height), height), Image.Resampling.BILINEAR) for im in ims]
    out = Image.new("RGB", (sum(i.width for i in ims), height))
    x = 0
    for im in ims:
        out.paste(im, (x, 0))
        x += im.width
    return out


def _data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def rubric(target: str, task: str = "") -> str:
    lines = ",\n".join(f'"{t}": true/false ({TAG_HELP[t]})' for t in JUDGED_TAGS)
    return RUBRIC.format(target=target, task=task or "a manipulation task", tag_lines=lines)


def judged_tags(parsed: dict) -> list[str]:
    tags = [t for t in JUDGED_TAGS if parsed.get(t) is True]
    tgp = parsed.get("task_geometry_preserved")
    if isinstance(tgp, (int, float)) and tgp < TASK_GEOMETRY_MIN and "task_geometry_changed" not in tags:
        tags.append("task_geometry_changed")
    return tags


def judge(source: Image.Image, generated: Image.Image, target: str, cfg: JudgeConfig, task: str = "") -> dict:
    body = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Image A (original):"},
                {"type": "image_url", "image_url": {"url": _data_url(source)}},
                {"type": "text", "text": "Image B (generated):"},
                {"type": "image_url", "image_url": {"url": _data_url(generated)}},
                {"type": "text", "text": rubric(target, task)},
            ],
        }],
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        cfg.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=cfg.timeout) as r:
        resp = json.loads(r.read().decode())
    text = resp["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    parsed = json.loads(m.group(0)) if m else {}
    return {"raw": text, "parsed": parsed, "model": resp.get("model"), "usage": resp.get("usage")}
