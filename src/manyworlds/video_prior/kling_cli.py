"""Thin adapter over the official Kling CLI (`@klingai/cli-cn`).

The CLI is an MCP client; every generation call spends account credits. Only
`motion_control` accepts a video input, so both paired routes use it with the
same subject keyframe and prompt and differ only in the motion video.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

SKILL_FLAGS = ("--skill-name", "kling-cli", "--skill-version", "0.2.0")
NODE_BIN = Path.home() / ".nvm/versions/node/v22.22.0/bin"
# The dev container's home is reset on restart; CLI and OAuth credentials live on shared storage.
KLING_CLI_BIN = Path(os.environ.get("KLING_CLI_BIN", os.path.expandvars("${MANYWORLDS_TOOLS}/kling-cli/bin")))
KLING_HOME = os.environ.get("KLING_HOME", os.path.expandvars("${MANYWORLDS_TOOLS}/kling-home"))


class KlingError(RuntimeError):
    pass


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{KLING_CLI_BIN}:{NODE_BIN}:{env.get('PATH', '')}"
    env["KLING_HOME"] = KLING_HOME
    env["NODE_USE_ENV_PROXY"] = "1"
    env["NODE_NO_WARNINGS"] = "1"
    env["KLING_NONINTERACTIVE"] = "1"
    return env


def _last_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise KlingError(f"no JSON in CLI output: {text[-2000:]}")
    return json.loads(text[start:])


RATE_LIMIT_MARKERS = ("too many requests", "slow down", "429")
NETWORK_MARKERS = ("fetch failed", "econnreset", "etimedout", "socket hang up", "connect timeout")
SUBMIT_COMMANDS = {"text_to_image", "image_to_image", "text_to_video", "image_to_video", "motion_control"}


def kling(*args: str, timeout: int = 900, retries: int = 12) -> dict[str, Any]:
    """Run one CLI command with exponential backoff.

    Rate-limit rejections happen before any task is created and are always
    retried. Network errors are retried only for non-submitting commands: a
    dropped connection after an accepted submission would otherwise pay twice.
    """
    markers = RATE_LIMIT_MARKERS + (() if args and args[0] in SUBMIT_COMMANDS else NETWORK_MARKERS)
    for attempt in range(retries):
        try:
            return _kling_once(*args, timeout=timeout)
        except KlingError as exc:
            if attempt == retries - 1 or not any(m in str(exc).lower() for m in markers):
                raise
            time.sleep(min(300, 10 * 2 ** attempt))
    raise AssertionError("unreachable")


def _kling_once(*args: str, timeout: int) -> dict[str, Any]:
    exe = shutil.which("kling", path=_env()["PATH"])
    if not exe:
        raise KlingError("kling CLI not installed")
    proc = subprocess.run(
        [exe, *args, *SKILL_FLAGS],
        env=_env(),
        text=True,
        capture_output=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    try:
        payload = _last_json(proc.stdout or out)
    except (KlingError, json.JSONDecodeError) as exc:
        raise KlingError(f"rc={proc.returncode} {out[-3000:]}") from exc
    if proc.returncode != 0 or payload.get("ok") is False:
        raise KlingError(f"rc={proc.returncode} {json.dumps(payload, ensure_ascii=False)[:3000]}")
    return payload


def _body(payload: dict[str, Any]) -> dict[str, Any]:
    body = payload.get("body", payload)
    return body if isinstance(body, dict) else {}


def _generation_id(body: dict[str, Any]) -> str | None:
    for key in ("generationId", "generation_id"):
        if body.get(key):
            return str(body[key])
    for task in body.get("tasks", []) or []:
        if isinstance(task, dict) and task.get("generationId"):
            return str(task["generationId"])
    return None


def _works(body: dict[str, Any]) -> list[dict[str, Any]]:
    if body.get("works"):
        return list(body["works"])
    works: list[dict[str, Any]] = []
    for task in body.get("tasks", []) or []:
        if isinstance(task, dict):
            works.extend(task.get("works") or [])
    return works


def _status(body: dict[str, Any]) -> str:
    if body.get("status"):
        return str(body["status"]).lower()
    for task in body.get("tasks", []) or []:
        if isinstance(task, dict) and task.get("status"):
            return str(task["status"]).lower()
    return ""


def submit_and_wait(
    command: str, *args: str, max_wait_sec: int = 3600, record: Path | None = None
) -> dict[str, Any]:
    """Submit once and poll. With `record`, the generationId is persisted right
    after submission and a later call resumes that task instead of paying again."""
    if record is not None and record.exists():
        submitted = json.loads(record.read_text())
    else:
        submitted = _body(kling(command, *args, "--poll", "0", "-q"))
        if record is not None and _generation_id(submitted):
            record.write_text(json.dumps(submitted, ensure_ascii=False) + "\n")
    gid = _generation_id(submitted)
    if not gid:
        raise KlingError(f"{command}: no generationId in {json.dumps(submitted)[:2000]}")
    t0 = time.time()
    last: dict[str, Any] = {}
    while time.time() - t0 < max_wait_sec:
        time.sleep(15)
        try:
            last = _body(kling("query_tasks", gid, "-q", timeout=120))
        except KlingError:
            continue
        status = _status(last)
        works = _works(last)
        if works and any(w.get("url") for w in works):
            return {"submitted": submitted, "final": last, "generationId": gid, "works": works}
        if status in {"failed", "fail", "error", "canceled", "cancelled"}:
            raise KlingError(f"{command} {gid} failed: {json.dumps(last, ensure_ascii=False)[:2000]}")
    raise KlingError(f"{command} {gid} timed out after {max_wait_sec}s; last={json.dumps(last)[:1000]}")


def download(url: str, path: Path, retries: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
            return path
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(min(120, 5 * 2 ** attempt))
    raise AssertionError("unreachable")


def first_url(works: list[dict[str, Any]], content_type: str) -> str:
    for w in works:
        if w.get("contentType", content_type) == content_type and w.get("url"):
            return str(w.get("urlWithoutWatermark") or w["url"])
    raise KlingError(f"no {content_type} work in {works}")
