"""Generation backends used by the paired augmentation experiment runner."""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .manifest import BackboneConfig, GenerationConfig


def route_motion_instruction(route: str) -> str:
    if route == "direct":
        return (
            "<Video 1> is the original full-scene source robot video. "
            "Preserve its robot identity, source camera, articulation, trajectory, "
            "action timing, and task-relevant geometry. Change only the requested "
            "visual factor."
        )
    if route == "visual_action":
        return (
            "<Video 1> is the kinematics-rendered Visual Action. It is authoritative "
            "for robot identity and geometry, source-camera projection, articulation, "
            "trajectory, and action timing. Synthesize the requested visual context "
            "around this motion without retargeting the behavior."
        )
    raise ValueError(f"unsupported route: {route}")


def render_prompt(template: str, *, route: str, target_prompt: str, task_text: str = "") -> str:
    return (
        template.replace("{MOTION_AUTHORITY}", route_motion_instruction(route))
        .replace("{TARGET_PROMPT}", target_prompt.strip())
        .replace("{TASK_TEXT}", task_text.strip().rstrip(".") or "the recorded manipulation task")
        .strip()
        + "\n"
    )


class H3HTTPBackend:
    def __init__(self, cfg: BackboneConfig, generation: GenerationConfig):
        if not cfg.endpoint:
            raise ValueError("H3 HTTP backend requires endpoint")
        self.cfg = cfg
        self.generation = generation
        # Resident servers live on internal IPs; never route them via http(s)_proxy.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def generate(
        self,
        *,
        motion_reference: str,
        picture_refs: list[str],
        prompt: str,
        output_path: Path,
        seed: int,
        endpoint: str | None = None,
        context: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        num_frames = int((context or {}).get("num_frames") or self.generation.num_frames)
        body = {
            # Historical API field name. Server accepts either a frame directory
            # or an encoded source video.
            "robot_rgb_dir": str(Path(motion_reference).resolve()),
            "out": str(output_path.resolve()),
            "prompt": prompt,
            "picture_refs": [str(Path(x).resolve()) for x in picture_refs],
            "video_refs": [],
            "height": self.generation.height,
            "width": self.generation.width,
            "num_frames": num_frames,
            "steps": self.generation.steps,
            "seed": int(seed),
        }
        url = (endpoint or self.cfg.endpoint).rstrip("/")
        req = urllib.request.Request(
            url + "/v1/ref2va",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.generation.timeout_sec) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"H3 HTTP {exc.code}: {detail}") from exc
        result["endpoint"] = url
        return result


class CommandBackend:
    """Run a local/provider-specific adapter without hard-coding a Kling API.

    The command argv may contain:
      {motion_ref}, {prompt_file}, {out}, {seed}, {picture_refs_json},
      {height}, {width}, {num_frames}, {steps},
      {source_video}, {target_prompt_file}, {route}, {case_id}.

    The called adapter must write the requested output video. It may optionally
    write <out>.json; the runner preserves that file as provider metadata.
    """

    def __init__(self, cfg: BackboneConfig, generation: GenerationConfig):
        if not cfg.command:
            raise ValueError("command backend requires command argv")
        self.cfg = cfg
        self.generation = generation

    def generate(
        self,
        *,
        motion_reference: str,
        picture_refs: list[str],
        prompt: str,
        output_path: Path,
        seed: int,
        endpoint: str | None = None,
        context: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        del endpoint
        context = context or {}
        work = output_path.parent
        prompt_file = work / "prompt.txt"
        refs_file = work / "picture_refs.json"
        target_file = work / "target_prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        target_file.write_text(context.get("target_prompt", ""), encoding="utf-8")
        refs_file.write_text(
            json.dumps(picture_refs, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        mapping = {
            "source_video": str(Path(context.get("source_video", motion_reference)).resolve()),
            "target_prompt_file": str(target_file.resolve()),
            "route": context.get("route", ""),
            "case_id": context.get("case_id", ""),
            "motion_ref": str(Path(motion_reference).resolve()),
            "prompt_file": str(prompt_file.resolve()),
            "out": str(output_path.resolve()),
            "seed": str(int(seed)),
            "picture_refs_json": str(refs_file.resolve()),
            "height": str(self.generation.height),
            "width": str(self.generation.width),
            "num_frames": str(self.generation.num_frames),
            "steps": str(self.generation.steps),
        }
        argv = [token.format(**mapping) for token in self.cfg.command]
        env = os.environ.copy()
        env.update(self.cfg.env)
        proc = subprocess.run(
            argv,
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            timeout=self.generation.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"command backend failed rc={proc.returncode}\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        if not output_path.exists():
            raise RuntimeError(
                f"command backend returned success but output is missing: {output_path}"
            )
        return {
            "output_path": str(output_path),
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
            "command": argv,
        }


def make_backend(cfg: BackboneConfig, generation: GenerationConfig):
    if cfg.backend == "h3_http":
        return H3HTTPBackend(cfg, generation)
    if cfg.backend == "command":
        return CommandBackend(cfg, generation)
    raise ValueError(f"unsupported backend: {cfg.backend}")
