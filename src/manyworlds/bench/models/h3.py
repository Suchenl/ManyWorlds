"""MiniMax-H3 Ref2VA adapter over the existing resident servers (scripts/h3_serve.sh)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from manyworlds.bench.schema import EditRequest, SourceRecord

from .base import Generator, find_robot_only, fill, fit_resolution, h3_frame_count, linspace_indices, robot_text, task_text


class H3Generator(Generator):
    tracks = ("source_video", "source_video_ref", "action_only")
    backend = "h3_http"

    def build_prompt(self, source: SourceRecord, request: EditRequest) -> str:
        p = self.prompts
        ref_key = "ref" if self.track == "source_video_ref" else "none"
        return fill(
            p[self.cfg["prompt"]],
            MOTION_AUTHORITY=p[self.cfg.get("motion_authority", "h3_motion_authority")][self.track],
            REFERENCE_AUTHORITY=p["h3_reference_authority"][ref_key],
            ROBOT_DESCRIPTION=robot_text(source),
            TASK_TEXT=task_text(source),
            EDIT_TEXT=request.text,
        ) + "\n"

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        motion = find_robot_only(source) if self.track == "action_only" else source.video_path
        refs = list(request.reference_images) if self.track == "source_video_ref" else []
        height, width = fit_resolution(self.cfg["resolution"], source.width, source.height)
        cap = int(self.cfg["max_frames"])
        n_req = min(source.num_frames, cap)
        n_out = h3_frame_count(n_req)
        if n_out > cap:
            n_out = h3_frame_count(n_req - 17)
        prompt = self.build_prompt(source, request)
        job = {
            "robot_rgb_dir": str(Path(motion).resolve()),
            "out": str((out_dir / "output.mp4").resolve()),
            "prompt": prompt,
            "picture_refs": [str(Path(r).resolve()) for r in refs],
            "video_refs": [],
            "height": height,
            "width": width,
            "num_frames": n_out,
            "steps": int(self.cfg["steps"]),
            "seed": int(self.cfg["seed"]),
        }
        fields = {
            "prompt": prompt,
            "inputs": {"motion_reference": motion, "motion_reference_kind": "robot_only_fk" if self.track == "action_only" else "source_video",
                       "reference_images": refs},
            "extra": {
                "checkpoint": "MiniMax-H3 Ref2VA (full, 40 steps)",
                "resolution": [height, width],
                "frames": n_out,
                "fps": int(self.cfg["fps"]),
                "steps": int(self.cfg["steps"]),
                "frame_indices": linspace_indices(source.num_frames, n_out),
                "frame_policy": "single" if source.num_frames <= cap else "single_subsampled",
            },
        }
        return job, fields

    def execute(self, job: dict[str, Any], endpoint: str) -> dict[str, Any]:
        result = self.client.post(endpoint.rstrip("/") + "/v1/ref2va", job)
        result.setdefault("checkpoint", result.get("checkpoint_task_family"))
        return result
