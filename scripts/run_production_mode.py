#!/usr/bin/env python
"""Unified production-mode runner for ManyWorlds.

Input is a JSON manifest. The runner always materializes the SemanticPlan and
final structured H3 prompt before optional generation, so every mode is auditable.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

from manyworlds.production import (
    HTTPVLMPlannerClient,
    ProductionMode,
    ProductionPipeline,
    ProductionRequest,
    ReferenceAsset,
    ReferenceRole,
    RuleBasedSemanticPlanner,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _load_request(raw: dict[str, Any]) -> ProductionRequest:
    refs = [
        ReferenceAsset(
            path=str(x["path"]),
            role=ReferenceRole(x["role"]),
            media_type=str(x.get("media_type", "image")),
            description=str(x.get("description", "")),
            metadata=x.get("metadata") or {},
        )
        for x in raw.get("references", [])
    ]
    return ProductionRequest(
        mode=ProductionMode(raw["mode"]),
        source_action=raw.get("source_action"),
        embodiment_id=str(raw["embodiment_id"]),
        visual_action=raw["visual_action"],
        camera=raw.get("camera"),
        references=refs,
        task_text=str(raw.get("task_text", "")),
        action_text=str(raw.get("action_text", "")),
        user_instruction=str(raw.get("user_instruction", "")),
        scene_spec=raw.get("scene_spec") or {},
        measured_aperture_m=raw.get("measured_aperture_m"),
        target_camera=raw.get("target_camera"),
        transform_spec=raw.get("transform_spec") or {},
        metadata=raw.get("metadata") or {},
    )


def _post_h3(server: str, *, request: ProductionRequest, prompt: str, out: Path,
             height: int, width: int, frames: int, steps: int, seed: int) -> dict[str, Any]:
    image_refs = [x.path for x in request.references if x.media_type == "image"]
    video_refs = [x.path for x in request.references if x.media_type == "video"]
    body = {
        "robot_rgb_dir": str(Path(str(request.visual_action)).resolve()),
        "out": str(out.resolve()),
        "prompt": prompt,
        "picture_refs": [str(Path(x).resolve()) for x in image_refs],
        "video_refs": [str(Path(x).resolve()) for x in video_refs],
        "height": height, "width": width, "num_frames": frames,
        "steps": steps, "seed": seed,
    }
    http_req = urllib.request.Request(
        server.rstrip("/") + "/v1/ref2va",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(http_req, timeout=7200) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--planner-url", default=os.environ.get("UNIROBO_PLANNER_URL", ""))
    p.add_argument("--h3-server", default=os.environ.get("H3_SERVER_URL", ""))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw = json.loads(Path(args.manifest).read_text())
    request = _load_request(raw)
    planner = (
        HTTPVLMPlannerClient(args.planner_url)
        if args.planner_url else RuleBasedSemanticPlanner()
    )
    robot_description = str(raw.get("robot_description", request.embodiment_id))
    pipeline = ProductionPipeline(planner=planner, robot_describer=lambda _: robot_description)
    generation, plan = pipeline.prepare(request)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input_manifest.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "semantic_plan.json").write_text(
        json.dumps(_jsonable(asdict(plan)), indent=2, ensure_ascii=False) + "\n"
    )
    (out_dir / "prompt.txt").write_text(generation.prompt)
    prepared = {
        "production_mode": request.mode.value,
        "embodiment_id": request.embodiment_id,
        "visual_action": request.visual_action,
        "camera": generation.camera,
        "reference_roles": [x.role.value for x in request.references],
        "planner": plan.planner_provenance,
        "planner_confidence": plan.confidence,
        "planner_request_id": (plan.notes or {}).get("planner_request_id"),
        "planner_cache_hit": (plan.notes or {}).get("planner_cache_hit"),
        "planner_notes": _jsonable(dict(plan.notes or {})),
        "h3_server": args.h3_server or None,
        "seed": args.seed, "steps": args.steps,
    }
    (out_dir / "prepared_request.json").write_text(json.dumps(prepared, indent=2, ensure_ascii=False) + "\n")

    if args.dry_run:
        print(json.dumps(prepared, indent=2, ensure_ascii=False))
        return 0
    if not args.h3_server:
        raise SystemExit("--h3-server / H3_SERVER_URL required unless --dry-run")

    result = _post_h3(
        args.h3_server, request=request, prompt=generation.prompt,
        out=out_dir / f"generated_seed{args.seed}.mp4",
        height=args.height, width=args.width, frames=args.frames,
        steps=args.steps, seed=args.seed,
    )
    (out_dir / "run_meta.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result.get(k) for k in ("output_path", "error", "elapsed_sec")}, indent=2))
    return 0 if result.get("output_path") and not result.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
