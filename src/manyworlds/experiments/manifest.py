"""Manifest schema for claim-critical action-preserving experiments."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_FAMILIES = {
    "scene_background",
    "lighting",
    "material_texture",
    "clutter_distractors",
    "robot_appearance",
}
ALLOWED_BACKENDS = {"h3_http", "command"}


@dataclass(frozen=True)
class GenerationConfig:
    seeds: tuple[int, ...] = (7, 42, 123)
    height: int = 480
    width: int = 640
    num_frames: int = 124
    steps: int = 40
    timeout_sec: int = 7200


@dataclass(frozen=True)
class BackboneConfig:
    name: str
    backend: str
    endpoint: str | None = None
    command: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentCase:
    case_id: str
    source_action_id: str
    source_video: str
    visual_action: str
    target_id: str
    target_family: str
    target_prompt: str
    picture_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentManifest:
    experiment_id: str
    prompt_template: str
    generation: GenerationConfig
    backbones: tuple[BackboneConfig, ...]
    cases: tuple[ExperimentCase, ...]


class ManifestError(ValueError):
    pass


def _generation(raw: dict[str, Any]) -> GenerationConfig:
    seeds = tuple(int(x) for x in raw.get("seeds", [7, 42, 123]))
    return GenerationConfig(
        seeds=seeds,
        height=int(raw.get("height", 480)),
        width=int(raw.get("width", 640)),
        num_frames=int(raw.get("num_frames", 124)),
        steps=int(raw.get("steps", 40)),
        timeout_sec=int(raw.get("timeout_sec", 7200)),
    )


def _backbone(raw: dict[str, Any]) -> BackboneConfig:
    return BackboneConfig(
        name=str(raw["name"]),
        backend=str(raw["backend"]),
        endpoint=(str(raw["endpoint"]) if raw.get("endpoint") else None),
        command=tuple(str(x) for x in raw.get("command", [])),
        env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
    )


def _case(raw: dict[str, Any]) -> ExperimentCase:
    return ExperimentCase(
        case_id=str(raw["case_id"]),
        source_action_id=str(raw["source_action_id"]),
        source_video=str(raw["source_video"]),
        visual_action=str(raw["visual_action"]),
        target_id=str(raw["target_id"]),
        target_family=str(raw["target_family"]),
        target_prompt=str(raw["target_prompt"]),
        picture_refs=tuple(str(x) for x in raw.get("picture_refs", [])),
        metadata=dict(raw.get("metadata") or {}),
    )


def load_manifest(path: str | Path) -> ExperimentManifest:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    manifest = ExperimentManifest(
        experiment_id=str(raw["experiment_id"]),
        prompt_template=str(raw["prompt_template"]),
        generation=_generation(dict(raw.get("generation") or {})),
        backbones=tuple(_backbone(x) for x in raw.get("backbones", [])),
        cases=tuple(_case(x) for x in raw.get("cases", [])),
    )
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: ExperimentManifest, *, check_paths: bool = False) -> None:
    if not manifest.experiment_id.strip():
        raise ManifestError("experiment_id must be non-empty")
    if not manifest.prompt_template.strip():
        raise ManifestError("prompt_template must be non-empty")
    if not manifest.backbones:
        raise ManifestError("at least one backbone is required")
    if not manifest.cases:
        raise ManifestError("at least one case is required")

    g = manifest.generation
    if not g.seeds or len(set(g.seeds)) != len(g.seeds):
        raise ManifestError("seeds must be non-empty and unique")
    if min(g.height, g.width, g.num_frames, g.steps, g.timeout_sec) <= 0:
        raise ManifestError("generation dimensions/steps/timeout must be positive")

    backbone_names: set[str] = set()
    for b in manifest.backbones:
        if b.name in backbone_names:
            raise ManifestError(f"duplicate backbone name: {b.name}")
        backbone_names.add(b.name)
        if b.backend not in ALLOWED_BACKENDS:
            raise ManifestError(f"unsupported backend {b.backend!r} for {b.name}")
        if b.backend == "h3_http" and not b.endpoint:
            raise ManifestError(f"h3_http backbone {b.name} requires endpoint")
        if b.backend == "command" and not b.command:
            raise ManifestError(f"command backbone {b.name} requires command argv")

    case_ids: set[str] = set()
    pair_ids: set[tuple[str, str]] = set()
    for c in manifest.cases:
        if c.case_id in case_ids:
            raise ManifestError(f"duplicate case_id: {c.case_id}")
        case_ids.add(c.case_id)
        pair_key = (c.source_action_id, c.target_id)
        if pair_key in pair_ids:
            raise ManifestError(
                f"duplicate source_action_id/target_id pair: {pair_key}"
            )
        pair_ids.add(pair_key)
        if c.target_family not in ALLOWED_FAMILIES:
            raise ManifestError(
                f"unsupported target_family {c.target_family!r}; "
                f"expected one of {sorted(ALLOWED_FAMILIES)}"
            )
        if not c.target_prompt.strip():
            raise ManifestError(f"case {c.case_id} has empty target_prompt")
        if check_paths:
            for label, value in (
                ("source_video", c.source_video),
                ("visual_action", c.visual_action),
            ):
                if not Path(value).exists():
                    raise ManifestError(f"case {c.case_id}: missing {label}: {value}")
            for ref in c.picture_refs:
                if not Path(ref).exists():
                    raise ManifestError(f"case {c.case_id}: missing picture_ref: {ref}")
    if check_paths and not Path(manifest.prompt_template).exists():
        raise ManifestError(f"missing prompt_template: {manifest.prompt_template}")


def dump_expanded_jobs(manifest: ExperimentManifest) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for backbone in manifest.backbones:
        for case in manifest.cases:
            for route in ("direct", "visual_action"):
                motion_ref = (
                    case.source_video if route == "direct" else case.visual_action
                )
                for seed in manifest.generation.seeds:
                    jobs.append(
                        {
                            "experiment_id": manifest.experiment_id,
                            "backbone": backbone.name,
                            "backend": backbone.backend,
                            "case_id": case.case_id,
                            "source_action_id": case.source_action_id,
                            "target_id": case.target_id,
                            "target_family": case.target_family,
                            "route": route,
                            "seed": seed,
                            "motion_reference": motion_ref,
                            "picture_refs": list(case.picture_refs),
                            "target_prompt": case.target_prompt,
                        }
                    )
    return jobs
