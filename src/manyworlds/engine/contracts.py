"""Typed contracts for ManyWorlds's Compile--Generate--Verify loop."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class VerificationThresholds:
    action: float = 0.8
    physics: float = 0.8
    visual: float = 0.7


@dataclass(frozen=True)
class VerificationScores:
    action: float
    physics: float
    visual: float
    details: Mapping[str, float | int | bool | str] = field(default_factory=dict)

    def passes(self, thresholds: VerificationThresholds) -> bool:
        return (
            self.action >= thresholds.action
            and self.physics >= thresholds.physics
            and self.visual >= thresholds.visual
        )

    def weighted_total(
        self, weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> float:
        wa, wp, wv = weights
        return wa * self.action + wp * self.physics + wv * self.visual


@dataclass(frozen=True)
class GenerationRequest:
    """Inputs whose provenance must survive generation.

    visual_action may be an in-memory tensor bundle, path, or backend-specific object.
    source_action remains the executable action label and is never inferred from video.
    """

    source_action: Any
    embodiment_id: str
    camera: Any
    visual_action: Any
    scene_spec: Mapping[str, Any] = field(default_factory=dict)
    prompt: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    video: Any
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    scores: VerificationScores | None = None


@dataclass(frozen=True)
class AcceptedSample:
    source_action: Any
    embodiment_id: str
    camera: Any
    visual_action: Any
    scene_spec: Mapping[str, Any]
    prompt: str
    video: Any
    scores: VerificationScores
    candidate_seed: int | None
    metadata: Mapping[str, Any]
