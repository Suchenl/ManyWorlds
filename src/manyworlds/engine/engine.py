"""Compile--Generate--Verify orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .contracts import (
    AcceptedSample,
    Candidate,
    GenerationRequest,
    VerificationThresholds,
)
from .verification import CandidateVerifier


Generator = Callable[[GenerationRequest, int], Candidate]


@dataclass
class DataEngine:
    generator: Generator
    verifier: CandidateVerifier
    thresholds: VerificationThresholds = VerificationThresholds()
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def generate(
        self,
        request: GenerationRequest,
        *,
        candidate_budget: int,
        seed_offset: int = 0,
    ) -> AcceptedSample | None:
        if candidate_budget < 1:
            raise ValueError("candidate_budget must be >= 1")

        passing: list[Candidate] = []
        for i in range(candidate_budget):
            candidate = self.generator(request, seed_offset + i)
            candidate.scores = self.verifier(request, candidate)
            if candidate.scores.passes(self.thresholds):
                passing.append(candidate)

        if not passing:
            return None

        best = max(
            passing,
            key=lambda c: c.scores.weighted_total(self.score_weights),  # type: ignore[union-attr]
        )
        assert best.scores is not None
        metadata = dict(request.metadata)
        metadata.update(best.metadata)
        metadata["candidate_budget"] = candidate_budget
        return AcceptedSample(
            source_action=request.source_action,
            embodiment_id=request.embodiment_id,
            camera=request.camera,
            visual_action=request.visual_action,
            scene_spec=request.scene_spec,
            prompt=request.prompt,
            video=best.video,
            scores=best.scores,
            candidate_seed=best.seed,
            metadata=metadata,
        )
