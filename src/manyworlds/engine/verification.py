"""Verification utilities for accepted action-labeled synthetic data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .contracts import Candidate, GenerationRequest, VerificationScores


class CandidateVerifier(Protocol):
    def __call__(
        self, request: GenerationRequest, candidate: Candidate
    ) -> VerificationScores: ...


def mask_iou(reference: np.ndarray, generated: np.ndarray, eps: float = 1e-8) -> float:
    r = np.asarray(reference, dtype=bool)
    g = np.asarray(generated, dtype=bool)
    if r.shape != g.shape:
        raise ValueError(f"mask shape mismatch: {r.shape} vs {g.shape}")
    inter = np.logical_and(r, g).sum(dtype=np.float64)
    union = np.logical_or(r, g).sum(dtype=np.float64)
    return float(inter / (union + eps)) if union > 0 else 1.0


def normalized_keypoint_score(
    reference_xy: np.ndarray,
    generated_xy: np.ndarray,
    image_hw: tuple[int, int],
) -> tuple[float, float]:
    """Return [0,1] fidelity score and mean pixel error."""
    ref = np.asarray(reference_xy, dtype=np.float64)
    gen = np.asarray(generated_xy, dtype=np.float64)
    if ref.shape != gen.shape or ref.ndim < 2 or ref.shape[-1] != 2:
        raise ValueError("keypoints must have matching (..., 2) shapes")
    mean_px = float(np.linalg.norm(ref - gen, axis=-1).mean())
    h, w = image_hw
    diag = max(float(np.hypot(h, w)), 1.0)
    score = float(np.clip(1.0 - mean_px / diag, 0.0, 1.0))
    return score, mean_px


def precontact_static_score(
    object_xy: Sequence[Sequence[float]],
    first_contact_index: int,
    *,
    tolerance_px: float = 3.0,
) -> tuple[float, float]:
    """Score whether a tracked object stays still before robot contact."""
    xy = np.asarray(object_xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("object_xy must have shape [T,2]")
    if not 0 <= first_contact_index <= len(xy):
        raise ValueError("first_contact_index out of range")
    if first_contact_index <= 1:
        return 1.0, 0.0
    disp = np.linalg.norm(xy[:first_contact_index] - xy[0], axis=1)
    max_disp = float(disp.max(initial=0.0))
    score = float(np.clip(1.0 - max_disp / max(tolerance_px, 1e-8), 0.0, 1.0))
    return score, max_disp


@dataclass
class WeightedVerifier:
    """Compose separately computed action, physics, and visual scores.

    Production metric extractors can be CV trackers, geometry checks, or a fixed
    VLM rubric. They remain replaceable; acceptance semantics stay stable.
    """

    action_fn: callable
    physics_fn: callable
    visual_fn: callable

    def __call__(self, request: GenerationRequest, candidate: Candidate) -> VerificationScores:
        a_score, a_detail = self.action_fn(request, candidate)
        p_score, p_detail = self.physics_fn(request, candidate)
        v_score, v_detail = self.visual_fn(request, candidate)
        details = {}
        details.update({f"action/{k}": v for k, v in a_detail.items()})
        details.update({f"physics/{k}": v for k, v in p_detail.items()})
        details.update({f"visual/{k}": v for k, v in v_detail.items()})
        return VerificationScores(
            action=float(np.clip(a_score, 0.0, 1.0)),
            physics=float(np.clip(p_score, 0.0, 1.0)),
            visual=float(np.clip(v_score, 0.0, 1.0)),
            details=details,
        )
