"""Pre-generation scene--action compatibility checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CompatibilityReport:
    compatible: bool
    reason: str
    measured_aperture_m: float | None = None
    object_width_m: float | None = None


def robust_contact_aperture(
    aperture_m: Sequence[float],
    contact_indices: Sequence[int] | None = None,
) -> float:
    """Estimate the representative rendered aperture during contact.

    Uses the median over explicit contact indices when supplied, otherwise the
    median of the final quarter of the trajectory. Values must already be
    calibrated physical apertures from the compiler, not normalized commands.
    """
    a = np.asarray(aperture_m, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("aperture_m must be a non-empty 1-D sequence")
    if np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError("aperture_m must contain finite non-negative values")
    if contact_indices:
        idx = np.asarray(contact_indices, dtype=np.int64)
        if np.any(idx < 0) or np.any(idx >= a.size):
            raise ValueError("contact index out of range")
        values = a[idx]
    else:
        start = max(0, int(np.floor(0.75 * a.size)))
        values = a[start:]
    return float(np.median(values))


def check_grasp_width(
    aperture_m: Sequence[float],
    object_width_m: float,
    *,
    contact_indices: Sequence[int] | None = None,
    min_clearance_m: float = 0.0,
    max_relative_mismatch: float = 0.35,
) -> CompatibilityReport:
    """Reject obviously contradictory grasp priors before video generation.

    This is intentionally a lightweight compatibility filter, not a physics
    rollout. A requested object should fit within the rendered jaw opening and
    should not be implausibly tiny relative to that opening.
    """
    if object_width_m <= 0 or not np.isfinite(object_width_m):
        raise ValueError("object_width_m must be finite and positive")
    w = robust_contact_aperture(aperture_m, contact_indices)
    available = max(0.0, w - min_clearance_m)
    if object_width_m > available:
        return CompatibilityReport(
            False,
            f"object width {object_width_m:.4f} m exceeds available aperture "
            f"{available:.4f} m",
            w,
            float(object_width_m),
        )
    if available > 0 and (available - object_width_m) / available > max_relative_mismatch:
        return CompatibilityReport(
            False,
            "object is much smaller than the requested grasp aperture; resample "
            "object scale/category or use a tighter compatible action",
            w,
            float(object_width_m),
        )
    return CompatibilityReport(True, "compatible", w, float(object_width_m))
