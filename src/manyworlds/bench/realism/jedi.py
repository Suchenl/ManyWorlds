"""JEDi set distance (arXiv 2410.05203; official github.com/oooolga/JEDi).

Official metric: 100 * biased MMD^2 with polynomial kernel k(x, y) = (<x, y> / d)^2 (sklearn
polynomial_kernel, degree=2, gamma=None -> 1/d, coef0=0). Features here are V-JEPA 2.1 ViT-L mean tokens
(see features.py). Only for same-source model comparison, never as an absolute realism score.
"""

from __future__ import annotations

import numpy as np


def poly_kernel(a: np.ndarray, b: np.ndarray, degree: int = 2, gamma: float | None = None, coef0: float = 0.0) -> np.ndarray:
    gamma = 1.0 / a.shape[1] if gamma is None else gamma
    return (gamma * (a.astype(np.float64) @ b.astype(np.float64).T) + coef0) ** degree


def jedi(x: np.ndarray, y: np.ndarray) -> float:
    kxx, kyy, kxy = poly_kernel(x, x), poly_kernel(y, y), poly_kernel(x, y)
    return float((kxx.mean() + kyy.mean() - 2 * kxy.mean()) * 100)


def jedi_bootstrap(ref: np.ndarray, test: np.ndarray, n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Point estimate plus bias-shifted percentile CI: resampling with replacement duplicates samples, which
    inflates the biased MMD, so the bootstrap distribution is re-centred on the point estimate first."""
    rng = np.random.default_rng(seed)
    point = jedi(ref, test)
    kxx, kyy, kxy = poly_kernel(ref, ref), poly_kernel(test, test), poly_kernel(ref, test)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(ref), len(ref))
        j = rng.integers(0, len(test), len(test))
        boots[b] = (kxx[np.ix_(i, i)].mean() + kyy[np.ix_(j, j)].mean() - 2 * kxy[np.ix_(i, j)].mean()) * 100
    bias = boots.mean() - point
    q_lo, q_hi = np.quantile(boots - bias, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"jedi": point, "ci_low": float(max(q_lo, 0.0)), "ci_high": float(q_hi), "boot_bias": float(bias),
            "n_ref": int(len(ref)), "n_test": int(len(test)), "n_boot": n_boot}


def split_half(ref: np.ndarray, n_rep: int = 20, seed: int = 0) -> dict:
    """Real-vs-real anchor: JEDi between random halves of the reference pool (the metric's noise floor)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rep):
        p = rng.permutation(len(ref))
        h = len(ref) // 2
        vals.append(jedi(ref[p[:h]], ref[p[h: 2 * h]]))
    return {"jedi_mean": float(np.mean(vals)), "jedi_std": float(np.std(vals)), "n_half": int(len(ref) // 2), "n_rep": n_rep}
