"""p_real: l2 logistic regression on mean DINOv3 CLS (16 frames). Label 1 = real camera footage.

Groups (label, embodiment_family, scene_type) are re-weighted to equal total weight inside each class,
so neither class can be separated by which embodiment family or scene type dominates it.
Leave-one-embodiment-out / leave-one-simulator-out / leave-one-real-source-out test the claim that the
probe reads rendering style rather than robot identity.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def pool_features(cls_frames: np.ndarray) -> np.ndarray:
    """(N, k, D) per-frame CLS -> (N, D) mean."""
    return cls_frames.mean(axis=1) if cls_frames.ndim == 3 else cls_frames


def group_weights(labels: Sequence[int], groups: Sequence[Any]) -> np.ndarray:
    labels = np.asarray(labels)
    w = np.zeros(len(labels))
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        cnt = Counter(groups[i] for i in idx)
        for i in idx:
            w[i] = 1.0 / (len(cnt) * cnt[groups[i]])
    return w * len(labels) / w.sum()


def auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


@dataclass
class Probe:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float
    C: float
    meta: dict

    def decision(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std) @ self.coef + self.intercept

    def p_real(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.decision(np.atleast_2d(x))))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist(), "coef": self.coef.tolist(),
                                          "intercept": self.intercept, "C": self.C, "meta": self.meta}))

    @classmethod
    def load(cls, path: str | Path) -> "Probe":
        d = json.loads(Path(path).read_text())
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]), np.asarray(d["coef"]), float(d["intercept"]), float(d["C"]), d["meta"])


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, C: float = 0.1, meta: dict | None = None) -> Probe:
    from sklearn.linear_model import LogisticRegression

    mean, std = x.mean(0), x.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=5000, solver="lbfgs")  # default penalty is l2
    clf.fit((x - mean) / std, y, sample_weight=w)
    return Probe(mean, std, clf.coef_[0], float(clf.intercept_[0]), C, meta or {})


def select_C(x: np.ndarray, y: np.ndarray, w: np.ndarray, cv_groups: Sequence[Any], n_splits: int = 5) -> tuple[float, dict]:
    """Grouped CV (groups = episode/source clusters) on weighted AUROC."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=n_splits)
    scores = {}
    for C in C_GRID:
        s = np.zeros(len(y))
        for tr, te in gkf.split(x, y, groups=cv_groups):
            s[te] = fit(x[tr], y[tr], w[tr], C).decision(x[te])
        scores[C] = float(roc_auc_score(y, s, sample_weight=w))
    best = max(scores, key=lambda c: (round(scores[c], 3), -c))
    return best, {str(k): v for k, v in scores.items()}


def leave_one_out(x: np.ndarray, y: np.ndarray, attrs: Sequence[Any], split: Sequence[str], w: np.ndarray, C: float,
                  groups: Sequence[Any] | None = None) -> dict[str, dict]:
    """For each value v of attrs (e.g. embodiment): train without v and without the holdout split, test on
    all v items plus holdout items of the opposite class (none of which were seen in training)."""
    attrs = np.asarray(attrs, dtype=object)
    split = np.asarray(split)
    out = {}
    for v in sorted({a for a in attrs if a is not None}, key=str):
        held = attrs == v
        tr = (~held) & (split == "train")
        if len(np.unique(y[tr])) < 2:
            continue
        p = fit(x[tr], y[tr], w[tr] if groups is None else group_weights(y[tr], [groups[i] for i in np.where(tr)[0]]), C)
        cls_v = int(np.round(y[held].mean()))
        opp = (~held) & (split == "holdout") & (y != cls_v)
        te = held | opp
        s = p.decision(x[te])
        acc_v = float(((p.decision(x[held]) > 0).astype(int) == y[held]).mean())
        out[str(v)] = {"n_heldout": int(held.sum()), "class": cls_v, "n_opposite": int(opp.sum()),
                       "auroc": auroc(y[te], s), "acc_heldout_at_0.5": acc_v,
                       "mean_p_real_heldout": float(p.p_real(x[held]).mean())}
    return out
