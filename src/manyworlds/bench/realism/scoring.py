"""Merge per-video realism metrics into ScoreRecord files without touching other workstreams' keys."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

from ..paths import BENCH_OUT
from ..schema import ScoreRecord, write_json
from . import METRIC_KEYS, PHYJUDGE_PREFIX


def _ours(key: str) -> bool:
    return key in METRIC_KEYS or key.startswith(PHYJUDGE_PREFIX)


def score_path(model: str, source_id: str, request_id: str) -> Path:
    return BENCH_OUT / "scores" / model / f"{source_id}__{request_id}.json"


def merge_metrics(model: str, source_id: str, request_id: str, metrics: dict[str, float | None],
                  extra: dict[str, Any] | None = None, path: Path | None = None) -> Path:
    """Read-modify-write under an exclusive lock; only realism keys are (over)written."""
    bad = [k for k in metrics if not _ours(k)]
    if bad:
        raise KeyError(f"not realism keys: {bad}")
    path = path or score_path(model, source_id, request_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            rec = ScoreRecord(**json.loads(path.read_text()))
        else:
            rec = ScoreRecord(model=model, source_id=source_id, request_id=request_id, metrics={})
        rec.metrics.update(metrics)
        if extra:
            rec.extra.setdefault("realism", {}).update(extra)
        write_json(rec, path)
        fcntl.flock(lk, fcntl.LOCK_UN)
    return path


def realism_set_path(model: str) -> Path:
    return BENCH_OUT / "realism_sets" / f"{model}.json"


def write_set(model: str, payload: dict[str, Any]) -> Path:
    p = realism_set_path(model)
    write_json(payload, p)
    return p
