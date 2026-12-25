"""Resolve model and dataset paths from configs/model_paths.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "model_paths.yaml"
BENCH_OUT = REPO / "outputs" / "bench"


def _parse_simple_yaml(text: str) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, value = line.strip().partition(":")
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        value = value.strip()
        if value:
            parent[key] = value.strip('"')
        else:
            parent[key] = {}
            stack.append((indent, parent[key]))
    return root


@lru_cache(maxsize=1)
def _load() -> dict:
    text = CONFIG.read_text()
    try:
        import yaml
    except ImportError:
        return _parse_simple_yaml(text)
    return yaml.safe_load(text)


def resolve(section: str, name: str) -> Path:
    entry = _load()[section][name]
    if entry.get("status") != "ready" or not entry.get("path"):
        raise FileNotFoundError(f"{section}.{name} is not ready in {CONFIG}: {entry.get('source', '')}")
    return Path(entry["path"])


def status() -> dict[str, str]:
    cfg = _load()
    return {f"{s}.{n}": e.get("status", "?") for s in ("metrics", "generators", "datasets") for n, e in cfg[s].items()}
