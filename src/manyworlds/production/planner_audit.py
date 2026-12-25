"""Content-addressed audit/cache for the resident Semantic Planner."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class PlannerAuditStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def canonicalize(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        refs = []
        for ref in out.get("references") or []:
            item = dict(ref)
            p = Path(str(item.get("path", "")))
            item["content_sha256"] = _file_sha256(p)
            refs.append(item)
        out["references"] = refs
        return out

    def request_id(self, payload: dict[str, Any]) -> str:
        canonical = self.canonicalize(payload)
        raw = json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def lookup(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        rid = self.request_id(payload)
        plan = self.root / rid / "plan.json"
        return rid, (json.loads(plan.read_text()) if plan.is_file() else None)

    def begin(self, request_id: str, payload: dict[str, Any]) -> float:
        d = self.root / request_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "request.json").write_text(
            json.dumps(self.canonicalize(payload), indent=2, ensure_ascii=False) + "\n"
        )
        return time.time()

    def success(
        self,
        request_id: str,
        *,
        plan: dict[str, Any],
        upstream_response: dict[str, Any],
        started: float,
        model: str,
        upstream: str,
    ) -> None:
        d = self.root / request_id
        (d / "upstream_response.json").write_text(
            json.dumps(upstream_response, indent=2, ensure_ascii=False) + "\n"
        )
        (d / "plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
        )
        (d / "meta.json").write_text(json.dumps({
            "request_id": request_id,
            "model": model,
            "upstream": upstream,
            "elapsed_sec": time.time() - started,
        }, indent=2) + "\n")

    def failure(self, request_id: str, *, error: Exception, started: float) -> None:
        d = self.root / request_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "error.json").write_text(json.dumps({
            "request_id": request_id,
            "error": repr(error),
            "elapsed_sec": time.time() - started,
        }, indent=2) + "\n")
