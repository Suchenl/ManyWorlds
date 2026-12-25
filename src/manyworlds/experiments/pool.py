"""Endpoint pool for fanning paired jobs across many resident H3 servers."""
from __future__ import annotations

import json
import queue
import urllib.request
from pathlib import Path


def healthy(url: str, timeout: float = 5.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout) as r:
            return bool(json.loads(r.read().decode("utf-8")).get("ok"))
    except Exception:
        return False


def discover_endpoints(spec: str, *, variant: str = "full") -> list[str]:
    """Resolve an endpoint spec: a directory of server endpoint JSONs,
    a text file with one URL per line, or a comma-separated URL list."""
    path = Path(spec)
    urls: list[str] = []
    if path.is_dir():
        for f in sorted(path.glob(f"{variant}_*.json")):
            try:
                urls.append(json.loads(f.read_text(encoding="utf-8"))["url"])
            except (OSError, KeyError, json.JSONDecodeError):
                continue
    elif path.is_file():
        urls = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        urls = [x.strip() for x in spec.split(",") if x.strip()]
    return sorted({u for u in urls if healthy(u)})


class EndpointPool:
    def __init__(self, urls: list[str]):
        if not urls:
            raise RuntimeError("no healthy endpoints")
        self.urls = list(urls)
        self._q: queue.Queue[str] = queue.Queue()
        for u in self.urls:
            self._q.put(u)

    def acquire(self) -> str:
        return self._q.get()

    def release(self, url: str) -> None:
        self._q.put(url)
