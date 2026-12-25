"""Multi-connection Hugging Face downloader.

Per-connection bandwidth through the dev-machine proxy is ~1 MB/s, so each file
is fetched as many parallel HTTP range requests and written in place.
Gated repos need HF_TOKEN; HF_ENDPOINT switches to a mirror.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
CHUNK = 32 * 1024 * 1024


def _headers(url: str) -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token and url.startswith(HF) else {}


def _open(url: str, headers: dict[str, str] | None = None, method: str | None = None):
    req = urllib.request.Request(url, headers={**_headers(url), **(headers or {})}, method=method)
    return urllib.request.urlopen(req, timeout=120)


def list_files(repo: str, repo_type: str = "model") -> list[dict]:
    kind = "datasets" if repo_type == "dataset" else "models"
    url, items = f"{HF}/api/{kind}/{repo}/tree/main?recursive=true", []
    while url:
        with _open(url) as r:
            items += json.load(r)
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        url = nxt.group(1) if nxt else None
    return [
        {"path": x["path"], "size": int(x.get("lfs", {}).get("size", x.get("size", 0)))}
        for x in items
        if x["type"] == "file"
    ]


def _fetch_range(url: str, fd: int, start: int, end: int, retries: int = 20) -> None:
    pos = start
    for attempt in range(retries):
        try:
            with _open(url, {"Range": f"bytes={pos}-{end}"}) as r:
                while buf := r.read(1 << 20):
                    os.pwrite(fd, buf, pos)
                    pos += len(buf)
            if pos > end:
                return
        except Exception:
            time.sleep(min(30, 2 * (attempt + 1)))
    raise RuntimeError(f"range {start}-{end} failed at {pos}")


def _download(url: str, size: int, dst: Path, pool: ThreadPoolExecutor, label: str) -> Path:
    if dst.exists() and dst.stat().st_size == size:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    t0 = time.time()
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, size)
        spans = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
        for f in [pool.submit(_fetch_range, url, fd, s, e) for s, e in spans]:
            f.result()
    finally:
        os.close(fd)
    os.replace(part, dst)
    mb = size / 1e6
    print(f"done {label} {mb:.0f}MB {mb / max(time.time() - t0, 1e-3):.1f}MB/s", flush=True)
    return dst


def download_file(repo: str, repo_type: str, item: dict, out_root: Path, pool: ThreadPoolExecutor) -> Path:
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"{HF}/{prefix}{repo}/resolve/main/{item['path']}"
    return _download(url, item["size"], out_root / item["path"], pool, f"{repo}/{item['path']}")


def download_url(url: str, dst: str | Path, connections: int = 24) -> Path:
    with _open(url, method="HEAD") as r:
        size = int(r.headers["Content-Length"])
    with ThreadPoolExecutor(connections) as pool:
        return _download(url, size, Path(dst), pool, url)


def snapshot(
    repo: str,
    out_dir: str | Path,
    *,
    repo_type: str = "model",
    include: tuple[str, ...] = ("*",),
    exclude: tuple[str, ...] = (),
    connections: int = 24,
) -> list[Path]:
    files = [
        x for x in list_files(repo, repo_type)
        if any(fnmatch.fnmatch(x["path"], p) for p in include)
        and not any(fnmatch.fnmatch(x["path"], p) for p in exclude)
    ]
    files.sort(key=lambda x: x["size"])
    with ThreadPoolExecutor(connections) as pool:
        return [download_file(repo, repo_type, x, Path(out_dir), pool) for x in files]
