"""Resident GPU server for one UniRobo-Bench backend (stdlib HTTP, works in every model env).

  python -m manyworlds.bench.models.server --backend wan_vace --port 18300

Loads the backend once, then serves one job at a time:
  GET  /health       {"ok", "backend", "busy", "jobs"}
  POST /v1/generate  {"job": {...}} -> backend.run(job) (+host/gpu metadata)
Never start this on the Cursor host; use scripts/bench_serve_model.sh through tgpu.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import BACKENDS, load_symbol
from .base import SERVERS_ROOT, endpoint_payload


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--endpoint-dir", default=None)
    p.add_argument("--backend-kwargs", default="{}", help="JSON kwargs for the backend constructor")
    args = p.parse_args()

    t0 = time.time()
    print(f"[bench-server] loading {args.backend}", flush=True)
    backend = load_symbol(BACKENDS[args.backend])(**json.loads(args.backend_kwargs))
    print(f"[bench-server] loaded {args.backend} in {time.time() - t0:.1f}s", flush=True)
    lock = threading.Lock()
    state = {"jobs": 0, "started": time.time()}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("/health", "/info"):
                self._send(200, {"ok": True, "backend": args.backend, "busy": lock.locked(), "jobs": state["jobs"],
                                 "uptime_sec": round(time.time() - state["started"], 1), "host": socket.gethostname(),
                                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                 "checkpoint": getattr(backend, "checkpoint", None)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/generate":
                self._send(404, {"error": "not found"})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            job = body.get("job") or {}
            out = Path(job.get("out", ""))
            meta = out.with_name(out.name + ".server.json") if job.get("out") else None
            with lock:
                if meta is not None and out.exists() and meta.exists():
                    self._send(200, {**json.loads(meta.read_text()), "cached": True})
                    return
                state["jobs"] += 1
                try:
                    result = backend.run(job) or {}
                    result.update(host=socket.gethostname(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                  backend=args.backend)
                    if meta is not None:
                        meta.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                    self._send(200, result)
                except Exception as exc:
                    traceback.print_exc()
                    self._send(500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})

        def log_message(self, fmt, *a):
            print(f"[bench-server] {self.address_string()} {fmt % a}", flush=True)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    end_dir = Path(args.endpoint_dir or SERVERS_ROOT / args.backend)
    end_dir.mkdir(parents=True, exist_ok=True)
    payload = endpoint_payload(args.backend, args.port, checkpoint=getattr(backend, "checkpoint", None))
    end_file = end_dir / f"{payload['url'].split('//')[1].replace(':', '_')}.json"
    end_file.write_text(json.dumps(payload, indent=2))
    print("[bench-server] endpoint", payload["url"], "->", end_file, flush=True)

    def _stop(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    # `cmd &` in a non-interactive shell starts with SIGINT ignored, so also accept SIGTERM
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        httpd.serve_forever()
    finally:
        end_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
