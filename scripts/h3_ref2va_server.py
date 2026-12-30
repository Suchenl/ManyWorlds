#!/usr/bin/env python
"""Resident MiniMax-H3 Ref2VA HTTP server. Load weights once; jobs reuse the GPU pipe."""
from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]


class Ref2VARequest(BaseModel):
    robot_rgb_dir: str
    out: str
    prompt: str | None = None
    prompt_file: str | None = None
    picture: str | None = None
    picture_refs: list[str] = Field(default_factory=list)
    video_refs: list[str] = Field(default_factory=list)
    height: int = 480
    width: int = 640
    num_frames: int = 124
    steps: int | None = None
    seed: int = 42


def _prompt_from_req(req: Ref2VARequest) -> str:
    if req.prompt_file:
        return Path(req.prompt_file).read_text(encoding="utf-8")
    if req.prompt is not None:
        return req.prompt
    raise HTTPException(status_code=400, detail="prompt or prompt_file required")


def _finished(out: str) -> dict | None:
    summary = Path(out).with_suffix(".json")
    if Path(out).exists() and summary.exists():
        try:
            return {**json.loads(summary.read_text(encoding="utf-8")), "cached": True}
        except (OSError, json.JSONDecodeError):
            return None
    return None


def build_app(pipe, *, variant: str, lora: str | None, lora_alpha: float | None, lora_audit, vram_config, default_steps: int) -> FastAPI:
    app = FastAPI(title=f"MiniMax-H3 Ref2VA ({variant})")
    lock = threading.Lock()
    started = time.time()
    jobs = 0

    @app.get("/health")
    def health():
        return {"ok": True, "variant": variant, "busy": lock.locked(), "jobs": jobs, "uptime_sec": round(time.time() - started, 1)}

    @app.get("/info")
    def info():
        return {
            "ok": True,
            "variant": variant,
            "lora": lora,
            "lora_alpha": lora_alpha,
            "lora_audit": lora_audit,
            "vram_config": vram_config,
            "default_steps": default_steps,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "busy": lock.locked(),
            "jobs": jobs,
        }

    @app.post("/v1/ref2va")
    def ref2va(req: Ref2VARequest):
        nonlocal jobs
        prompt = _prompt_from_req(req)
        steps = int(req.steps if req.steps is not None else default_steps)
        from manyworlds.video_prior.h3_ref2va import run_ref2va_job

        # Requests from a restarted client stay queued on the lock; if the same
        # output was finished meanwhile, return it instead of recomputing.
        cached = _finished(req.out)
        if cached is not None:
            return cached
        lock.acquire()
        try:
            cached = _finished(req.out)
            if cached is not None:
                return cached
            jobs += 1
            summary = run_ref2va_job(
                pipe,
                robot_rgb_dir=req.robot_rgb_dir,
                out=req.out,
                prompt=prompt,
                picture=req.picture,
                picture_refs=req.picture_refs,
                video_refs=req.video_refs,
                height=req.height,
                width=req.width,
                num_frames=req.num_frames,
                steps=steps,
                seed=req.seed,
                lora=lora,
                lora_alpha=lora_alpha,
                lora_audit=lora_audit,
                vram_config=vram_config,
            )
            if summary.get("error"):
                raise HTTPException(status_code=500, detail=summary["error"])
            return summary
        finally:
            lock.release()

    return app


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--variant", choices=("full", "turbo"), required=True)
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--lora", default=None)
    p.add_argument("--lora-alpha", type=float, default=8.0)
    p.add_argument("--endpoint-file", default=None, help="Write host:port JSON after bind.")
    args = p.parse_args()

    from manyworlds.video_prior.h3_ref2va import TURBO_LORA_DEFAULT, load_pipeline

    lora = args.lora
    if args.variant == "turbo" and not lora:
        lora = str(TURBO_LORA_DEFAULT)
    default_steps = 4 if args.variant == "turbo" else 40
    print(f"[h3-server] loading variant={args.variant} lora={lora}", flush=True)
    t0 = time.time()
    pipe, lora_audit, vram = load_pipeline(cpu_offload=args.cpu_offload, lora=lora, lora_alpha=args.lora_alpha)
    print(f"[h3-server] loaded in {time.time() - t0:.1f}s", flush=True)

    if args.endpoint_file:
        path = Path(args.endpoint_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant": args.variant,
            "url": f"http://{socket.gethostname()}:{args.port}",
            "bind": f"{args.host}:{args.port}",
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "lora": lora,
            "default_steps": default_steps,
            "pid": os.getpid(),
            "host": socket.gethostname(),
        }
        # Prefer reachable IP if hostname is not enough.
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.connect(("8.8.8.8", 80))
            ip = probe.getsockname()[0]
            probe.close()
            payload["url"] = f"http://{ip}:{args.port}"
        except Exception:
            pass
        path.write_text(json.dumps(payload, indent=2))
        print("[h3-server] endpoint", payload["url"], flush=True)

    app = build_app(
        pipe,
        variant=args.variant,
        lora=lora,
        lora_alpha=(args.lora_alpha if lora else None),
        lora_audit=lora_audit,
        vram_config=vram,
        default_steps=default_steps,
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=3600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
