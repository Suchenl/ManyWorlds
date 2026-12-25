#!/usr/bin/env python
"""POST a Ref2VA job to a resident MiniMax-H3 server. Same flags as the one-shot CLI."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--server", default=os.environ.get("H3_SERVER_URL"), help="http://host:port")
    p.add_argument("--robot-rgb-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt-file", default=None)
    p.add_argument("--picture", default=None)
    p.add_argument("--picture-ref", action="append", default=[], help="Additional image reference; repeatable.")
    p.add_argument("--video-ref", action="append", default=[], help="Additional video/frame-directory reference; repeatable.")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not args.server:
        print("H3_SERVER_URL / --server required", file=sys.stderr)
        return 2
    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt or not str(prompt).strip():
        print("prompt must be non-empty", file=sys.stderr)
        return 2
    body = {
        "robot_rgb_dir": str(Path(args.robot_rgb_dir).resolve()),
        "out": str(Path(args.out).resolve()),
        "prompt": prompt,
        "picture": str(Path(args.picture).resolve()) if args.picture else None,
        "picture_refs": [str(Path(x).resolve()) for x in args.picture_ref],
        "video_refs": [str(Path(x).resolve()) for x in args.video_ref],
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "seed": args.seed,
    }
    url = args.server.rstrip("/") + "/v1/ref2va"
    print(f"[h3-client] POST {url} seed={args.seed} steps={args.steps}", flush=True)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=7200) as resp:
            summary = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"[h3-client] HTTP {exc.code}: {detail}", file=sys.stderr)
        return 2
    print("REF2VA_SUMMARY", json.dumps({k: summary.get(k) for k in ("error", "elapsed_sec", "output_path", "frames")}))
    print("REF2VA", "PASS" if summary.get("output_path") and not summary.get("error") else "FAIL")
    return 0 if summary.get("output_path") and not summary.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
