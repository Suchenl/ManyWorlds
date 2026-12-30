#!/usr/bin/env python
"""Submit one H3 Ref2VA job per route (direct / visual_action) for one source action.

Prompts are rendered from the action-preserving template; each job directory keeps
prompt.txt, target_prompt.txt, job.json (request, endpoint, timing, server summary)
and the generated video. Idle resident servers are preferred; routes run concurrently.

  PYTHONPATH=src python scripts/h3_submit_routes.py --video-inputs <video_inputs.json> \
      --target-id light_golden --seed 7 --out-dir <exp>/generation
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

from manyworlds.experiments.backends import H3HTTPBackend, render_prompt
from manyworlds.experiments.manifest import BackboneConfig, GenerationConfig
from manyworlds.experiments.pool import discover_endpoints

ROUTE_KEYS = {"direct": "direct_motion_reference", "visual_action": "visual_action_motion_reference"}


def server_load(url: str) -> tuple[bool, int]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url.rstrip("/") + "/health", timeout=5) as r:
        h = json.loads(r.read().decode("utf-8"))
    return bool(h.get("busy")), int(h.get("jobs", 0))


def pick_endpoints(spec: str, n: int) -> list[str]:
    ranked = []
    for u in discover_endpoints(spec):
        try:
            busy, jobs = server_load(u)
        except Exception:  # noqa: BLE001
            continue
        ranked.append((busy, jobs, u))
    ranked.sort()
    if len(ranked) < n:
        raise RuntimeError(f"only {len(ranked)} healthy endpoints")
    return [u for _, _, u in ranked[:n]]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--video-inputs", required=True)
    p.add_argument("--task-text", default=None, help="defaults to video_inputs lang")
    p.add_argument("--targets", default="configs/experiments/targets_core_v1.jsonl")
    p.add_argument("--target-id", required=True)
    p.add_argument("--template", default="configs/experiments/action_preserving_prompt_h3_v2.txt")
    p.add_argument("--routes", default="direct,visual_action")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--endpoints", default="outputs/h3_servers")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    vi = json.loads(Path(args.video_inputs).read_text(encoding="utf-8"))
    target = next(json.loads(x) for x in Path(args.targets).read_text(encoding="utf-8").splitlines()
                  if x.strip() and json.loads(x)["target_id"] == args.target_id)
    task_text = args.task_text or vi.get("lang", "")
    template = Path(args.template).read_text(encoding="utf-8")
    routes = [r for r in args.routes.split(",") if r]
    endpoints = pick_endpoints(args.endpoints, len(routes))
    gen = GenerationConfig(height=args.height, width=args.width, num_frames=args.num_frames, steps=args.steps)

    results: dict[str, dict] = {}

    def run(route: str, url: str) -> None:
        job = Path(args.out_dir) / f"{vi['source_action_id']}__{args.target_id}" / route / f"seed_{args.seed:06d}"
        job.mkdir(parents=True, exist_ok=True)
        prompt = render_prompt(template, route=route, target_prompt=target["target_prompt"], task_text=task_text)
        (job / "prompt.txt").write_text(prompt, encoding="utf-8")
        (job / "target_prompt.txt").write_text(target["target_prompt"], encoding="utf-8")
        meta = {
            "route": route, "endpoint": url, "seed": args.seed, "target": target, "task_text": task_text,
            "motion_reference": vi[ROUTE_KEYS[route]], "template": args.template,
            "request": {"height": args.height, "width": args.width, "num_frames": args.num_frames,
                        "steps": args.steps, "picture_refs": [], "video_refs": []},
            "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        t0 = time.time()
        try:
            backend = H3HTTPBackend(BackboneConfig(name="minimax_h3_full", backend="h3_http", endpoint=url), gen)
            resp = backend.generate(motion_reference=vi[ROUTE_KEYS[route]], picture_refs=[], prompt=prompt,
                                    output_path=job / "generated.mp4", seed=args.seed, endpoint=url)
            meta.update(response=resp, ok=bool(resp.get("output_path")) and not resp.get("error"))
        except Exception as exc:  # noqa: BLE001
            meta.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        meta["wall_sec"] = time.time() - t0
        (job / "job.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        results[route] = {"ok": meta["ok"], "job_dir": str(job), "wall_sec": meta["wall_sec"],
                          "error": meta.get("error") or (meta.get("response") or {}).get("error")}
        print(json.dumps({route: results[route]}), flush=True)

    threads = [threading.Thread(target=run, args=(r, u)) for r, u in zip(routes, endpoints)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = Path(args.out_dir) / "submissions.json"
    prev = json.loads(out.read_text()) if out.exists() else []
    prev.append({"source_action_id": vi["source_action_id"], "target_id": args.target_id, "seed": args.seed,
                 "results": results})
    out.write_text(json.dumps(prev, indent=1))
    return 0 if all(r["ok"] for r in results.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
