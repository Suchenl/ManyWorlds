#!/usr/bin/env python
"""Run matched Direct-Edit vs Visual-Action experiments from one manifest.

Jobs for h3_http backbones are fanned out over an endpoint pool (one in-flight
job per resident server); command backbones (e.g. Kling) run with a bounded
number of concurrent subprocesses.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from manyworlds.experiments.backends import make_backend, render_prompt
from manyworlds.experiments.manifest import (
    dump_expanded_jobs,
    load_manifest,
    validate_manifest,
)
from manyworlds.experiments.pool import EndpointPool, discover_endpoints

_print_lock = threading.Lock()


def _write_json(path: Path, payload: dict) -> None:
    """Atomic write: a runner killed mid-write must not leave a truncated result.json."""
    # Unique per writer: a forward and a --reverse runner may record the same job concurrently.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _log(payload: dict) -> None:
    with _print_lock:
        print(json.dumps(payload, ensure_ascii=False), flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--backbone", action="append", default=[])
    p.add_argument("--case", action="append", default=[])
    p.add_argument("--route", choices=("direct", "visual_action"), action="append", default=[])
    p.add_argument("--seed", type=int, action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-paths", action="store_true")
    p.add_argument(
        "--endpoint-pool",
        default="",
        help="h3_http endpoints: dir of server endpoint JSONs, URL-list file, or comma list. "
        "Overrides the manifest endpoint and runs one job per healthy server.",
    )
    p.add_argument("--command-workers", type=int, default=4)
    p.add_argument("--reverse", action="store_true",
                   help="process jobs from the end; lets a second runner on extra servers share a queue")
    args = p.parse_args()

    manifest = load_manifest(args.manifest)
    validate_manifest(manifest, check_paths=args.check_paths)
    template = Path(manifest.prompt_template).read_text(encoding="utf-8")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = dump_expanded_jobs(manifest)
    (out_root / "expanded_jobs.json").write_text(
        json.dumps(jobs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    backbones = {b.name: b for b in manifest.backbones}
    cases = {c.case_id: c for c in manifest.cases}

    def selected(job: dict) -> bool:
        return (
            (not args.backbone or job["backbone"] in args.backbone)
            and (not args.case or job["case_id"] in args.case)
            and (not args.route or job["route"] in args.route)
            and (not args.seed or int(job["seed"]) in args.seed)
        )

    todo: list[tuple[dict, Path]] = []
    for job in filter(selected, jobs):
        case = cases[job["case_id"]]
        run_dir = (
            out_root / job["backbone"] / case.case_id / job["route"] / f"seed_{int(job['seed']):06d}"
        )
        result_path = run_dir / "result.json"
        if args.resume and result_path.exists():
            try:
                old = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                old = {}  # truncated by a killed runner; treat as not recorded
            if old.get("status") == "success" and (run_dir / "generated.mp4").exists():
                continue
        # Command adapters write generated.mp4.json; the H3 server writes generated.json last.
        provider_meta = next(
            (x for x in (run_dir / "generated.mp4.json", run_dir / "generated.json") if x.exists()), None
        )
        if args.resume and (run_dir / "generated.mp4").exists() and provider_meta is not None:
            # Paid generation finished but the runner died before recording it.
            recovered = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
            recovered.update(
                status="success",
                output_path=str(run_dir / "generated.mp4"),
                provider=json.loads(provider_meta.read_text(encoding="utf-8")),
                recovered_without_runner_result=True,
            )
            _write_json(result_path, recovered)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt = render_prompt(
            template,
            route=job["route"],
            target_prompt=case.target_prompt,
            task_text=str(case.metadata.get("lang", "")),
        )
        (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        run_meta = {
            **job,
            "source_video": case.source_video,
            "visual_action": case.visual_action,
            "picture_refs": list(case.picture_refs),
            "case_metadata": case.metadata,
        }
        (run_dir / "job.json").write_text(
            json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if args.dry_run:
            _write_json(result_path, {"status": "dry_run", **run_meta})
            continue
        todo.append((run_meta, run_dir))

    if args.dry_run:
        _log({"dry_run": True, "jobs": len(list(filter(selected, jobs))), "out_dir": str(out_root)})
        return 0

    pools: dict[str, EndpointPool] = {}
    for name, cfg in backbones.items():
        if cfg.backend == "h3_http" and any(m["backbone"] == name for m, _ in todo):
            urls = discover_endpoints(args.endpoint_pool) if args.endpoint_pool else [cfg.endpoint]
            pools[name] = EndpointPool([u for u in urls if u])
            _log({"backbone": name, "endpoints": len(pools[name].urls)})
    failures = 0
    fail_lock = threading.Lock()

    def run_one(run_meta: dict, run_dir: Path) -> None:
        nonlocal failures
        cfg = backbones[run_meta["backbone"]]
        backend = make_backend(cfg, manifest.generation)
        pool = pools.get(run_meta["backbone"])
        output_path = run_dir / "generated.mp4"
        if args.resume and output_path.exists() and (run_dir / "generated.json").exists():
            # Another runner (e.g. --reverse on extra servers) finished this job meanwhile.
            recovered = {"status": "success", **run_meta, "output_path": str(output_path),
                         "provider": json.loads((run_dir / "generated.json").read_text(encoding="utf-8"))}
            _write_json(run_dir / "result.json", recovered)
            return
        endpoint = pool.acquire() if pool else None
        try:
            provider = backend.generate(
                motion_reference=run_meta["motion_reference"],
                picture_refs=list(run_meta["picture_refs"]),
                prompt=(run_dir / "prompt.txt").read_text(encoding="utf-8"),
                output_path=output_path,
                seed=int(run_meta["seed"]),
                endpoint=endpoint,
                context={
                    "source_video": run_meta["source_video"],
                    "target_prompt": run_meta["target_prompt"],
                    "route": run_meta["route"],
                    "case_id": run_meta["case_id"],
                    # Full-length (policy) sources carry their own H3-valid padded length.
                    "num_frames": (
                        len(run_meta["case_metadata"]["frame_indices"])
                        if run_meta["case_metadata"].get("full_length") else None
                    ),
                },
            )
            result = {"status": "success", **run_meta, "output_path": str(output_path), "provider": provider}
        except Exception as exc:
            with fail_lock:
                failures += 1
            result = {
                "status": "failed",
                **run_meta,
                "output_path": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        finally:
            if pool is not None:
                pool.release(endpoint)
        _write_json(run_dir / "result.json", result)
        _log({k: run_meta[k] for k in ("backbone", "case_id", "route", "seed")} | {"status": result["status"]})

    executors = {
        name: ThreadPoolExecutor(
            max_workers=len(pools[name].urls) if name in pools else max(1, args.command_workers)
        )
        for name in {m["backbone"] for m, _ in todo}
    }
    if args.reverse:
        todo.reverse()
    futures = [executors[m["backbone"]].submit(run_one, m, d) for m, d in todo]
    for f in futures:
        f.result()
    for ex in executors.values():
        ex.shutdown()

    _log({"ran": len(todo), "failures": failures, "out_dir": str(out_root)})
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
