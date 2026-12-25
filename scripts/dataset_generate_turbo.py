#!/usr/bin/env python3
"""Dataset production worker: H3 turbo (4-step LoRA, in-process) over a requests manifest. Remote GPU only.

One process per GPU (two OOM). Workers on any number of nodes share one queue: a unit is claimed by creating
``<out-root>/_claims/<run>/<unit_id>`` (atomic mkdir on the shared FS); a claim older than --stale-min whose unit
has no finished generation is taken over. Same template / resolution / frame count / seed as the bench h3_sv run;
only steps=4 and the turbo LoRA differ (validated in outputs/bench/generations/_ab_h3_turbo/report.md).

Per unit: generations/<run>/<source_id>__<request_id>/{generation.json, output.mp4, output_canonical.mp4,
canonical.json}; generation.json ``extra`` carries the manifest's family / variant / fidelity_question /
request_source (manyworlds.dataset.requests.generation_extra), which the W1 scorer and the release gate read.

    tgpu --ip <ip> bash -lc 'cd <repo> && for g in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$g \
      PYTHONPATH=$DSS:src setsid nohup <helios python> scripts/dataset_generate_turbo.py \
      --manifest outputs/dataset/requests.jsonl > outputs/dataset/logs/gen_$(hostname)_$g.out 2>&1 & done'
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.models import load_models_config  # noqa: E402
from manyworlds.bench.models.canonical import canonicalize_unit  # noqa: E402
from manyworlds.bench.models.h3 import H3Generator  # noqa: E402
from manyworlds.bench.schema import SourceRecord  # noqa: E402
from manyworlds.dataset.requests import edit_request, generation_extra  # noqa: E402

DATASET = REPO / "outputs" / "dataset"
MAX_ATTEMPTS = 3


def done(d: Path) -> bool:
    g = d / "generation.json"
    try:
        rec = json.loads(g.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return rec.get("status") == "ok" and (d / "output.mp4").exists() and (d / "canonical.json").exists()


def claim(claims: Path, unit: str, stale_s: float) -> bool:
    c = claims / unit
    try:
        c.mkdir(parents=True)
    except FileExistsError:
        try:
            age = time.time() - c.stat().st_mtime
        except FileNotFoundError:
            return False
        if age < stale_s or len(list(c.glob("attempt_*"))) >= MAX_ATTEMPTS:
            return False
        os.utime(c)  # take over a stale claim; a racing taker loses only a duplicate generation
    (c / f"attempt_{len(list(c.glob('attempt_*')))}").touch()
    (c / "owner").write_text(f"{socket.gethostname()} pid={os.getpid()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                             f"t={time.strftime('%F %T')}\n")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="requests manifest from scripts/dataset/assign_requests.py")
    ap.add_argument("--run", default="h3_sv_turbo")
    ap.add_argument("--sources-root", default=str(DATASET / "sources"))
    ap.add_argument("--out-root", default=str(DATASET / "generations"))
    ap.add_argument("--stale-min", type=float, default=90, help="claim age after which another worker may retry")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many units (0 = until the queue is empty)")
    ap.add_argument("--full", action="store_true", help="official 40 steps, no LoRA (A/B reference only)")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the h3_sv seed (gate-reject retries: --run h3_sv_turbo_s<k> --seed 42+k)")
    ap.add_argument("--follow", type=float, default=0,
                    help="minutes to keep re-reading a growing manifest once the queue is empty (0 = exit); "
                         "<out-root>/_claims/STOP_<run> ends followers")
    args = ap.parse_args()

    def read_rows():
        rows = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
        rows = [r for r in rows if not r.get("skip")]
        random.Random(f"{socket.gethostname()}-{os.getpid()}").shuffle(rows)  # spread workers over the queue
        return rows

    rows = read_rows()
    out_root, sources_root = Path(args.out_root), Path(args.sources_root)
    claims = out_root / "_claims" / args.run

    import torch

    from manyworlds.video_prior.h3_ref2va import TURBO_LORA_DEFAULT, load_pipeline, run_ref2va_job

    config = load_models_config()
    cfg = copy.deepcopy(config["runs"]["h3_sv"])
    steps, lora = (40, None) if args.full else (4, str(TURBO_LORA_DEFAULT))
    cfg.update(steps=steps, variant="full" if args.full else "turbo")
    if args.seed is not None:
        cfg["seed"] = args.seed
    config["runs"][args.run] = cfg
    t0 = time.time()
    pipe, audit, vram = load_pipeline(lora=lora, lora_alpha=8.0)
    print(f"[gen] {socket.gethostname()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} loaded in {time.time() - t0:.0f}s, "
          f"{len(rows)} manifest units", flush=True)

    class LocalTurbo(H3Generator):
        def prepare(self, source, request, out_dir):
            job, fields = super().prepare(source, request, out_dir)
            if lora:
                fields["extra"]["checkpoint"] = "MiniMax-H3 Ref2VA + turbo 4-step LoRA v0.1 (alpha 8)"
            return job, fields

        def execute(self, job, endpoint):
            t = time.perf_counter()
            res = run_ref2va_job(pipe, robot_rgb_dir=job["robot_rgb_dir"], out=job["out"], prompt=job["prompt"],
                                 picture_refs=job["picture_refs"], video_refs=job["video_refs"], height=job["height"],
                                 width=job["width"], num_frames=job["num_frames"], steps=job["steps"], seed=job["seed"],
                                 lora=lora, lora_alpha=8.0, lora_audit=audit, vram_config=vram)
            if res.get("error"):
                raise RuntimeError(res["error"])
            res["wall_s"] = round(time.perf_counter() - t, 2)
            return res

    gen = LocalTurbo(args.run, cfg, config["prompts"], config_version="models_v1+dataset_turbo")
    n = {"ok": 0, "failed": 0}

    def work(rows) -> int:
        tried = 0
        for row in rows:
            unit = f"{row['source_id']}__{row['request_id']}"
            d = out_root / args.run / unit
            if done(d) or not claim(claims, unit, args.stale_min * 60):
                continue
            tried += 1
            try:
                src = SourceRecord(**json.loads((sources_root / row["source_id"] / "source.json").read_text()))
                rec = gen.generate(src, edit_request(row), gen.track, d, endpoint="local")
                g = d / "generation.json"
                rd = json.loads(g.read_text())
                rd["extra"].update(generation_extra(row), unit_id=row["unit_id"], steps=steps,
                                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
                g.write_text(json.dumps(rd, indent=1, ensure_ascii=False) + "\n")
                if rec.status == "ok":
                    canonicalize_unit(d, sources_root)
                    n["ok"] += 1
                else:
                    n["failed"] += 1
                print(f"[gen] {rec.status} {unit} {rec.seconds}s", flush=True)
            except Exception as e:  # noqa: BLE001 - leave the claim; it goes stale and another worker retries
                n["failed"] += 1
                print(f"[gen] FAILED {unit}: {type(e).__name__}: {str(e)[-300:]}", flush=True)
            if args.limit and n["ok"] + n["failed"] >= args.limit:
                break
        return tried

    stop = out_root / "_claims" / f"STOP_{args.run}"
    idle_since = None
    while True:
        if work(rows):
            idle_since = None
        if not args.follow or stop.exists() or (args.limit and n["ok"] + n["failed"] >= args.limit):
            break
        idle_since = idle_since or time.time()
        if time.time() - idle_since > args.follow * 60:
            break
        time.sleep(60)
        rows = read_rows()
    print(f"[gen] exit ok={n['ok']} failed={n['failed']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
