#!/usr/bin/env python3
"""Gate v8 rescue VLM scores for the production workspace <W> (CPU client; run on a GPU node next to the server,
launcher scripts/dataset/prod/motion_vlm.sh). Only attempts the gate leaves ``pending_motion_vlm`` are judged:
rejected by the motion check alone, outside the applicability boundary (release/gate.py DEFAULT_V8_RESCUE).

    list   <W>/motion_vlm/jobs.jsonl: every pending attempt of the motion_v8_queue.py sets
    run    <W>/motion_vlm/<run>/<unit>.json {"p_same_motion", ...}; resumable (finished units are skipped). A failed
           request leaves no file (the unit stays pending; a re-run retries it); an unreadable video writes
           <W>/motion_vlm/_errors/<run>/<unit>.txt (skipped unless --retry-errors). Each call appends its wall time
           and server count to <W>/motion_vlm/runs.jsonl (GPU-hours in v8_stats.py).
    status pending / done / errors

    python scripts/dataset/motion_vlm_rescue.py list --root <W>
    python scripts/dataset/motion_vlm_rescue.py run --root <W> --urls http://127.0.0.1:18761/v1 --workers 8
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion_v8_queue import SETS, manifest_units  # noqa: E402
from manyworlds.release.gate import evaluate  # noqa: E402


def gate(root: Path, run: str, unit: str, family: str):
    return evaluate(run, unit, family, extra_score_dirs=(root / "scores",), require_view=True, require_edit=True,
                    motion="v8", motion_dirs=(root / "motion_v8",), motion_vlm_dirs=(root / "motion_vlm",))


def save_json(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, path)


def cmd_list(args) -> int:
    root = Path(args.root)
    out = root / "motion_vlm"
    cand = []
    for name, (man, runs, _) in SETS.items():
        if args.sets and name not in args.sets or not (root / man).exists():
            continue
        cand += [(name, run, u, fam) for u, fam in manifest_units(root / man) for run in runs]

    def one(c):
        name, run, unit, fam = c
        if not (root / "generations" / run / unit / "generation.json").exists():
            return None
        res = gate(root, run, unit, fam)
        return (name, res.sources.get("motion_rescue"), {"run": run, "unit": unit, "family": fam})

    with ThreadPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(one, cand) if r is not None]
    todo = [r[2] for r in rows if r[1] == "pending_motion_vlm"]
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"jobs.jsonl.{os.getpid()}.tmp"
    tmp.write_text("".join(json.dumps(j) + "\n" for j in todo))
    os.replace(tmp, out / "jobs.jsonl")
    summ = {"attempts": len(rows), "pending": len(todo), "built": time.strftime("%F %T"),
            "by_set": {f"{n}/{p}": c for (n, p), c in sorted(collections.Counter((r[0], str(r[1])) for r in rows).items())}}
    save_json(out / "jobs_summary.json", summ)
    print(f"[vlm] {len(todo)} pending of {len(rows)} attempts -> {out / 'jobs.jsonl'}", flush=True)
    return 0


def jobs(root: Path, path: str | None = None) -> list[dict]:
    f = Path(path) if path else root / "motion_vlm" / "jobs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def cmd_run(args) -> int:
    import requests

    from manyworlds.bench.metrics import motion_vlm as V

    root = Path(args.root)
    out = root / "motion_vlm"
    todo = [j for j in jobs(root, args.jobs) if not (out / j["run"] / f"{j['unit']}.json").exists()
            and (args.retry_errors or not (out / "_errors" / j["run"] / f"{j['unit']}.txt").exists())]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[vlm] {len(todo)} to judge on {args.urls}", flush=True)
    t0 = time.time()
    cnt = collections.Counter()
    lock = threading.Lock()
    local = threading.local()

    def one(k_job):
        k, j = k_job
        if (out / "STOP").exists():
            return "stopped"
        if not hasattr(local, "sess"):
            local.sess = requests.Session()
            local.sess.trust_env = False
        url = args.urls[k % len(args.urls)]
        t = time.time()
        try:
            imgs = V.images(*V.videos(root, j["run"], j["unit"]))
            if not imgs:
                raise RuntimeError("no frames read")
        except Exception:  # noqa: BLE001
            err = out / "_errors" / j["run"] / f"{j['unit']}.txt"
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(f"{socket.gethostname()} {os.getpid()}\n{traceback.format_exc()}")
            return "error"
        p = V.ask(local.sess, url, imgs)
        if p is None:
            return "request_failed"
        save_json(out / j["run"] / f"{j['unit']}.json",
                  {"run": j["run"], "unit": j["unit"], "p_same_motion": p, "n_img": len(imgs), "model": V.MODEL,
                   "rev": V.REV, "url": url, "host": socket.gethostname(), "t_s": round(time.time() - t, 2)})
        return "ok"

    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, enumerate(todo))):
            with lock:
                cnt[r] += 1
            if i % 200 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"[vlm] {i + 1}/{len(todo)} {dict(cnt)} {el / 60:.1f} min "
                      f"({(i + 1) / max(el, 1e-9) * 3600:.0f}/h)", flush=True)
    rec = {"start": t0, "end": time.time(), "n_servers": len(args.urls), "urls": args.urls, "counts": dict(cnt),
           "host": socket.gethostname()}
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[vlm] done {dict(cnt)} in {(rec['end'] - t0) / 60:.1f} min", flush=True)
    return 0 if not cnt["request_failed"] else 3


def cmd_status(args) -> int:
    root = Path(args.root)
    out = root / "motion_vlm"
    js = jobs(root, args.jobs)
    done = sum((out / j["run"] / f"{j['unit']}.json").exists() for j in js)
    errs = sum((out / "_errors" / j["run"] / f"{j['unit']}.txt").exists() for j in js)
    print(f"[vlm] jobs {len(js)} done {done} errors {errs} left {len(js) - done - errs}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "status"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--sets", nargs="*", default=None, help="list: subset of motion_v8_queue.SETS (default all)")
    ap.add_argument("--urls", nargs="+", default=[], help="run: vLLM base URLs (requests are spread round-robin)")
    ap.add_argument("--workers", type=int, default=32, help="list: gate threads; run: concurrent requests")
    ap.add_argument("--jobs", default=None, help="run/status: job list instead of <W>/motion_vlm/jobs.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="run: at most this many units")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run" and not args.urls:
        ap.error("run needs --urls")
    return {"list": cmd_list, "run": cmd_run, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
