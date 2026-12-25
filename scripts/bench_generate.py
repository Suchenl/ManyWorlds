#!/usr/bin/env python3
"""Batch UniRobo-Bench generation: assignments x runs -> generations/<run>/<source>__<request>/.

Runs on a CPU host and only builds jobs and talks HTTP; all inference is on resident remote
servers (scripts/h3_serve.sh, scripts/bench_serve_model.sh). Resumable: units whose
generation.json is ok (with output) are skipped.

Unit selection and order come from configs/bench/gen_subsets.json (one definition for every run):
capped runs take dense_core (Latin square, 1400) + strength_curve; full runs (H3) all dense; broad
tiers follow the priority there. Order is group, then sha1(source_id__request_id), identical for
all runs, so every finished prefix is a common, balanced set. --gen-subsets none disables this
(smoke tests: all given assignments, sha1 order).

Each run has its own scheduler with one worker per healthy endpoint. With --loop-sec, every
REFRESH_SEC it re-discovers endpoints (new servers join, gone ones leave) and re-scans units, so
inputs that appear later (INPUT_SCHEMA.md: controls, robot-only videos, reference images) are
picked up without a restart: MissingInput units and units recorded as unsupported for lack of a
reference image are re-checked every RECHECK_SEC.

  python scripts/bench_generate.py --runs h3_sv,vace_sv --limit 4
  python scripts/bench_generate.py --assignments outputs/bench/assignments_all.jsonl --runs all --loop-sec 600

Touch <out-root>/_queue/STOP (or --stop-file) to stop after in-flight units. Per-unit progress:
<out-root>/_queue/progress.jsonl; per-run snapshot: _queue/driver_status[_<tag>].json.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.models import Unsupported, make_generator  # noqa: E402
from manyworlds.bench.models.base import (  # noqa: E402
    SERVERS_ROOT, EditedFirstFrame, EndpointPool, HttpClient, discover, load_models_config, unit_dir, with_references,
)
from manyworlds.bench.models.gen_subsets import GEN_SUBSETS, Subsets  # noqa: E402
from manyworlds.bench.paths import BENCH_OUT  # noqa: E402
from manyworlds.bench.schema import EditRequest, SourceRecord, read_jsonl  # noqa: E402

_print_lock = threading.Lock()
RECHECK_SEC = 1800          # MissingInput / unsupported-for-lack-of-input units are re-checked this often
MAX_HARD_FAILS = 3          # other failures per unit per driver process
# Endpoint faults (server gone / HTTP 500, e.g. OOM after another tenant grabbed the GPU) must not burn the queue:
# the endpoint leaves (connection) or pauses (500), and the unit is re-queued up to MAX_ENDPOINT_REQUEUES times.
PAUSE_SEC, MAX_ENDPOINT_REQUEUES = 600, 2
CONN_ERRORS = ("URLError", "Connection refused", "RemoteDisconnected", "ConnectionResetError")


def log(*a) -> None:
    with _print_lock:
        print(*a, flush=True)


def load_source(root: Path, source_id: str) -> SourceRecord:
    return SourceRecord(**json.loads((root / source_id / "source.json").read_text(encoding="utf-8")))


def endpoint_spec(run_cfg: dict, overrides: dict[str, str]) -> str:
    backend = run_cfg["backend"]
    if backend in overrides:
        return overrides[backend]
    if run_cfg.get("endpoint_pool"):
        return str(REPO / run_cfg["endpoint_pool"])
    return str(SERVERS_ROOT / backend)


def read_record(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class RunScheduler:
    def __init__(self, run: str, units: list, ctx: "Context"):
        self.run, self.ctx = run, ctx
        self.cfg = ctx.config["runs"][run]
        needs_eff = "edited_first_frame" in (self.cfg.get("reference_image"), self.cfg.get("conditioning_image"))
        self.gen = make_generator(run, ctx.config, client=ctx.client, edited_first_frame=ctx.eff if needs_eff else None)
        sub = self.cfg.get("subset")          # e.g. the vis ablation: first n units of a tier in the common order
        if sub and sub.get("list"):         # a frozen unit list in gen_subsets.json, e.g. p25_negative
            keep = set(json.loads(Path(ctx.args.gen_subsets).read_text(encoding="utf-8"))[sub["list"]]["units"])
            units = [u for u in units if f"{u[1].source_id}__{u[2].request_id}" in keep]
        elif sub:
            units = [u for u in units if not sub.get("tier") or u[1].tier == sub["tier"]][: int(sub["n"])]
        self.units = [(prio, src, req, unit_dir(ctx.args.out_root, run, src.source_id, req.request_id))
                      for prio, src, req in units]
        self.pool: "Pool | None" = None
        self.heap: list = []
        self.queued: set = set()
        self.done: set = set()
        self.inflight: set = set()
        self.recheck_at: dict = {}
        self.hard: dict = {}
        self.requeues: dict = {}
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()

    def bump(self, k: str) -> None:
        with self.lock:
            self.counts[k] = self.counts.get(k, 0) + 1

    def scan(self) -> int:
        now, added = time.time(), 0
        for i, src, req, d in self.units:
            with self.lock:
                if d in self.done or d in self.queued or d in self.inflight or now < self.recheck_at.get(d, 0):
                    continue
                if self.hard.get(d, 0) >= MAX_HARD_FAILS:
                    continue
            rec = read_record(d / "generation.json")
            if rec:
                st = rec.get("status")
                if st == "ok" and Path(rec.get("output_path", "")).exists():
                    with self.lock:
                        self.done.add(d)
                    continue
                if st == "unsupported":
                    try:
                        self.gen.check(src, with_references(src, req))
                    except Unsupported:
                        self.recheck_at[d] = now + RECHECK_SEC
                        continue
                err = str((rec.get("extra") or {}).get("error") or "")
                if st == "failed" and err.startswith("MissingInput"):
                    t = (d / "generation.json").stat().st_mtime + RECHECK_SEC
                    if t > now:
                        self.recheck_at[d] = t
                        continue
            with self.lock:
                heapq.heappush(self.heap, (i, src, req, d))
                self.queued.add(d)
            added += 1
        return added

    def pop(self):
        with self.lock:
            while self.heap:
                item = heapq.heappop(self.heap)
                self.queued.discard(item[3])
                if item[3] not in self.done:
                    self.inflight.add(item[3])
                    return item
        return None

    def requeue(self, item) -> None:
        with self.lock:
            self.inflight.discard(item[3])
            heapq.heappush(self.heap, item)
            self.queued.add(item[3])

    def finish(self, item) -> None:
        with self.lock:
            self.inflight.discard(item[3])

    def idle(self) -> bool:
        with self.lock:
            return not self.heap and not self.inflight

    def head(self):
        with self.lock:
            return self.heap[0][0] if self.heap else None

    def process(self, item, url: str) -> str | None:
        """Run one unit on url; returns 'left' / 'paused' on an endpoint fault."""
        _prio, src, req, d = item
        try:
            rec = self.gen.generate(src, req, self.gen.track, d, endpoint=url)
        except Exception as exc:  # prepare-time errors (e.g. image-edit server 500) are not the endpoint's
            self.finish(item)
            self.hard[d] = self.hard.get(d, 0) + 1
            self.recheck_at[d] = time.time() + RECHECK_SEC
            self.bump("error")
            log(f"[{self.run}] error {src.source_id}__{req.request_id}: {type(exc).__name__}: {str(exc)[-200:]}")
            return None
        err = str(rec.extra.get("error") or "") if rec.status == "failed" else ""
        fault = ("left" if any(s in err for s in CONN_ERRORS)
                 else "paused" if err.startswith("RuntimeError: HTTP 500") else None)
        if fault:
            log(f"[{self.run}] endpoint {fault} {url}: {err[-160:]}")
            if self.requeues.get(d, 0) < MAX_ENDPOINT_REQUEUES:
                self.requeues[d] = self.requeues.get(d, 0) + 1
                self.bump("requeued")
                self.requeue(item)
            else:
                self.finish(item)
                self.hard[d] = MAX_HARD_FAILS
                self.progress(rec, src, url, err)
            return fault
        self.finish(item)
        if err.startswith("MissingInput") or rec.status == "unsupported":
            self.recheck_at[d] = time.time() + RECHECK_SEC
            self.bump("waiting_input" if err else "unsupported")
            return None
        if rec.status == "ok":
            with self.lock:
                self.done.add(d)
        elif rec.status == "failed":
            self.hard[d] = self.hard.get(d, 0) + 1
            self.recheck_at[d] = time.time() + RECHECK_SEC
        self.bump(rec.status)
        self.progress(rec, src, url, err or rec.extra.get("reason") or "")
        return None

    def progress(self, rec, src: SourceRecord, url: str, msg: str) -> None:
        log(f"[{self.run}] {rec.status} {rec.source_id}__{rec.request_id} {rec.seconds}s {msg[:200]}")
        with _print_lock, self.ctx.progress.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.strftime("%F %T"), "run": self.run, "unit": f"{rec.source_id}__{rec.request_id}",
                                 "tier": src.tier, "domain": src.domain, "status": rec.status, "seconds": rec.seconds,
                                 "endpoint": url, "error": msg[:200] or None}) + "\n")

    def status(self) -> dict:
        with self.lock:
            return {"units": len(self.units), "done": len(self.done), "queued": len(self.heap),
                    "inflight": len(self.inflight), "deferred": sum(1 for t in self.recheck_at.values() if t > time.time()),
                    "endpoints": len(self.pool.active) if self.pool else 0, **self.counts}

    def dry_run(self) -> None:
        for i, src, req, d in self.units:
            try:
                r = with_references(src, req)
                self.gen.check(src, r)
                job, _fields = self.gen.prepare(src, r, d)
                log(f"[{self.run}] DRY {src.source_id}__{req.request_id}: {json.dumps(job, ensure_ascii=False)[:400]}")
                self.bump("dry_ok")
            except Exception as exc:
                log(f"[{self.run}] DRY {src.source_id}__{req.request_id}: {type(exc).__name__}: {exc}")
                self.bump("dry_" + type(exc).__name__)


class Pool:
    """Runs that share one set of servers; one worker per healthy endpoint serves them in (phase, group, sha1) order."""

    def __init__(self, spec: str, scheds: list[RunScheduler], ctx: "Context"):
        self.spec, self.scheds, self.ctx = spec, scheds, ctx
        self.backend = scheds[0].cfg["backend"]
        self.active: set = set()
        self.lock = threading.Lock()
        for s in scheds:
            s.pool = self

    def pop(self):
        while True:
            heads = [(h, i) for i, s in enumerate(self.scheds) if (h := s.head()) is not None]
            if not heads:
                return None
            s = self.scheds[min(heads)[1]]
            item = s.pop()
            if item is not None:
                return s, item

    def refresh_endpoints(self) -> None:
        if self.ctx.args.dry_run:
            return
        for url in discover(self.backend, self.spec, self.ctx.client):
            with self.lock:
                if url in self.active:
                    continue
                self.active.add(url)
            threading.Thread(target=self.worker, args=(url,), daemon=True, name=f"{self.backend}@{url}").start()

    def worker(self, url: str) -> None:
        ctx = self.ctx
        try:
            while not ctx.stopped():
                got = self.pop()
                if got is None:
                    if not ctx.args.loop_sec and all(s.idle() for s in self.scheds):
                        return
                    time.sleep(30)
                    continue
                fault = got[0].process(got[1], url)
                if fault == "left":
                    return
                if fault == "paused":
                    time.sleep(PAUSE_SEC)
        finally:
            with self.lock:
                self.active.discard(url)


class Context:
    def __init__(self, args, config: dict):
        self.args, self.config = args, config
        self.client = HttpClient()
        self.overrides = dict(x.split("=", 1) for x in args.endpoint)
        queue_dir = Path(args.out_root) / "_queue"
        queue_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file = Path(args.stop_file) if args.stop_file else queue_dir / "STOP"
        self.progress = queue_dir / "progress.jsonl"
        self.status_file = queue_dir / (f"driver_status_{args.tag}.json" if args.tag else "driver_status.json")
        self.eff = EditedFirstFrame(config["shared"]["edited_first_frame"], config["prompts"], client=self.client)

    def stopped(self) -> bool:
        return self.stop_file.exists()

    def refresh_eff(self) -> None:
        if self.args.dry_run:
            return
        urls = discover("qwen_image_edit", self.overrides.get("qwen_image_edit"), self.client)
        if urls and self.eff.pool is None:
            self.eff.pool = EndpointPool(urls)
        elif self.eff.pool is not None:
            for u in urls:
                self.eff.pool.add(u)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="all", help="comma list of run names from models_v1.json, or 'all'")
    p.add_argument("--config", default=None)
    p.add_argument("--gen-subsets", default=str(GEN_SUBSETS), help="subset/order definition, or 'none'")
    p.add_argument("--assignments", default=str(BENCH_OUT / "assignments.jsonl"))
    p.add_argument("--requests", default=str(BENCH_OUT / "requests.jsonl"))
    p.add_argument("--sources-root", default=str(BENCH_OUT / "sources"))
    p.add_argument("--out-root", default=str(BENCH_OUT / "generations"))
    p.add_argument("--endpoint", action="append", default=[],
                   help="backend=spec override (dir of endpoint JSONs, URL file, or comma URLs); repeatable")
    p.add_argument("--domain", default=None)
    p.add_argument("--tier", default=None)
    p.add_argument("--source-ids", default=None)
    p.add_argument("--request-ids", default=None)
    p.add_argument("--limit", type=int, default=None, help="max assignments per run (after filters and ordering)")
    p.add_argument("--loop-sec", type=float, default=0,
                   help="keep running; re-discover endpoints and re-scan units every this many seconds, until STOP")
    p.add_argument("--stop-file", default=None, help="default <out-root>/_queue/STOP")
    p.add_argument("--tag", default="", help="suffix for the driver_status file when several drivers share a queue")
    p.add_argument("--dry-run", action="store_true", help="build jobs / resolve support without calling servers")
    args = p.parse_args()

    config = load_models_config(args.config)
    runs = list(config["runs"]) if args.runs == "all" else [r.strip() for r in args.runs.split(",") if r.strip()]
    unknown = [r for r in runs if r not in config["runs"]]
    if unknown:
        p.error(f"unknown runs {unknown}; known: {sorted(config['runs'])}")
    requests = {r.request_id: r for r in read_jsonl(args.requests, EditRequest)}
    rows = read_jsonl(args.assignments)
    for key, val in (("source_id", args.source_ids), ("request_id", args.request_ids)):
        if val:
            keep = set(val.split(","))
            rows = [a for a in rows if a[key] in keep]
    if args.tier:
        rows = [a for a in rows if a.get("tier") == args.tier]
    subsets = None if args.gen_subsets == "none" else Subsets(args.gen_subsets)
    sha = lambda a: hashlib.sha1(f"{a['source_id']}__{a['request_id']}".encode()).hexdigest()  # noqa: E731
    sources_root, cache = Path(args.sources_root), {}
    ordered = []
    for a in rows:
        if a["source_id"] not in cache:
            cache[a["source_id"]] = load_source(sources_root, a["source_id"])
        src = cache[a["source_id"]]
        if args.domain and src.domain != args.domain:
            continue
        ordered.append((a, src, requests[a["request_id"]]))
    log(f"[bench-generate] {len(ordered)} assignments x {len(runs)} runs (subsets: {args.gen_subsets})")

    ctx = Context(args, config)
    ctx.refresh_eff()
    scheds = []
    for run in runs:
        ranked = [((subsets.rank(a, run) if subsets else (0, sha(a))), a, src, req) for a, src, req in ordered]
        ranked = sorted((x for x in ranked if x[0] is not None), key=lambda x: x[0])
        units = [(r, src, req) for r, _a, src, req in ranked]
        if args.limit is not None:
            units = units[: args.limit]
        s = RunScheduler(run, units, ctx)
        scheds.append(s)
        if args.dry_run:
            log(f"[{run}] {len(s.units)} units: " + json.dumps(dict(Counter(
                f"p{r[0]}:{subsets.group(a, run)}" if subsets else "all" for r, a, _s, _r in ranked))))
            s.units = s.units[:2]
            s.dry_run()
            continue
    if args.dry_run:
        log("[bench-generate] summary " + json.dumps({s.run: s.counts for s in scheds}))
        return 0

    by_spec: dict[str, list[RunScheduler]] = {}
    for s in scheds:
        by_spec.setdefault(endpoint_spec(s.cfg, ctx.overrides), []).append(s)
    pools = [Pool(spec, ss, ctx) for spec, ss in by_spec.items()]

    def start(s: RunScheduler) -> None:   # scans read one generation.json per unit; run them side by side
        n = s.scan()
        log(f"[{s.run}] {len(s.units)} units, {len(s.done)} done, {n} queued")

    starters = [threading.Thread(target=start, args=(s,), daemon=True) for s in scheds]
    for t in starters:
        t.start()
    for t in starters:
        t.join()
    for pl in pools:
        pl.refresh_endpoints()
        log(f"[pool {pl.backend}] runs {[s.run for s in pl.scheds]}, {len(pl.active)} endpoints")

    last = time.time()
    while not ctx.stopped():
        time.sleep(30)
        if not args.loop_sec and all(s.idle() or not pl.active for pl in pools for s in pl.scheds):
            break
        if args.loop_sec and time.time() - last >= args.loop_sec:
            last = time.time()
            ctx.refresh_eff()
            for pl in pools:
                pl.refresh_endpoints()
            for s in scheds:
                s.scan()
        ctx.status_file.write_text(json.dumps({"t": time.strftime("%F %T"), "runs": {s.run: s.status() for s in scheds}},
                                              indent=1) + "\n", encoding="utf-8")
    while any(s.inflight for s in scheds):   # STOP: let in-flight units finish
        time.sleep(30)
    log("[bench-generate] " + ("STOP file found; exiting" if ctx.stopped() else "all runs idle") + " "
        + json.dumps({s.run: s.status() for s in scheds}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
