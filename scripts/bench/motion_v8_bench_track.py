#!/usr/bin/env python3
"""Gate v8 motion worker for ManyWorlds-Bench: scripts/dataset/motion_v8_track.py unchanged (same tracker passes,
claims, result keys), with the inputs read from the bench workspace (--bench-root: generations/<model>/<unit>,
sources/<sid>) and the queue / results under --root/motion_v8 (scripts/bench/motion_v8_bench_queue.py).

Low priority: nice 19, and besides STOP / STOP_<host> / STOP_<ip> the worker also exits at the next group boundary
while <root>/motion_v8/_yield_<NODE_IP> starts with "yield" (written by motion_v8_bench_fill.sh when production v8
tracking or the bench W1 rescore wants this node).

    CUDA_VISIBLE_DEVICES=<g> NODE_IP=<ip> PYTHONPATH=... python scripts/bench/motion_v8_bench_track.py \
        --root outputs/bench/cache/w1/pilot/full --bench-root outputs/bench [motion_v8_track.py options]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--bench-root", default=str(REPO / "outputs" / "bench"))
    ap.add_argument("--nice", type=int, default=19)
    args, rest = ap.parse_known_args()
    os.nice(args.nice)
    spec = importlib.util.spec_from_file_location("motion_v8_track", REPO / "scripts" / "dataset" / "motion_v8_track.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    bench = Path(args.bench_root)
    score_unit, stop = M.score_unit, M.stop

    def bench_score_unit(dense, root, out, run, unit):
        return score_unit(dense, bench, out, run, unit)

    def bench_stop(out: Path) -> bool:
        if stop(out):
            return True
        ip = os.environ.get("NODE_IP")
        try:
            return bool(ip) and (out / f"_yield_{ip}").read_text().startswith("yield")
        except OSError:
            return False

    M.score_unit, M.stop = bench_score_unit, bench_stop
    sys.argv = [sys.argv[0]] + rest
    return M.main()


if __name__ == "__main__":
    raise SystemExit(main())
