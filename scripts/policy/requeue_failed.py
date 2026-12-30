#!/usr/bin/env python3
"""Re-queue eval chunks whose claim is failed and not done (queue_worker.sh / prio_worker.sh claims), e.g. CUDA OOM on a
crowded card or the 2026-10-12 ${MANYWORLDS_HOME} quota crash (OSError [Errno 122] in upstream eval_policy.main()).

  - a chunk whose log (first run or any _r<n> retry) already holds every episode and the "Success rate: k/n" line with
    n = chunk size is complete: its claim gets ``done`` (+ ``repair_note``), nothing re-runs (aggregate_results.py
    reads only that log)
  - otherwise the same command is appended to the list with ``MW_RETRY=<n>`` (n = the first retry index without a log),
    so it gets a fresh claim and log ``<setting>.c<a>-<b><suffix>_r<n>.log``; aggregate_results.py merges _r<n> logs
    into the same row and ignores the unfinished ones. The old claim gets ``requeued`` (re-running this is a no-op).

    python3 scripts/policy/requeue_failed.py [--dry-run] [list ...]   (default: eval_main_ddpm eval_base_v3)
"""
from __future__ import annotations
import os

import argparse
import re
import shlex
from pathlib import Path

W = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt"))
SR = re.compile(r"Success rate: \S*?(\d+)/(\d+)")


def chunk_log(cmd: str, retry: int) -> tuple[Path, int] | None:
    toks = shlex.split(cmd)
    env = dict(t.split("=", 1) for t in toks if "=" in t and not t.startswith("/"))
    i = next((k for k, t in enumerate(toks) if t.endswith("eval_dp.sh")), None)
    if i is None or "CHUNK" not in env:
        return None
    task, arm, seed, setting = toks[i + 1:i + 5]
    a, b = map(int, env["CHUNK"].split(":"))
    suf = f".c{a}-{b}" + env.get("LOG_SUFFIX", "") + (f"_r{retry}" if retry else "")
    return W / "eval_logs" / task / f"{arm}-s{seed}" / f"{setting}{suf}.log", b - a


def complete(p: Path, want: int) -> bool:
    if not p.exists():
        return False
    m = SR.findall(p.read_text(errors="replace"))
    return bool(m) and int(m[-1][1]) == want


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lists", nargs="*", default=["eval_main_ddpm", "eval_base_v3"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for name in args.lists:
        jobs = W / "jobs" / f"{name}.txt"
        have = set(jobs.read_text().splitlines())
        n_done = n_req = n_skip = 0
        new = []
        for d in sorted((W / "_claims" / name).glob("*/")):
            if not (d / "failed").exists() or (d / "done").exists() or (d / "requeued").exists():
                continue
            cmd = (d / "cmd").read_text().strip() if (d / "cmd").exists() else ""
            if chunk_log(cmd, 0) is None:
                n_skip += 1
                continue
            base = re.sub(r"^MW_RETRY=\d+ ", "", cmd)
            logs = [chunk_log(base, r) for r in range(10)]
            hit = next((p for p, want in logs if complete(p, want)), None)
            if hit is not None:
                n_done += 1
                if not args.dry_run:
                    (d / "repair_note").write_text(f"complete log {hit}\n")
                    (d / "done").write_text("repaired: chunk log complete (requeue_failed.py)\n")
                continue
            r = next(r for r in range(1, 10) if not logs[r][0].exists() and f"MW_RETRY={r} {base}" not in have)
            line = f"MW_RETRY={r} {base}"
            new.append(line)
            have.add(line)
            n_req += 1
            if not args.dry_run:
                (d / "requeued").write_text(line + "\n")
        if new and not args.dry_run:
            with jobs.open("a") as f:
                f.write("".join(x + "\n" for x in new))
        print(f"{name}: marked done {n_done} (complete logs), requeued {n_req}, skipped {n_skip} (not a chunk)"
              + (" [dry run]" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
