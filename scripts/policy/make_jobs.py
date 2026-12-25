#!/usr/bin/env python3
"""Emit the job lists of the DP matrix (one shell command per line) for scripts/policy/queue_worker.sh:

  <W_POL>/jobs/data.txt    assemble_arm.py + to_dp_zarr.py per task x arm         (CPU; any node)
  <W_POL>/jobs/train.txt   train_dp.sh per task x arm x seed                       (1 GPU each)
  <W_POL>/jobs/eval.txt    eval_dp.sh per task x arm x seed x setting              (1 GPU each, needs the checkpoint)
                           (dr only on mw_policy_common.DR_SETTINGS: it is trained on randomized scenes)

    python scripts/policy/make_jobs.py [--tasks ...] [--arms ...] [--seeds 0 1 2] [--settings ...] [--n 50] [--tag v8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

R = C.REPO
PY_DP = "python"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(C.TASKS))
    ap.add_argument("--arms", nargs="*", default=["src", "mwv", "mwu", "mwr", "aug", "dr"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--settings", nargs="*", default=list(C.EVAL_SETTINGS))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tag", default="v8")
    ap.add_argument("--suffix", default="", help="job file suffix (data<suffix>.txt, ...)")
    ap.add_argument("--chunk", type=int, default=0, help="split every eval into episode chunks of this size (CHUNK=a:b)")
    ap.add_argument("--eval-env", default="", help="env assignments prefixed to every eval line, e.g. 'WAIT_INPUTS=1'")
    args = ap.parse_args()
    od = C.W_POL / "jobs"
    od.mkdir(parents=True, exist_ok=True)
    data, train, ev = [], [], []
    for t in args.tasks:
        for a in args.arms:
            data.append(f"cd {R} && PYTHONPATH={R}/src {PY_DP} scripts/policy/assemble_arm.py --task {t} --arm {a} "
                        f"--tag {args.tag} && {PY_DP} scripts/policy/to_dp_zarr.py --task {t} --arm {a}")
            for s in args.seeds:
                train.append(f"bash {R}/scripts/policy/train_dp.sh {t} {a} {s}")
                for st in (s_ for s_ in args.settings if a != "dr" or s_ in C.DR_SETTINGS):
                    step = args.chunk or args.n
                    for lo in range(0, args.n, step):
                        ch = f"CHUNK={lo}:{min(args.n, lo + step)} " if args.chunk else ""
                        ev.append(f"{args.eval_env + ' ' if args.eval_env else ''}{ch}"
                                  f"bash {R}/scripts/policy/eval_dp.sh {t} {a} {s} {st} {args.n}")
    for name, lines in (("data", data), ("train", train), ("eval", ev)):
        p = od / f"{name}{args.suffix}.txt"
        if p.exists():
            raise SystemExit(f"{p} exists; pass --suffix")
        p.write_text("\n".join(lines) + "\n")
        print(f"{len(lines):5d} jobs -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
