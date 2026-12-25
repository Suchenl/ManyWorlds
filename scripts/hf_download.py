#!/usr/bin/env python
"""Generic multi-connection Hugging Face snapshot download (dev machine only)."""
from __future__ import annotations

import argparse

from manyworlds.io.hf_download import snapshot


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("out_dir")
    p.add_argument("--repo-type", default="model", choices=("model", "dataset"))
    p.add_argument("--include", action="append", default=[])
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--connections", type=int, default=24)
    args = p.parse_args()
    snapshot(
        args.repo,
        args.out_dir,
        repo_type=args.repo_type,
        include=tuple(args.include) or ("*",),
        exclude=tuple(args.exclude),
        connections=args.connections,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
