#!/usr/bin/env python
"""Build the required media/{source,visual_action,generated,frames} index of an
experiment directory as relative symlinks into runs/ and the shared source set,
so no video is stored twice."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def link(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        return
    os.symlink(os.path.relpath(target.resolve(), link_path.parent.resolve()), link_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    args = p.parse_args()
    exp = Path(args.exp_dir)
    media = exp / "media"
    n = 0
    for result_path in sorted((exp / "runs").rglob("result.json")):
        res = json.loads(result_path.read_text())
        if res.get("status") != "success":
            continue
        run = result_path.parent
        tag = f"{res['backbone']}__{res['case_id']}__{res['route']}__seed{int(res['seed']):06d}"
        link(Path(res["source_video"]), media / "source" / Path(res["source_video"]).name)
        link(Path(res["visual_action"]), media / "visual_action" / Path(res["visual_action"]).name)
        link(run / "generated.mp4", media / "generated" / f"{tag}.mp4")
        if (run / "diagnostic_frames").is_dir():
            link(run / "diagnostic_frames", media / "frames" / tag)
        n += 1
    print(json.dumps({"indexed_runs": n, "media": str(media)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
