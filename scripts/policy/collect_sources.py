#!/usr/bin/env python3
"""Re-simulate + export the planned policy sources (remote GPU node, robotwin-collection env; SAPIEN + cuRobo).

    cd <repo> && CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=src nice -n 15 \
        python \
        scripts/policy/collect_sources.py [--plan <W_POL>/plan_v2.json] [--limit N] [--only <source_id> ...]

Per row (rows marked ``reuse`` are skipped): ``robotwin.run_job`` -> <W_POL>/robotwin_raw/<job_id>/w4_frames.npz,
``robotwin.export_job`` -> <W_POL>/sources/<source_id>/ (source.mp4 640x480, gt.npz, camera.npz, source.json), then
the dataset 10 s clip around the first gripper close (``dataset_sources.pipeline.clip_staged``; no-op for episodes
<= 10 s). Workers on any number of GPUs share one queue via atomic mkdir claims in <W_POL>/_claims_collect/.
Finally (``--manifest``) writes <W_POL>/sources_manifest.jsonl for scripts/dataset/assign_requests.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "src"))


def claim(d: Path) -> bool:
    """Atomic mkdir claim; a claim whose owner died on this host (RoboTwin's hang watchdog exits the worker) is
    taken over through a new ``retake<k>`` subdir, nothing is removed."""
    host, pid = os.uname().nodename, os.getpid()
    try:
        os.makedirs(d)
        (d / "owner").write_text(f"{host} {pid}\n")
        return True
    except FileExistsError:
        pass
    owners = sorted(d.glob("**/owner"), key=lambda p: p.stat().st_mtime)
    if not owners:
        return False
    h, p = owners[-1].read_text().split()[:2]
    if h != host or Path(f"/proc/{p}").exists():
        return False
    k = len(list(d.glob("retake*")))
    try:
        os.makedirs(d / f"retake{k}")
    except FileExistsError:
        return False
    (d / f"retake{k}" / "owner").write_text(f"{host} {pid}\n")
    return True


def write_manifest(rows: list[dict]) -> None:
    out = C.W_POL / "sources_manifest.jsonl"
    if out.exists():
        out = C.W_POL / f"sources_manifest.{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    n = n_reuse = 0
    with out.open("w") as f:
        for r in rows:
            sd = C.W_POL / "sources" / r["source_id"]
            if r.get("reuse") and not sd.exists():
                # reused production source: symlink it into the policy workspace (prod stays untouched), so it is
                # rendered / scored / gated with the policy recipe like every other demo
                sd.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(r["reuse"], sd)
            if not (sd / "source.json").exists():
                continue
            f.write(json.dumps({"source_id": r["source_id"], "source_json": str(sd / "source.json")}) + "\n")
            n += 1
            n_reuse += bool(r.get("reuse"))
    print(f"{n} sources ({n_reuse} reused production sources) -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(C.PLAN))
    ap.add_argument("--limit", type=int, default=0, help="first N rows per task (smoke tests)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--manifest", action="store_true", help="only write sources_manifest.jsonl and exit")
    ap.add_argument("--claims", default="_claims_collect", help="claims dir under <W_POL> (a fresh one re-queues "
                    "rows whose earlier attempt failed while its worker is still alive)")
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    rows = plan["rows"]
    if args.limit:
        per: dict[str, int] = {}
        keep = []
        for r in rows:
            per[r["task"]] = per.get(r["task"], 0) + 1
            if per[r["task"]] <= args.limit:
                keep.append(r)
        rows = keep
    if args.only:
        rows = [r for r in rows if r["source_id"] in set(args.only)]
    if args.manifest:
        write_manifest(rows)
        return 0

    from manyworlds.bench.sources import robotwin as rt
    from manyworlds.dataset_sources.pipeline import clip_staged

    raw_root, src_root = C.W_POL / "robotwin_raw", C.W_POL / "sources"
    claims, logs = C.W_POL / args.claims, C.W_POL / "logs"
    for d in (raw_root, src_root, claims, logs):
        d.mkdir(parents=True, exist_ok=True)
    os.chdir(rt.ROBOTWIN_ROOT)
    sys.path.insert(0, str(rt.ROBOTWIN_ROOT))
    log = logs / f"collect_{os.uname().nodename}_{os.getpid()}.jsonl"
    for r in rows:
        if r.get("reuse"):
            continue
        sd = src_root / r["source_id"]
        if (sd / "source.json").exists():
            continue
        if not claim(claims / r["job_id"]):
            continue
        t0 = time.time()
        rec = {"job_id": r["job_id"], "source_id": r["source_id"]}
        try:
            res = rt.run_job(r, raw_root=raw_root)
            rec.update(ok=bool(res.get("ok")), seed=res.get("seed"), n_frames=res.get("n_frames"))
            if rec["ok"]:
                rt.source_id = lambda job, cam, _sid=r["source_id"]: _sid
                if not rt.export_job(r, raw_root=raw_root, out_root=src_root):
                    raise RuntimeError("export_job wrote nothing")
                rec["clip"] = clip_staged(sd)
        except (Exception, rt.JobTimeout) as e:
            rec.update(ok=False, error=repr(e)[:300], trace=traceback.format_exc()[-1500:])
        rec["seconds"] = round(time.time() - t0, 1)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "trace"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
