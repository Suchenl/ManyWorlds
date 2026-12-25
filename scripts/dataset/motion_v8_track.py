#!/usr/bin/env python3
"""Gate v8 motion keys for production attempts (remote GPU worker): the same CoWTracker passes as
scripts/kp_redesign_track.py (448 px, <=120 frames, forward + backward) on the source and the generated video, scored
with metrics/motion_check.symmetric_scores. Resumable queue shared by any number of workers:

    <W>/motion_v8/jobs.jsonl              groups {"gid", "tier", "units": [{"run", "unit"}, ...]} (motion_v8_queue.py)
    <W>/motion_v8/_claims_<tag>/<gid>/    atomic mkdir claim per group (one source per group, so the source track is
                                          computed once); "done" marks a finished group
    <W>/motion_v8/<run>/<unit>.json       result: motion_sym_pck03, motion_cov (+ report stats, timings)
    <W>/motion_v8/_src/<key>.s<k>.npz     source keypoint tracks, cached per source x valid box x stride
    <W>/motion_v8/_tracks/<run>/<unit>.npz generated-video keypoint tracks
    <W>/motion_v8/_errors/<run>/<unit>.txt traceback (skipped unless --retry-errors)

<W>/motion_v8/STOP (all nodes) or STOP_<host> (one node: short hostname or IP) makes workers finish their current
group and exit. The worker re-reads the job file when it runs out of groups and exits once nothing is claimable. A new --claims-tag
re-walks every group (finished units are skipped). A claim left by a dead worker (no heartbeat for --stale-h, pid gone
when on this host) is taken over automatically via an atomic mkdir of <gid>/retake<k>; no file is removed.

    CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=... python scripts/dataset/motion_v8_track.py --root <W>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.metrics import motion_check as MC  # noqa: E402
from manyworlds.bench.metrics.preservation import gt_diagonal  # noqa: E402

_spec = importlib.util.spec_from_file_location("kp_redesign_track", REPO / "scripts" / "kp_redesign_track.py")
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

REV = "v8-2026-10-09"
KP_KEYS = ("kf", "kfv", "kb", "kbv", "fb", "bf", "t_fwd", "t_bwd", "T")
REPORT_KEYS = ("sym_pck", "sym_pck08", "symf_pck", "symf_cov", "sym_trk", "n_tracks", "eeall_median", "eeall_frac",
               "ap_sustained")


def save_npz(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)


def save_json(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, path)


def kp_only(d: dict) -> dict:
    return {k: d[k] for k in KP_KEYS}


def score_unit(dense, root: Path, out: Path, run: str, unit: str) -> dict:
    t0 = time.time()
    g, srec, pol, src, gen, gt, key, info, stride = K.load_job({"root": str(root), "model": run, "unit": unit})
    rec = {"run": run, "unit": unit, "source_id": g.source_id, "rev": REV, "real": pol["real"], "stride": stride,
           "max_side": K.MAX_SIDE, "max_frames": K.MAX_FRAMES, "host": socket.gethostname(),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "motion_sym_pck03": None, "motion_cov": None}
    if "keypoints" not in gt:
        rec["reason"] = "no_gt_keypoints"
        rec["unit_s"] = round(time.time() - t0, 1)
        return rec
    kp, kv = gt["keypoints"][::stride], gt["keypoint_visible"][::stride].astype(bool)
    sp = out / "_src" / f"{key}.s{stride}.npz"
    rec["src_key"], rec["src_cached"] = sp.name, sp.exists()
    if sp.exists():
        s = dict(np.load(sp))
    else:
        s = kp_only(K.passes(dense, src, kp, kv))
        save_npz(sp, s)
    rec["t_src_s"] = 0.0 if rec["src_cached"] else round(float(s["t_fwd"] + s["t_bwd"]), 1)
    d = kp_only(K.passes(dense, gen, kp, kv))
    save_npz(out / "_tracks" / run / f"{unit}.npz", d)
    rec["t_gen_s"] = round(float(d["t_fwd"] + d["t_bwd"]), 1)
    T = len(d["kf"])
    rec["T"] = T
    sc = MC.symmetric_scores(d, s, kv[:T], gt["keypoint_names"], gt_diagonal(gt))
    rec["motion_sym_pck03"], rec["motion_cov"] = sc.get("sym_pck03"), sc.get("sym_cov_all")
    rec.update({k: sc[k] for k in REPORT_KEYS if k in sc})
    rec["unit_s"] = round(time.time() - t0, 1)
    return rec


def groups(jobs: Path) -> list[dict]:
    return [json.loads(x) for x in jobs.read_text().splitlines() if x.strip()] if jobs.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="production workspace <W>")
    ap.add_argument("--jobs", default=None, help="default <W>/motion_v8/jobs.jsonl")
    ap.add_argument("--claims-tag", default="a")
    ap.add_argument("--max-tier", type=int, default=99, help="only claim groups with tier <= this")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--stale-h", type=float, default=2.0,
                    help="an unfinished claim whose holder has not written a heartbeat for this long (and whose pid is "
                         "gone, when it ran on this host) is taken over")
    ap.add_argument("--gpu-label", default="", help="unused; makes the GPU index visible to pgrep")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "motion_v8"
    jobs = Path(args.jobs) if args.jobs else out / "jobs.jsonl"
    claims = out / f"_claims_{args.claims_tag}"
    claims.mkdir(parents=True, exist_ok=True)
    import torch

    hold = torch.empty(int(2.5 * 2**30), dtype=torch.uint8, device="cuda")  # look busy to idle-GPU pollers at once
    dense = K.Dense()
    del hold
    host, pid = socket.gethostname(), os.getpid()
    n_ok = n_err = 0
    while True:
        claimed = 0
        jm = int(jobs.stat().st_mtime) if jobs.exists() else 0
        mt = max_tier(out, args.max_tier)
        for grp in groups(jobs):
            if grp.get("tier", 0) > max_tier(out, args.max_tier) or stop(out):
                continue
            cdir = claims / grp["gid"]
            try:
                os.mkdir(cdir)
                beat = cdir / "owner"
            except FileExistsError:
                beat = retake(cdir, host, args.stale_h * 3600)
                if beat is None:
                    continue
                print(f"[v8] retook stale claim {beat.parent}", flush=True)
            claimed += 1
            for u in grp["units"]:
                beat.write_text(f"{host} {pid} {time.time():.0f}\n")   # heartbeat: one write per unit
                run, unit = u["run"], u["unit"]
                res, err = out / run / f"{unit}.json", out / "_errors" / run / f"{unit}.txt"
                if res.exists() or (err.exists() and not args.retry_errors):
                    continue
                try:
                    rec = score_unit(dense, root, out, run, unit)
                    save_json(res, rec)
                    n_ok += 1
                    print(f"[v8] {run}/{unit} ok {rec['unit_s']}s sym={rec['motion_sym_pck03']} "
                          f"cov={rec['motion_cov']}", flush=True)
                except Exception:
                    n_err += 1
                    tb = traceback.format_exc()
                    print(f"[v8] {run}/{unit} FAILED\n{tb}", flush=True)
                    if "out of memory" in tb.lower():   # transient (shared card): no error file, a new tag retries
                        torch.cuda.empty_cache()
                        continue
                    err.parent.mkdir(parents=True, exist_ok=True)
                    err.write_text(f"{host} {pid}\n{tb}")
            (cdir / "done").write_text(f"{host} {pid} {time.time():.0f}\n")
        if stop(out):
            break
        if not claimed:
            # nothing left for this job file / tier cap / tag: motion_v8_fill.sh stops launching until either changes
            if mt == max_tier(out, args.max_tier):
                (out / "_drained").write_text(f"{jm} {mt} {args.claims_tag}")
            break
    print(f"[v8] worker exit ok={n_ok} err={n_err}", flush=True)
    return 0


def stop(out: Path) -> bool:
    """Global <W>/motion_v8/STOP, or a per-node STOP_<host> (short hostname or the NODE_IP set by motion_v8_fill.sh)."""
    names = ["STOP", f"STOP_{socket.gethostname().split('.')[0]}"] + ([f"STOP_{os.environ['NODE_IP']}"]
                                                                     if os.environ.get("NODE_IP") else [])
    return any((out / n).exists() for n in names)


def retake(cdir: Path, host: str, stale_s: float) -> Path | None:
    """Take over an unfinished claim whose holder died: the holder heartbeat (``owner``, or ``retake<k>/owner`` of
    the latest takeover) is older than ``stale_s`` and, if it ran on this host, its pid no longer exists. Nothing is
    removed: the takeover is an atomic mkdir of ``retake<k+1>``; returns its heartbeat path, or None."""
    if (cdir / "done").exists():
        return None
    ks = sorted(int(d.name[6:]) for d in cdir.glob("retake*") if d.name[6:].isdigit())
    k = ks[-1] if ks else 0
    hb = cdir / f"retake{k}" / "owner" if k else cdir / "owner"
    try:
        st = hb.stat().st_mtime
        h, p = hb.read_text().split()[:2]
    except (OSError, ValueError):
        st, h, p = cdir.stat().st_mtime, "", "0"   # holder died before its first heartbeat
    if time.time() - st < stale_s:
        return None
    if h == host:
        try:
            os.kill(int(p), 0)
            return None                            # still alive (slow, not dead)
        except ProcessLookupError:
            pass
        except (PermissionError, ValueError):
            return None
    try:
        os.mkdir(cdir / f"retake{k + 1}")
    except FileExistsError:
        return None
    return cdir / f"retake{k + 1}" / "owner"


def max_tier(out: Path, cap: int) -> int:
    try:
        return min(cap, int((out / "MAX_TIER").read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        return cap


if __name__ == "__main__":
    raise SystemExit(main())
