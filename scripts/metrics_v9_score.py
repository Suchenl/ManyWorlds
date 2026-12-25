#!/usr/bin/env python3
"""v9 video-quality metrics (metrics/video_quality.py) per unit, plus the temporal known-answer negatives of
metrics/temporal_negatives.py. Remote GPU worker (LPIPS + RAFT, or CoWTracker with --track); never on the dev host.

Jobs are jsonl groups, one source per group so its RAFT flow is computed once:
    {"gid", "root", "units": [{"set", "model", "unit", "variants": ["gen" | "pos" | "<kind>@<mag>", ...],
                               "gen_tracks": <npz> | null, "src_tracks": <npz> | null | "v8_root": <W>/motion_v8}]}
(v8_root: the production motion_v8 layout, _src/<key>.s<stride>.npz and _tracks/<run>/<unit>.npz)
"gen" / "pos" score the stored video, with the motion curve from the given v8 track files; a negative is rebuilt
deterministically from it. --track re-tracks the negatives with the v8 CoWTracker passes (gate key motion_sym_pck03 /
motion_cov + the per-frame curve) and writes only <variant>.motion.json. --struct adds the appearance-invariant
structure and hallucination curves (Depth Anything V2 + RAFT on both videos; robot pixel fidelity for
robot_appearance, which the first pass of rev v9-2026-10-11 skipped) as <variant>.struct.json.

    <out>/<set>/<model>/<unit>/<variant>.json          v9_* scalars, gate inputs (view, luma), per-frame curves
    <out>/<set>/<model>/<unit>/<variant>.motion.json   --track: motion keys of a negative
    <out>/<set>/<model>/<unit>/<variant>.struct.json   --struct: structure / ghost curves and v9_* scalars
    <out>/_tracks/<set>/<model>/<unit>/<variant>.npz   --track: negative keypoint tracks
    <out>/_claims_<tag>/<gid>/                         atomic claim ("done" when finished); <out>/STOP, STOP_<host> stop

    tgpu --ip <ip> bash -lc 'cd <repo> && CUDA_VISIBLE_DEVICES=<g> TORCH_HOME=<metrics_v9>/torch_home \
      PYTHONPATH=src:<metrics_v9>/pylib nice -n 15 <ubench-metrics python> scripts/metrics_v9_score.py \
      --jobs <jobs.jsonl> --out <dir> [--track --claims-tag t]'
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import socket
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.metrics import motion_check as MC  # noqa: E402
from manyworlds.bench.metrics import temporal_negatives as N  # noqa: E402
from manyworlds.bench.metrics import video_quality as VQ  # noqa: E402
from manyworlds.bench.metrics.preservation import gt_diagonal  # noqa: E402
from manyworlds.verify import view as V  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


K = _load("kp_redesign_track", REPO / "scripts" / "kp_redesign_track.py")
M8 = _load("motion_v8_track", REPO / "scripts" / "dataset" / "motion_v8_track.py")

REV = "v9-2026-10-11"
STRUCT_REV = "v9s-2026-10-11b"
RAFT_MIN_SIDE = 128
DEPTH_MODEL = os.path.expandvars("${MANYWORLDS_MODELS}/Depth-Anything-V2-Base-hf")
MAX_SIDE = 512
CURVE_DIGITS = 5
STORED = ("gen", "pos")


def family_of(unit: str, g) -> str:
    gx = g.extra or {}
    if "family" in gx:
        return gx["family"]
    m = re.search(r"__([a-z_]+?)_(mild|moderate|strong)$", unit) or re.search(r"__([a-z_]+)$", unit)
    return m.group(1) if m else "?"


def small_hw(h: int, w: int) -> tuple[int, int]:
    s = min(1.0, MAX_SIDE / max(h, w))
    return max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)


def resize(frames: np.ndarray, hw: tuple[int, int], mask: bool = False) -> np.ndarray:
    import cv2

    if frames.shape[1:3] == hw:
        return frames
    interp = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    x = frames.astype(np.uint8) if mask else frames
    out = np.stack([cv2.resize(f, (hw[1], hw[0]), interpolation=interp) for f in x])
    return out.astype(bool) if mask else out


def view_scores(src: np.ndarray, gen: np.ndarray) -> dict:
    """verify.view.check on the in-memory analysis frames (RGB -> BGR)."""
    js = np.linspace(0, len(src) - 1, V.K).round().astype(int)
    S, G = [src[j][..., ::-1].copy() for j in js], [gen[j][..., ::-1].copy() for j in js]
    e, mf = V.unit_err(S, G)
    out = {"view_err": e, "match_frac": round(mf, 2)}
    if mf < V.MIN_MATCH_FRAC:
        out["struct_err"], out["struct_cc"] = V.struct_unit_err(S, G)
    return out


def kp_tracks(path) -> dict | None:
    if not path or not Path(path).exists():
        return None
    z = np.load(path)
    return {k: z[k] for k in M8.KP_KEYS}


def save_json(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, path)


def _round(c) -> list:
    return [None if not np.isfinite(v) else round(float(v), CURVE_DIGITS) for v in np.asarray(c, float)]


def struct_done(path: Path) -> bool:
    try:
        return json.loads(path.read_text()).get("rev") == STRUCT_REV
    except (OSError, ValueError):
        return False


def flow_hw(hw: tuple[int, int]) -> tuple[int, int]:
    """GHOST_FLOW_SCALE grid, but never below RAFT_MIN_SIDE (the RAFT correlation pyramid needs >= 128 px)."""
    s = min(1.0, max(VQ.GHOST_FLOW_SCALE, RAFT_MIN_SIDE / min(hw)))
    return tuple(min(x, int(np.ceil(x * s / 8)) * 8) for x in hw)


def neg_seed(unit: str, variant: str) -> int:
    return zlib.crc32(f"{unit}|{variant}".encode()) & 0x7FFFFFFF


def motion_keys(gen_tr: dict, src_tr: dict, kv: np.ndarray, gt: dict, diag: float) -> tuple[dict, dict]:
    T = len(gen_tr["kf"])
    h, c = VQ.sym_pck_curve(gen_tr, src_tr, kv[:T], diag)
    sc = MC.symmetric_scores(gen_tr, src_tr, kv[:T], gt["keypoint_names"], diag)
    keys = {"motion_sym_pck03": sc.get("sym_pck03"), "motion_cov": sc.get("sym_cov_all"), "n_tracks": sc.get("n_tracks")}
    return keys, {"motion_hits": h, "motion_counts": c}


class Worker:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        if args.track:
            self.dense = K.Dense()
        elif args.struct:
            self.lpips, self.raft, self.depth = VQ.LPIPSAlex(), VQ.RAFTFlow(), VQ.DepthAnythingV2(args.depth_model)
        else:
            self.lpips, self.raft = VQ.LPIPSAlex(), VQ.RAFTFlow()
        if args.backend == "torch":
            from manyworlds.bench.metrics.video_quality_torch import TorchVQ

            self.ops = TorchVQ()
        else:
            self.ops = VQ
        self.flow_cache: dict = {}

    def todo(self, u: dict) -> list[str]:
        d = self.out / u["set"] / u["model"] / u["unit"]
        if self.args.track:
            return [v for v in u["variants"] if v not in STORED and not (d / f"{v}.motion.json").exists()]
        if self.args.struct:
            return [v for v in u["variants"] if not struct_done(d / f"{v}.struct.json")]
        return [v for v in u["variants"] if not (d / f"{v}.json").exists()]

    def unit(self, root: str, u: dict, variants: list[str]) -> int:
        t_load = time.time()
        g, srec, pol, src, gen, gt, key, info, stride = K.load_job({"root": root, "model": u["model"], "unit": u["unit"]})
        T = len(src)
        fam = family_of(u["unit"], g)
        d = self.out / u["set"] / u["model"] / u["unit"]
        base = {"set": u["set"], "model": u["model"], "unit": u["unit"], "source_id": g.source_id, "family": fam,
                "rev": REV, "stride": stride, "T": T, "real": pol["real"], "info": info, "host": socket.gethostname(),
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
        suffix = ".motion.json" if self.args.track else ".struct.json" if self.args.struct else ".json"
        if "robot_mask" not in gt or (self.args.track and "keypoints" not in gt):
            for v in variants:
                save_json(d / f"{v}{suffix}", {**base, "variant": v, "reason": "no_robot_mask_or_keypoints"})
            return len(variants)
        rm = gt["robot_mask"][::stride][:T].astype(bool)
        diag = gt_diagonal(gt)
        kv = gt["keypoint_visible"][::stride][:T].astype(bool) if "keypoints" in gt else None
        if u.get("v8_root"):
            u = dict(u, src_tracks=f"{u['v8_root']}/_src/{key}.s{stride}.npz",
                     gen_tracks=f"{u['v8_root']}/_tracks/{u['model']}/{u['unit']}.npz")
        src_tr = kp_tracks(u.get("src_tracks"))
        if self.args.track:
            for v in variants:
                t0 = time.time()
                gv, meta = N.make(v, gen, rm, neg_seed(u["unit"], v))
                gen_tr = M8.kp_only(K.passes(self.dense, gv, gt["keypoints"][::stride], kv))
                M8.save_npz(self.out / "_tracks" / u["set"] / u["model"] / u["unit"] / f"{v}.npz", gen_tr)
                rec = {**base, "variant": v, "neg": meta}
                if src_tr is None:
                    rec["reason"] = "no_source_tracks"
                else:
                    keys, curves = motion_keys(gen_tr, src_tr, kv, gt, diag)
                    rec.update(keys)
                    rec["metrics"] = VQ.summarize(curves, fam)
                    rec["curves"] = {k: _round(c) for k, c in curves.items()}
                rec["t_track_s"] = round(time.time() - t0, 2)
                save_json(d / f"{v}.motion.json", rec)
            return len(variants)
        om = gt["object_mask"][::stride][:T].astype(bool) if "object_mask" in gt else None
        hw = small_hw(*src.shape[1:3])
        src_s, rm_s = resize(src, hw), resize(rm, hw, mask=True)
        om_s = None if om is None else resize(om, hw, mask=True)
        if self.args.struct:
            return self.struct_unit(u, gen, src_s, rm, rm_s, om_s, hw, key, stride, fam, base, d, variants, t_load)
        fk = (key, stride, hw)
        if fk not in self.flow_cache:
            t0 = time.time()
            self.flow_cache = {fk: (self.raft.pairs(src_s), round(time.time() - t0, 2))}
        (bw, fw), t_flow = self.flow_cache[fk]
        for v in variants:
            t0 = time.time()
            rec = {**base, "variant": v, "hw": list(hw), "backend": self.args.backend,
                   "t_load_s": round(t0 - t_load, 2), "t_flow_s": t_flow}
            gen_tr = None
            if v in STORED:
                gv, gen_tr = gen, kp_tracks(u.get("gen_tracks"))
            else:
                gv, rec["neg"] = N.make(v, gen, rm, neg_seed(u["unit"], v))
            gs = resize(gv, hw)
            curves = self.ops.fidelity_curves(gs, src_s, rm_s, fam, om_s, self.lpips)
            curves.update(self.ops.temporal_curves(gs, src_s, bw, fw, rm_s, om_s))
            if gen_tr is not None and src_tr is not None and kv is not None:
                keys, mc = motion_keys(gen_tr, src_tr, kv, gt, diag)
                rec.update(keys)
                curves.update(mc)
            rec["metrics"] = VQ.summarize(curves, fam)
            rec.update(view_scores(src, gv))
            rec["luma"] = VQ.frame_luma(gv)
            rec["curves"] = {k: _round(c) for k, c in curves.items()}
            rec["unit_s"] = round(time.time() - t0, 2)
            save_json(d / f"{v}.json", rec)
        return len(variants)


    def coarse_flow(self, frames: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        """Flow t+1 -> t on the GHOST_FLOW_SCALE grid, upsampled to the analysis grid (ghost_motion only)."""
        return VQ.upsample_flow(self.raft.backward(resize(frames, flow_hw(hw))), hw)

    def struct_unit(self, u, gen, src_s, rm, rm_s, om_s, hw, key, stride, fam, base, d, variants, t_load) -> int:
        fk = (key, stride, hw)
        if fk not in self.flow_cache:
            t0 = time.time()
            self.flow_cache = {fk: (self.coarse_flow(src_s, hw), self.depth(src_s), round(time.time() - t0, 2))}
        bw_src, d_src, t_src = self.flow_cache[fk]
        for v in variants:
            t0 = time.time()
            rec = {**base, "rev": STRUCT_REV, "variant": v, "hw": list(hw), "t_load_s": round(t0 - t_load, 2),
                   "t_src_s": t_src}
            gv = gen
            if v not in STORED:
                gv, rec["neg"] = N.make(v, gen, rm, neg_seed(u["unit"], v))
            gs = resize(gv, hw)
            curves = VQ.structure_curves(gs, src_s, self.depth(gs), d_src, rm_s, om_s, fam, self.coarse_flow(gs, hw),
                                         bw_src)
            if fam == "robot_appearance":
                curves.update(self.ops.robot_fidelity_curves(gs, src_s, rm_s, self.lpips))
            rec["metrics"] = VQ.summarize(curves, fam)
            rec["gate_na"] = sorted(k for k in rec["metrics"] if not VQ.gate_applicable(k, fam))
            rec["curves"] = {k: _round(c) for k, c in curves.items()}
            rec["unit_s"] = round(time.time() - t0, 2)
            save_json(d / f"{v}.struct.json", rec)
        return len(variants)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--claims-tag", default="a")
    ap.add_argument("--track", action="store_true", help="re-track the negatives with the v8 CoWTracker passes")
    ap.add_argument("--struct", action="store_true", help="structure / hallucination curves (<variant>.struct.json)")
    ap.add_argument("--depth-model", default=DEPTH_MODEL)
    ap.add_argument("--backend", default="numpy", choices=["numpy", "torch"],
                    help="numpy: metrics/video_quality.py reference (validation); torch: video_quality_torch.py on the GPU")
    ap.add_argument("--stale-h", type=float, default=2.0)
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--gpu-label", default="", help="unused; makes the GPU index visible to pgrep")
    args = ap.parse_args()
    out = Path(args.out)
    claims = out / f"_claims_{args.claims_tag}"
    claims.mkdir(parents=True, exist_ok=True)
    import torch

    hold = torch.empty(int(2.5 * 2**30), dtype=torch.uint8, device="cuda")  # look busy to idle-GPU pollers at once
    w = Worker(args)
    del hold
    host, pid = socket.gethostname(), os.getpid()
    groups = [json.loads(x) for x in Path(args.jobs).read_text().splitlines() if x.strip()]
    n_ok = n_err = 0
    for grp in groups:
        if M8.stop(out):
            break
        if not any(w.todo(u) for u in grp["units"]):
            continue
        cdir = claims / grp["gid"]
        try:
            os.mkdir(cdir)
            beat = cdir / "owner"
        except FileExistsError:
            beat = M8.retake(cdir, host, args.stale_h * 3600)
            if beat is None:
                continue
        for u in grp["units"]:
            beat.write_text(f"{host} {pid} {time.time():.0f}\n")
            err = out / "_errors" / u["set"] / u["model"] / f"{u['unit']}{'.track' if args.track else '.struct' if args.struct else ''}.txt"
            vs = w.todo(u)
            if not vs or (err.exists() and not args.retry_errors):
                continue
            t0 = time.time()
            try:
                n_ok += w.unit(grp["root"], u, vs)
                print(f"[v9] {u['set']}/{u['model']}/{u['unit']} ok {len(vs)} variants {time.time() - t0:.1f}s",
                      flush=True)
            except Exception:
                n_err += 1
                tb = traceback.format_exc()
                print(f"[v9] {u['set']}/{u['model']}/{u['unit']} FAILED\n{tb}", flush=True)
                if "out of memory" in tb.lower():
                    torch.cuda.empty_cache()
                    continue
                err.parent.mkdir(parents=True, exist_ok=True)
                err.write_text(f"{host} {pid}\n{tb}")
        (cdir / "done").write_text(f"{host} {pid} {time.time():.0f}\n")
    print(f"[v9] worker exit ok={n_ok} err={n_err}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
