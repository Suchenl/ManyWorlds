#!/usr/bin/env python
"""Run multi-view editing methods with an in-process frozen MiniMax-H3 Ref2VA (remote GPU only).

Methods (``--methods``, comma separated; params after ':' as k=v separated by ';'):
  indep                         every view edited on its own (baseline)
  canvas                        all views tiled into one split-screen clip, edited jointly, split back
  warp[:th=0.9;mode=clean;until=1.0;keep_robot=0]
                                anchor = indep edit of the anchor view; other views get the GT-geometry warp
                                of the anchor edit as known tokens (H3 retake path) and inpaint the rest
  refimg[:n=1]                  other views get anchor-edit frame(s) as <Picture k>
  refvid                        other views get the anchor-edit clip as <Video 2>
  warpref[:...]                 warp + refimg
  joint[:gap=1]                 multi-view as multi-shot: <Video k> = view k source, one target with V shots
                                in a single full-attention sequence (cross-view KV sharing for free)
  jointa[:warp=0;th;mode;until] joint, with the anchor shot fixed to the indep anchor edit as clean tokens
                                (+ optional GT warp of the anchor as known tokens in the other shots)
Workers share the task list through atomic claim dirs; several GPUs can run the same command.

  tgpu -c gpu-cluster -node 12 bash -lc 'cd <repo> && CUDA_VISIBLE_DEVICES=0 $H3PY experiments/multiview/run_h3.py \
      --methods indep,canvas --turbo'
"""
from __future__ import annotations

import argparse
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

from manyworlds.multiview import geometry as G  # noqa: E402
from manyworlds.multiview import prompts as P  # noqa: E402
from manyworlds.multiview.data import DATA, MV_OUT, list_episodes, load_meta, load_view  # noqa: E402

EDITS = ["scene", "material", "lighting"]
DEPENDENT = ("warp", "refimg", "refvid", "warpref", "jointa")


def parse_method(spec: str) -> tuple[str, dict, str]:
    name, _, rest = spec.partition(":")
    params = {}
    for kv in filter(None, rest.split(";")):
        k, _, v = kv.partition("=")
        params[k] = float(v) if v.replace(".", "", 1).isdigit() else v
    tag = name + ("" if not params else "_" + "_".join(f"{k}{params[k]:g}" if isinstance(params[k], float)
                                                        else f"{k}{params[k]}" for k in sorted(params)))
    return name, params, tag


def base_tag(params: dict) -> str:
    """Run tag whose outputs serve as anchor / SDEdit init (default: plain indep)."""
    return str(params.get("base", "indep"))


def read_video(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    try:
        return np.stack([f for f in r])
    finally:
        r.close()


def write_video(frames: np.ndarray, path: Path) -> None:
    from manyworlds.bench.sources.common import write_video as wv

    wv(frames, path, 24)


def resize_to(frames: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    if frames.shape[1:3] == (h, w):
        return frames
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])


def canvas_layout(views: list[str]) -> list[list[str | None]]:
    if len(views) == 2:
        return [views]
    padded = views + [None] * (4 - len(views))
    return [padded[:2], padded[2:4]]


def tile(frames: dict[str, np.ndarray], layout) -> np.ndarray:
    any_v = next(iter(frames.values()))
    grey = np.full_like(any_v, 128)
    rows = [np.concatenate([frames[v] if v else grey for v in row], axis=2) for row in layout]
    return np.concatenate(rows, axis=1)


def untile(canvas: np.ndarray, layout, h: int, w: int) -> dict[str, np.ndarray]:
    out = {}
    for r, row in enumerate(layout):
        for c, v in enumerate(row):
            if v:
                out[v] = canvas[:, r * h:(r + 1) * h, c * w:(c + 1) * w]
    return out


class Runner:
    def __init__(self, args):
        from manyworlds.multiview.h3_mv import H3MV

        self.args = args
        self.mv = H3MV(turbo=args.turbo, cpu_offload=getattr(args, "cpu_offload", False))
        self.data_root = Path(args.data_root) if getattr(args, "data_root", "") else DATA
        output_root = Path(args.output_root) if getattr(args, "output_root", "") else MV_OUT
        self.root = output_root / ("runs_turbo" if args.turbo else f"runs_s{args.steps}")

    def out_dir(self, tag: str, ep: str, edit: str) -> Path:
        return self.root / tag / f"{ep}__{edit}__seed{self.args.seed}"

    def job(self, **kw):
        from manyworlds.multiview.h3_mv import EditJob

        return EditJob(seed=self.args.seed, steps=self.args.steps, **kw)

    def run(self, name: str, params: dict, tag: str, ep_dir: Path, edit: str) -> dict:
        meta = load_meta(ep_dir)
        views = meta["views"]
        H, W = meta["height"], meta["width"]
        V = {v: load_view(ep_dir, v) for v in views}
        out, info = {}, {"method": name, "params": params, "views": views, "seconds": {}}
        if name == "indep":
            for v in views:
                sd = {"sdedit": float(params["s"])} if "s" in params else {}
                job = self.job(prompt=P.prompt_single(meta, v, edit), source=list(V[v]["rgb"]), height=H, width=W, **sd)
                out[v], info["seconds"][v] = self.mv.run(job)
                info.setdefault("prompts", {})[v] = job.prompt
        elif name == "canvas":
            layout = canvas_layout(views)
            src = tile({v: V[v]["rgb"] for v in views}, layout)
            job = self.job(prompt=P.prompt_canvas(meta, layout, edit), source=list(src),
                           height=src.shape[1], width=src.shape[2])
            gen, info["seconds"]["canvas"] = self.mv.run(job)
            write_video(gen, self.out_dir(tag, meta["episode_id"], edit) / "canvas.mp4")
            out = untile(resize_to(gen, *src.shape[1:3]), layout, H, W)
            info["layout"], info["prompt"] = layout, job.prompt
        elif name == "joint":
            job = self.job(prompt=P.prompt_joint(meta, views, edit), source=None, shots=[list(V[v]["rgb"]) for v in views],
                           height=H, width=W, shot_gap=float(params.get("gap", 1.0)), shot_pair=bool(int(params.get("pair", 0))), **self.shot_init(meta, views, edit, V, params))
            gen, info["seconds"]["joint"] = self.mv.run(job)
            out = dict(zip(views, gen))
            info["prompt"] = job.prompt
        elif name == "jointa":
            from manyworlds.multiview.h3_mv import Known

            anchor = str(params.get("anchor", meta["anchor_view"]))
            order = [anchor] + [v for v in views if v != anchor]
            adir = self.out_dir(base_tag(params), meta["episode_id"], edit)
            a_edit = resize_to(read_video(adir / f"{anchor}.mp4"), H, W)
            Lt = G.latent_t(len(a_edit))
            frames, masks = [list(a_edit)], [np.ones((Lt, H // 32, W // 32), np.float32)]
            for v in order[1:]:
                if int(params.get("warp", 0)):
                    k, stats = self.known(V[v], V[anchor], a_edit, params)
                    frames.append(k.frames)
                    masks.append(k.mask.astype(np.float32))
                    info.setdefault("known_stats", {})[v] = stats
                else:
                    frames.append(list(V[v]["rgb"]))
                    masks.append(np.zeros_like(masks[0]))
            known = Known(frames=frames, mask=np.concatenate(masks, 0), mode=str(params.get("mode", "clean")),
                          until=float(params.get("until", 1.0)))
            job = self.job(prompt=P.prompt_joint(meta, order, edit), source=None, shots=[list(V[v]["rgb"]) for v in order],
                           height=H, width=W, known=known, shot_gap=float(params.get("gap", 1.0)), shot_pair=bool(int(params.get("pair", 0))),
                           **self.shot_init(meta, order, edit, V, params))
            gen, info["seconds"]["joint"] = self.mv.run(job)
            out = dict(zip(order, gen))
            out[anchor] = a_edit
            info.update(prompt=job.prompt, anchor=anchor, anchor_from=str(adir), order=order)
        elif name in DEPENDENT:
            anchor = str(params.get("anchor", meta["anchor_view"]))
            adir = self.out_dir(base_tag(params), meta["episode_id"], edit)
            a_edit = resize_to(read_video(adir / f"{anchor}.mp4"), H, W)
            out[anchor] = a_edit
            info["anchor"], info["anchor_from"] = anchor, str(adir)
            for v in views:
                if v == anchor:
                    continue
                kw = {}
                npic = int(params.get("n", 1)) if name in ("refimg", "warpref") else 0
                if npic:
                    idx = np.linspace(0, len(a_edit) - 1, npic + 2)[1:-1].astype(int) if npic > 1 else [0]
                    kw["pictures"] = [a_edit[i] for i in idx]
                if name == "refvid":
                    kw["extra_videos"] = [list(a_edit)]
                if name in ("warp", "warpref"):
                    fill = None
                    if params.get("fill") == "indep":
                        fill = resize_to(read_video(adir / f"{v}.mp4"), H, W)
                    Vg = V
                    if params.get("geo"):
                        gdir = MV_OUT / f"data_{params['geo']}" / meta["episode_id"]
                        Vg = {k: load_view(gdir, k) for k in (v, anchor)}
                    kw["known"], stats = self.known(Vg[v], Vg[anchor], a_edit, params, fill=fill)
                    info.setdefault("known_stats", {})[v] = stats
                job = self.job(prompt=P.prompt_single(meta, v, edit, n_pictures=npic, n_videos=1 if name == "refvid" else 0,
                                                      anchor_view=anchor),
                               source=list(V[v]["rgb"]), height=H, width=W, **kw)
                out[v], info["seconds"][v] = self.mv.run(job)
                info.setdefault("prompts", {})[v] = job.prompt
        else:
            raise ValueError(name)
        return out, info

    def shot_init(self, meta, order, edit, V, params) -> dict:
        """SDEdit start for joint shots: init=src (source clips) or init=indep (independent edits), strength s."""
        init = params.get("init")
        if not init:
            return {}
        H, W = meta["height"], meta["width"]
        if init == "src":
            clips = [list(V[v]["rgb"]) for v in order]
        else:
            d = self.out_dir(base_tag(params), meta["episode_id"], edit)
            clips = [list(resize_to(read_video(d / f"{v}.mp4"), H, W)) for v in order]
        return {"sdedit": float(params.get("s", 0.8)), "sdedit_init": clips}

    def known(self, tgt: dict, anc: dict, a_edit: np.ndarray, params: dict, fill: np.ndarray | None = None):
        """``fill``: pixels outside the warp (default: the unedited source) — the VAE's receptive field lets
        them bleed into known tokens along the mask border."""
        from manyworlds.multiview.h3_mv import Known

        T = len(a_edit)
        if not (tgt["depth"] > 0).any():
            raise RuntimeError("no depth for warp (run estimate_geometry.py first)")
        comp = (tgt["rgb"] if fill is None else fill[:T]).copy()
        valid = np.zeros(tgt["depth"].shape, bool)
        for t in range(T):
            mx, my, ok = G.correspond(tgt, anc, t)
            w = G.warp(a_edit[t], mx, my, ok)
            comp[t][ok] = w[ok]
            valid[t] = ok
        mask = G.token_mask(valid, G.latent_t(T), thresh=float(params.get("th", 0.9)))
        if params.get("robot") == "src":
            rob = tgt["robot"][:T]
            comp[rob] = tgt["rgb"][:T][rob]
            mask = np.maximum(mask, G.token_mask(rob, G.latent_t(T), thresh=float(params.get("rth", 0.5))))
        if int(params.get("keep_robot", 0)):
            rob = G.token_mask(tgt["robot"], G.latent_t(T), thresh=0.5)
            mask = np.maximum(mask, rob)
        k = Known(frames=list(comp), mask=mask, mode=str(params.get("mode", "clean")), until=float(params.get("until", 1.0)))
        return k, {"pixel_valid": float(valid.mean()), "token_known": float(mask.mean())}


def tasks(args) -> list[tuple]:
    data_root = Path(args.data_root) if getattr(args, "data_root", "") else DATA
    eps = [p for p in list_episodes(data_root) if not args.episodes or p.name in args.episodes.split(",")]
    edits = args.edits.split(",")
    out = []
    for spec in args.methods.split(","):
        for ep in eps:
            dom = load_meta(ep)["domain"]
            for e in edits:
                out.append((spec, ep, P.edit_key(e, dom)))
    return out


def serve(a) -> int:
    """Keep the loaded H3 resident; execute job files (json with methods/episodes/edits/seed) dropped into
    outputs/multiview/queue/<turbo|s40>/ in name order, hot-reloading this repo's multiview code per job."""
    import importlib

    from manyworlds.multiview import h3_mv

    qdir = MV_OUT / "queue" / ("turbo" if a.turbo else f"s{a.steps}")
    qdir.mkdir(parents=True, exist_ok=True)
    pipe = Runner(a).mv.pipe
    print("SERVING", qdir, flush=True)
    while True:
        jobs = sorted(qdir.glob("*.json"))
        if (qdir / f"STOP_{socket.gethostname()}_{os.environ.get('CUDA_VISIBLE_DEVICES')}").exists() or \
                (qdir / "STOP").exists():
            return 0
        if not jobs:
            time.sleep(15)
            continue
        claimed = None
        for j in jobs:
            dst = j.with_suffix(f".run_{socket.gethostname()}_{os.getpid()}")
            try:
                os.rename(j, dst)
                claimed = dst
                break
            except OSError:
                continue
        if claimed is None:
            continue
        spec = json.loads(claimed.read_text())
        import importlib.util

        from manyworlds.multiview import data as D

        for m in (D, G, P, h3_mv):
            importlib.reload(m)
        ms = importlib.util.spec_from_file_location("mvrun", __file__)
        mod = importlib.util.module_from_spec(ms)
        ms.loader.exec_module(mod)
        sub = argparse.Namespace(**{**vars(a), **spec})
        runner = mod.Runner.__new__(mod.Runner)
        runner.args, runner.mv = sub, h3_mv.H3MV(turbo=a.turbo, pipe=pipe)
        runner.root = MV_OUT / ("runs_turbo" if a.turbo else f"runs_s{a.steps}")
        print("JOB", claimed.name, spec, flush=True)
        try:
            mod.run_queue(runner, sub)
        except Exception:
            traceback.print_exc()
        claimed.rename(claimed.with_suffix(".done"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="")
    p.add_argument("--episodes", default="")
    p.add_argument("--edits", default=",".join(EDITS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--turbo", action="store_true")
    p.add_argument("--max-tasks", type=int, default=10 ** 9)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--cpu-offload", action="store_true", help="for <=80 GB GPUs")
    p.add_argument("--data-root", default="", help="optional episode root; defaults to outputs/multiview/data")
    p.add_argument("--output-root", default="", help="optional run root; defaults to outputs/multiview")
    p.add_argument("--skip-ops", action="store_true", help="do not launch the legacy ops.sh sidecar")
    a = p.parse_args()
    if a.serve:
        return serve(a)
    return run_queue(Runner(a), a)


def run_ops() -> None:
    """Run experiments/multiview/ops.sh once per distinct content (first worker to claim it)."""
    import hashlib
    import subprocess

    ops = REPO / "experiments" / "multiview" / "ops.sh"
    if not ops.exists():
        return
    oid = hashlib.sha1(ops.read_bytes()).hexdigest()[:10]
    logs = MV_OUT / "logs"
    try:
        os.mkdir(logs / f"ops_{oid}.claim")
    except FileExistsError:
        return
    env = dict(os.environ, PYTHONPATH=f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}", OPS_ID=oid)
    with open(logs / f"ops_{oid}.log", "w") as fh:
        rc = subprocess.run(["bash", str(ops)], cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print("OPS", oid, rc, flush=True)


def run_queue(runner, a) -> int:
    if not getattr(a, "skip_ops", False):
        run_ops()
    if getattr(a, "exec", None):
        import subprocess

        env = dict(os.environ, PYTHONPATH=f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}")
        log = MV_OUT / "logs" / f"exec_{a.exec_name}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(a.exec, shell=True, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        print("EXEC", a.exec_name, rc, flush=True)
        return rc
    queue, done_n, waits = tasks(a), 0, 0
    while queue and done_n < a.max_tasks:
        if not getattr(a, "skip_ops", False):
            run_ops()
        spec, ep, edit = queue.pop(0)
        name, params, tag = parse_method(spec)
        od = runner.out_dir(tag, ep.name, edit)
        if (od / "done.json").exists():
            continue
        if name in DEPENDENT or params.get("init") == "indep":
            adir = runner.out_dir(base_tag(params), ep.name, edit)
            if not (adir / "done.json").exists():
                queue.append((spec, ep, edit))
                waits += 1
                if waits > 4 * len(queue) + 10:
                    print("anchor never appeared; giving up on", [q[1].name for q in queue], flush=True)
                    break
                time.sleep(20 if all(parse_method(q[0])[0] in DEPENDENT for q in queue) else 0)
                continue
        od.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(od / f".claim{len(list(od.glob('error*.txt')))}")
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            out, info = runner.run(name, params, tag, ep, edit)
            for v, frames in out.items():
                write_video(frames, od / f"{v}.mp4")
            info.update(episode=ep.name, edit=edit, seed=a.seed, turbo=a.turbo, steps=a.steps, host=socket.gethostname(),
                        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), wall_seconds=round(time.time() - t0, 1),
                        gpu_seconds=round(sum(info["seconds"].values()), 1))
            (od / "done.json").write_text(json.dumps(info, indent=1, default=str))
            done_n += 1
            print("DONE", tag, ep.name, edit, info["wall_seconds"], flush=True)
        except Exception:
            traceback.print_exc()
            (od / f"error_{int(time.time())}.txt").write_text(traceback.format_exc())
            print("FAIL", tag, ep.name, edit, flush=True)
    while getattr(a, "keepalive", 0) and not (MV_OUT / "queue" / "STOP_KEEPALIVE").exists():
        run_ops()
        time.sleep(30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
