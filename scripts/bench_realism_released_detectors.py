#!/usr/bin/env python
"""Released / training-free AIGV detectors on the robot contrast set (FORENSIC detector-side spec).

extract (remote GPU): per-video raw outputs for pool reals (holdout = eval, train = calibration reference) and
  generated contrast videos, following each method's official frame protocol:
    waverep  Corvi et al. NeurIPS'25, G4 ckpt (Pyramid-Flow/CogVideoX1.5/Allegro/OpenSora-Plan fakes, Panda70M reals);
             16 frames over the centred 2 s, centre crop / zero-pad to 504, mean frame logit.
    d3       Zheng et al. ICCV'25, training-free; first 16 consecutive frames, XCLIP-B/16, std of 2nd-order L2 diffs.
    stall    Ben Hayun et al. CVPR'26, training-free; DINOv3 ViT-L/16 CLS at 8 fps over the first 2 s (16 frames).
score (CPU): AUROC overall / per generator / per real source, real-vs-real source separability, STALL with the
  released VATEX calibration and with a robot calibration fit on pool train-split reals only (never eval sources).
"""

from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.realism.pool import load_pool  # noqa: E402
from manyworlds.bench.realism.probe import auroc  # noqa: E402

WEIGHTS = Path(os.path.expandvars("${MANYWORLDS_MODELS}"))
WAVEREP_CKPT = WEIGHTS / "WaveRep/weights_dinov2_G4.ckpt"
XCLIP = WEIGHTS / "microsoft/xclip-base-patch16"
DINOV3 = WEIGHTS / "facebook/dinov3-vitl16-pretrain-lvd1689m"
STALL_VATEX = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/STALL/precomputed/stall_params_vatex_dino_v3.npz"))
OUT = REPO / "outputs/bench/realism_released"
MODELS = REPO / "outputs/bench/realism_models"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_video(path: str) -> tuple[np.ndarray, float]:
    import av

    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 24.0
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return frames, fps


def items(pool: str, pool_canon: str, fake_canon: list[str]) -> list[dict]:
    entries, _ = load_pool(pool)
    canon = {r["id"]: r["canon"] for r in map(json.loads, Path(pool_canon).read_text().splitlines()) if r.get("ok")}
    out = [{"id": e.id, "path": canon[e.id], "fake": 0, "group": e.source, "split": e.split}
           for e in entries if e.label == 1 and e.id in canon]
    for m in fake_canon:
        for r in map(json.loads, Path(m).read_text().splitlines()):
            if r.get("ok"):
                out.append({"id": r["id"], "path": r["canon"], "fake": 1, "group": r["id"].split("/")[0], "split": "holdout"})
    return out


class WaveRep:
    def __init__(self, dev):
        import timm
        import torch

        m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", num_classes=1, pretrained=False, img_size=504)
        sd = torch.load(WAVEREP_CKPT, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = {k[6:]: v for k, v in sd["state_dict"].items() if k.startswith("model.")}
        m.load_state_dict(sd, strict=True)
        self.m, self.dev = m.to(dev).eval(), dev

    def __call__(self, v, fps):
        import torch

        T = len(v)
        if T > 16:
            c, half = T / fps / 2, min(1.0, T / fps / 2)
            idx = np.linspace(max(0, round((c - half) * fps)), min(T - 1, round((c + half) * fps)), 16).round().astype(int)
        else:
            idx = np.minimum(np.arange(16), T - 1)
        x = np.zeros((16, 504, 504, 3), np.float32)
        H, W = v.shape[1:3]
        sh, sw = max(0, (H - 504) // 2), max(0, (W - 504) // 2)
        h, w = min(H, 504), min(W, 504)
        dh, dw = (504 - h) // 2, (504 - w) // 2
        x[:, dh:dh + h, dw:dw + w] = v[idx, sh:sh + h, sw:sw + w] / 255.0
        x = torch.from_numpy((x - MEAN) / STD).permute(0, 3, 1, 2).to(self.dev)
        with torch.no_grad():
            return {"logits": self.m(x).view(-1).float().cpu().numpy()}


class D3:
    def __init__(self, dev):
        from transformers import XCLIPVisionModel

        self.m, self.dev = XCLIPVisionModel.from_pretrained(str(XCLIP)).to(dev).eval(), dev

    def __call__(self, v, fps):
        import cv2
        import torch

        # XCLIP's cross-frame attention groups inputs in blocks of 8 frames.
        v = v[:16] if len(v) >= 16 else v[np.minimum(np.arange(8), len(v) - 1)]
        H = v.shape[1]
        v = v[:, int(H * 0.1):H - int(H * 0.1)] if v.shape[2] <= H else v[:, :, int(v.shape[2] * 0.1):v.shape[2] - int(v.shape[2] * 0.1)]
        bgr = np.stack([cv2.resize(f[..., ::-1], (224, 224), interpolation=cv2.INTER_LINEAR) for f in v]).astype(np.float32) / 255.0
        x = torch.from_numpy((bgr - MEAN) / STD).permute(0, 3, 1, 2).to(self.dev)
        with torch.no_grad():
            e = self.m(pixel_values=x).pooler_output.float()
        d1 = (e[1:] - e[:-1]).norm(dim=-1)
        d2 = d1[1:] - d1[:-1]
        return {"score": np.array([d2.std().item()])}


class Stall:
    def __init__(self, dev):
        import torch
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(str(DINOV3), torch_dtype=torch.float32).to(dev).eval()
        self.dev = dev

    def __call__(self, v, fps):
        import torch
        import torch.nn.functional as F

        idx = np.minimum((np.arange(16) * fps / 8).round().astype(int), len(v) - 1)
        x = torch.from_numpy(v[idx]).permute(0, 3, 1, 2).float().div(255).to(self.dev)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = (x - torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)) / torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)
        with torch.no_grad():
            return {"emb": self.m(pixel_values=x).pooler_output.float().cpu().numpy()}


BUILD = {"waverep": WaveRep, "d3": D3, "stall": Stall}


def extract(args) -> None:
    rows = items(args.pool, args.pool_canon, args.fake_canon)
    if args.shard is not None:
        k, n = args.shard
        rows = rows[k::n]
    dets = {n: BUILD[n]("cuda") for n in args.detectors}
    res = {n: {} for n in dets}
    t0 = time.time()
    for i, r in enumerate(rows):
        v, fps = read_video(r["path"])
        for n, d in dets.items():
            res[n][r["id"]] = d(v, fps)
        if i % 200 == 0:
            print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.shard is None else f".{args.shard[0]}of{args.shard[1]}"
    for n, d in res.items():
        ids = sorted(d)
        np.savez(OUT / f"{n}{tag}.npz", ids=np.array(ids), **{k: np.stack([d[i][k] for i in ids]) for k in d[ids[0]]})
    print("done", len(rows), f"{time.time() - t0:.0f}s", flush=True)


def load_raw(name: str) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for f in sorted(OUT.glob(f"{name}*.npz")):
        z = np.load(f)
        for j, i in enumerate(z["ids"]):
            out[str(i)] = {k: z[k][j] for k in z.files if k != "ids"}
    return out


def fit_stall(embs: np.ndarray) -> dict:
    """STALL create_params.build_params: spatial whitening on 1 random frame / video, temporal on all unit diffs."""
    def whiten_fit(X):
        mu = X.mean(0)
        ev, V = np.linalg.eigh(np.cov((X - mu).T))
        o = np.argsort(ev)[::-1][:min(len(X) - 1, X.shape[1])]
        ev, V = ev[o], V[:, o]
        keep = ev > 0
        return mu, V[:, keep] / np.sqrt(ev[keep] + 1e-5)

    rng = np.random.RandomState(42)
    N, T, D = embs.shape
    mu_s, W_s = whiten_fit(embs[np.arange(N), rng.randint(0, T, N)].astype(np.float64))
    diffs = unit_diffs(embs)
    mu_t, W_t = whiten_fit(diffs.reshape(-1, D).astype(np.float64))
    return {"mu_spat": mu_s, "W_spat": W_s, "mu_temp": mu_t, "W_temp": W_t,
            "calib_ll_spat": loglik(embs, mu_s, W_s), "calib_ll_temp": loglik(diffs, mu_t, W_t)}


def unit_diffs(e: np.ndarray) -> np.ndarray:
    d = (e[:, 1:] - e[:, :-1]).astype(np.float32)
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.where(n == 0, 1.0, n)


def loglik(x, mu, W):
    y = (x - mu) @ W
    return -0.5 * (y.shape[-1] * np.log(2 * np.pi) + (y ** 2).sum(-1))


def stall_pfake(embs: np.ndarray, p: dict) -> np.ndarray:
    """1 - STALL final score (mean of spatial-MAX and temporal-MIN percentiles vs calibration)."""
    cs = np.sort(p["calib_ll_spat"].max(1))
    ct = np.sort(p["calib_ll_temp"].min(1))
    s = loglik(embs, p["mu_spat"], p["W_spat"]).max(1)
    t = loglik(unit_diffs(embs), p["mu_temp"], p["W_temp"]).min(1)
    final = 0.5 * (np.searchsorted(cs, s, "right") / len(cs) + np.searchsorted(ct, t, "right") / len(ct))
    return 1.0 - final


def metrics(rows: list[dict], s: dict[str, float]) -> dict:
    ev = [r for r in rows if r["split"] == "holdout" and r["id"] in s]
    y = np.array([r["fake"] for r in ev])
    x = np.array([s[r["id"]] for r in ev])
    g = np.array([r["group"] for r in ev])
    out = {"auroc": auroc(y, x), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
           "per_generator": {k: auroc(y[(y == 0) | (g == k)], x[(y == 0) | (g == k)]) for k in sorted(set(g[y == 1]))},
           "per_real_source": {k: auroc(y[(y == 1) | (g == k)], x[(y == 1) | (g == k)]) for k in sorted(set(g[y == 0]))}}
    real = y == 0
    rvr = {k: auroc((g[real] == k).astype(int), x[real]) for k in sorted(set(g[real])) if (g[real] == k).sum() >= 5}
    out["real_vs_real"] = rvr
    out["real_vs_real_max_dev"] = max(abs(v - 0.5) for v in rvr.values() if v is not None)
    return out


def score(args) -> None:
    rows = items(args.pool, args.pool_canon, args.fake_canon)
    table, per_video = {}, {}
    raw = {n: load_raw(n) for n in ("waverep", "d3", "stall")}
    if raw["waverep"]:
        per_video["waverep"] = {i: float(v["logits"].mean()) for i, v in raw["waverep"].items()}
    if raw["d3"]:
        per_video["d3"] = {i: float(v["score"][0]) for i, v in raw["d3"].items()}
    if raw["stall"]:
        ids = sorted(raw["stall"])
        E = np.stack([raw["stall"][i]["emb"] for i in ids]).astype(np.float64)
        z = np.load(STALL_VATEX)
        per_video["stall_vatex"] = dict(zip(ids, stall_pfake(E, {k: z[k] for k in z.files}).tolist()))
        train = {r["id"] for r in rows if r["fake"] == 0 and r["split"] == "train"}
        m = np.array([i in train for i in ids])
        p = fit_stall(E[m])
        per_video["stall_robot"] = dict(zip(ids, stall_pfake(E, p).tolist()))
        table["_stall_robot_calibration"] = {"n_videos": int(m.sum()), "source": "pool split=train reals (not eval-reserved)"}
        # per-source reference: a video (or the episode it was conditioned on) is scored against same-source reals
        src_of = {r["id"]: r["group"] for r in rows if r["fake"] == 0}
        src = np.array([src_of.get(i, src_of.get(i.split("/", 1)[1] if "/" in i else i, "")) for i in ids])
        ps = np.full(len(ids), np.nan)
        for s_ in sorted(set(src[m])):
            ps[src == s_] = stall_pfake(E[src == s_], fit_stall(E[m & (src == s_)]))
        per_video["stall_robot_per_source"] = {i: float(v) for i, v in zip(ids, ps) if np.isfinite(v)}
    sel = MODELS / "p_auth_selection_forensic.json"
    if sel.exists():
        for n, s in json.loads(sel.read_text())["per_video_p_fake"].items():
            per_video[f"{n}_forensic"] = s
    # equal-weight ensemble: each score -> percentile among pool train-split reals, then mean (no fitting on fakes)
    train_ids = [r["id"] for r in rows if r["fake"] == 0 and r["split"] == "train"]
    parts = [n for n in ("waverep", "d3", "stall_robot") if n in per_video]
    if parts:
        ens = {}
        common = set.intersection(*(set(per_video[n]) for n in parts))
        for n in parts:
            ref = np.sort([per_video[n][i] for i in train_ids if i in per_video[n]])
            for i in common:
                ens[i] = ens.get(i, 0.0) + np.searchsorted(ref, per_video[n][i], "right") / len(ref) / len(parts)
        per_video["ensemble_" + "+".join(parts)] = ens
    for n, s in per_video.items():
        table[n] = metrics(rows, s)
        print(n, round(table[n]["auroc"], 4), {k: round(v, 3) for k, v in table[n]["per_generator"].items()},
              "rvr_dev", round(table[n]["real_vs_real_max_dev"], 3), flush=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "p_auth_released.json").write_text(json.dumps({"table": table, "per_video_p_fake": per_video}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "score"])
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--pool-canon", default=str(REPO / "outputs/bench/realism_cache/pool.forensic_canon.jsonl"))
    ap.add_argument("--fake-canon", nargs="+",
                    default=[str(REPO / "outputs/bench/realism_contrast/contrast_videos.forensic.canon.jsonl")])
    ap.add_argument("--detectors", nargs="+", default=["waverep", "d3", "stall"])
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"))
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else score(args)


if __name__ == "__main__":
    main()
