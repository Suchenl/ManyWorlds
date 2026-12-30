#!/usr/bin/env python3
"""Assemble one training arm of one task as a RoboTwin-format episode directory, so every upstream converter
(policy/DP process_data, policy/pi05 process_data, ACT, ...) reads it unchanged:

    <W_POL>/arms/<task>/<arm>/data/episode<i>.hdf5 + instructions/episode<i>.json + episodes.jsonl (provenance)

  episodes 0..49      the 50 official clean demos (symlinks, every arm)
  src                 nothing else
  mwv/mwu/mwr/mwvr/mwur  + the render episodes listed in renders_<arm>.<tag>.json (scripts/policy/select_renders.py):
                      head camera = generated video (output_canonical.mp4, RGB, resized to 320x240 like the D435
                      head camera), resampled back to the source frame rate (one frame per recorded control step);
                      joint state = the re-simulated recording of that demo (release.signals.read_robotwin, the same
                      signals the LeRobot exporter ships); wrist cameras copied from the official demo at the same
                      clip index (renders cover the head camera only; DP ignores wrist cameras)
  aug                 + K augmented copies of the source demos (K = mw_policy_common.K_EXTRA; round-robin over demos):
                      per-episode photometric jitter (brightness / contrast / saturation / hue / gamma / noise) and a
                      random resized crop on the head camera, constant within an episode
  augp                + the exact aug_v11 variants plus rule-based illumination (InternW0-Delta image_domain_jitter,
                      configs/data/robotwin.yaml): p=0.7 per-channel RGB gain in [0.8, 1.2] (mean-normalized) and
                      p=0.7 one smooth screen-space shadow (depth [0.15, 0.35], sigma [0.25, 0.6]), constant in an episode;
                      applied after the crop and before the photometric jitter, as there
  dr                  + K official domain-randomized demos (aloha-agilex_randomized_500, fixed-seed sample)
  mwk1/mwk3/mwk6      renders-per-demo scaling (render arms: up to k released renders of every demo)
  src100              + 50 clean demos from the upstream collector on the next seeds (scripts/policy/collect_src100.sh)

    python scripts/policy/assemble_arm.py --task beat_block_hammer --arm mwv [--tag v8] [--limit-src 50] [--limit-extra K]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "src"))

HEAD_WH = (320, 240)
CAMS = ("head_camera", "front_camera", "left_camera", "right_camera")


# --------------------------------------------------------------------------- io

def jpeg_list(frames_rgb: list[np.ndarray]) -> np.ndarray:
    """Upstream convention: cv2.imencode on the RGB array, so cv2.imdecode returns RGB order again."""
    import cv2

    enc = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for f in frames_rgb]
    return np.array(enc, dtype=f"S{max(map(len, enc))}")


def decode(bits: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(bits, np.uint8), cv2.IMREAD_COLOR)


def read_official(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        out = {"vector": f["joint_action/vector"][()]}
        for c in CAMS:
            if f"observation/{c}/rgb" in f:
                out[c] = list(f[f"observation/{c}/rgb"][()])
    return out


def write_episode(path: Path, vector: np.ndarray, cams: dict[str, np.ndarray]) -> None:
    import h5py

    tmp = path.with_suffix(".hdf5.tmp")
    with h5py.File(tmp, "w") as f:
        ja = f.create_group("joint_action")
        ja["left_arm"], ja["left_gripper"] = vector[:, :6], vector[:, 6]
        ja["right_arm"], ja["right_gripper"] = vector[:, 7:13], vector[:, 13]
        ja["vector"] = vector
        ob = f.create_group("observation")
        for c, arr in cams.items():
            ob.create_group(c)["rgb"] = arr
    os.replace(tmp, path)   # tmp is our own fresh file; path does not exist yet (checked by the caller)


def link(dst: Path, src: Path) -> None:
    if not dst.exists():
        os.symlink(src, dst)


# --------------------------------------------------------------------------- renders

def video_frames(path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def render_episode(rec: dict, official_ep: Path) -> tuple[np.ndarray, dict]:
    import cv2

    d = Path(rec["dir"])
    src = json.loads((C.source_dir(rec["source_id"]) / "source.json").read_text())
    s0, vec = clip_joint_state(src)                  # (n_src, 14) re-simulated joint state per recorded frame
    n_src = len(vec)
    vid = d / "output_canonical.mp4" if (d / "output_canonical.mp4").exists() else d / "output.mp4"
    gen = video_frames(vid)
    if len(gen) < 2:
        raise RuntimeError(f"unreadable video {vid}")
    k = np.round(np.linspace(0, len(gen) - 1, n_src)).astype(int)   # inverse of release.align ratio_linspace
    head = [cv2.resize(gen[i], HEAD_WH, interpolation=cv2.INTER_AREA) for i in k]
    cams = {"head_camera": jpeg_list(head)}
    off = read_official(official_ep)
    for c in ("left_camera", "right_camera"):
        if c in off:
            T = len(off[c])
            cams[c] = np.array([off[c][min(s0 + j, T - 1)] for j in range(n_src)])
    return vec, cams


def clip_joint_state(src: dict) -> tuple[int, np.ndarray]:
    """Rows of the raw recording (w4_frames.npz, not clipped) under source.mp4."""
    from manyworlds.release.signals import clip_range

    ex = src.get("extra") or {}
    s, e = clip_range(src)
    n = e - s
    q = np.load(ex["raw_frames"])["joint_action"].astype(np.float64)
    if len(q) < s + n:
        q = np.concatenate([q, q[-1:].repeat(s + n - len(q), 0)], 0)
    return s, q[s:s + n]


# --------------------------------------------------------------------------- 2D augmentation

def aug_params(rng: random.Random) -> dict:
    return {"b": rng.uniform(-0.25, 0.25), "c": rng.uniform(0.7, 1.3), "s": rng.uniform(0.6, 1.4),
            "h": rng.uniform(-12, 12), "g": rng.uniform(0.75, 1.33), "noise": rng.uniform(0.0, 0.02),
            "scale": rng.uniform(0.8, 1.0), "ratio": rng.uniform(0.92, 1.08), "cx": rng.random(), "cy": rng.random(),
            "seed": rng.randrange(1 << 30)}


def domain_params(rng: random.Random) -> dict:
    d = {}
    if rng.random() < 0.7:
        gains = [rng.uniform(0.8, 1.2) for _ in range(3)]
        d["rgb"] = [g / (sum(gains) / 3) for g in gains]
    if rng.random() < 0.7:
        d["shadow"] = {"x": rng.random(), "y": rng.random(), "sigma": rng.uniform(0.25, 0.6),
                       "depth": rng.uniform(0.15, 0.35)}
    return d


def apply_domain(x: np.ndarray, p: dict) -> np.ndarray:
    if "rgb" in p:
        x = x * np.asarray(p["rgb"], np.float32)
    if "shadow" in p:
        H, W = x.shape[:2]
        sh = p["shadow"]
        ys, xs = np.linspace(0, 1, H, dtype=np.float32)[:, None], np.linspace(0, 1, W, dtype=np.float32)[None]
        field = 1 - sh["depth"] * np.exp(-((xs - sh["x"]) ** 2 + (ys - sh["y"]) ** 2) / (2 * sh["sigma"] ** 2))
        x = x * field[..., None]
    return np.clip(x, 0, 1)


def augment(img: np.ndarray, p: dict, nrng: np.random.Generator) -> np.ndarray:
    import cv2

    H, W = img.shape[:2]
    area = p["scale"] * H * W
    w = int(min(W, round(np.sqrt(area * p["ratio"]))))
    h = int(min(H, round(np.sqrt(area / p["ratio"]))))
    x0, y0 = int(p["cx"] * (W - w)), int(p["cy"] * (H - h))
    x = cv2.resize(img[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    x = apply_domain(x, p)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + p["h"]) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * p["s"], 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    x = (x - 0.5) * p["c"] + 0.5 + p["b"]
    x = np.clip(x, 0, 1) ** p["g"]
    x = x + nrng.normal(0, p["noise"], x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def aug_episode(official_ep: Path, p: dict) -> tuple[np.ndarray, dict]:
    off = read_official(official_ep)
    nrng = np.random.default_rng(p["seed"])
    cams = {"head_camera": jpeg_list([augment(decode(b), p, nrng) for b in off["head_camera"]])}
    for c in ("left_camera", "right_camera"):
        if c in off:
            cams[c] = np.array(off[c])
    return off["vector"], cams


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm", required=True, choices=list(C.ARMS))
    ap.add_argument("--tag", default="v8", help="renders_<arm>.<tag>.json to read (render arms)")
    ap.add_argument("--extra", type=int, default=C.K_EXTRA, help="K for aug / dr")
    ap.add_argument("--limit-src", type=int, default=C.N_DEMOS)
    ap.add_argument("--limit-extra", type=int, default=0, help="cap the extra episodes (smoke tests)")
    ap.add_argument("--out", default=None, help="default <W_POL>/arms/<task>/<arm>")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t = args.task
    out = Path(args.out or C.W_POL / "arms" / t / args.arm)
    if (out / "episodes.jsonl").exists():
        raise SystemExit(f"{out} already assembled; pass a new --out")
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "instructions").mkdir(parents=True, exist_ok=True)
    cd = C.clean_dir(t)
    rows = []
    for ep in range(args.limit_src):
        link(out / "data" / f"episode{ep}.hdf5", cd / "data" / f"episode{ep}.hdf5")
        link(out / "instructions" / f"episode{ep}.json", cd / "instructions" / f"episode{ep}.json")
        rows.append({"episode": ep, "kind": "source", "official": f"{t}/clean_50/episode{ep}"})
    i = args.limit_src
    K = args.extra
    rng = random.Random(f"{args.seed}:{t}:{args.arm}")
    if args.arm in C.RENDER_ARMS:
        recs = json.loads((C.W_POL / "arms" / t / f"renders_{args.arm}.{args.tag}.json").read_text())
        recs = recs[:args.limit_extra] if args.limit_extra else recs
        seeds = C.episode_seeds(cd)
        for rec in recs:
            # a production source whose own seed did not replay used a fallback seed = another clean demo
            # (extra.seed); the source id keeps the planned episode number
            ex = json.loads((C.source_dir(rec["source_id"]) / "source.json").read_text()).get("extra") or {}
            ep = seeds.index(ex["seed"]) if ex.get("seed") in seeds else C.parse_source(rec["source_id"])["ep"]
            try:
                vec, cams = render_episode(rec, cd / "data" / f"episode{ep}.hdf5")
            except Exception as e:   # noqa: BLE001 - one bad unit must not stop the arm; it is logged
                rows.append({"kind": "render_failed", "unit": rec["unit"], "error": repr(e)[:300]})
                print("SKIP", rec["unit"], repr(e)[:200], flush=True)
                continue
            write_episode(out / "data" / f"episode{i}.hdf5", vec, cams)
            link(out / "instructions" / f"episode{i}.json", cd / "instructions" / f"episode{ep}.json")
            rows.append({"episode": i, "kind": "render", "unit": rec["unit"], "run": rec["run"], "status": rec["status"],
                         "source_episode": ep, "frames": int(len(vec))})
            print(f"[{i}] render {rec['unit']} {rec['status']} T={len(vec)}", flush=True)
            i += 1
    elif args.arm == "aug":
        K = min(K, args.limit_extra) if args.limit_extra else K
        for k in range(K):
            ep = k % args.limit_src
            p = aug_params(rng)
            vec, cams = aug_episode(cd / "data" / f"episode{ep}.hdf5", p)
            write_episode(out / "data" / f"episode{i}.hdf5", vec, cams)
            link(out / "instructions" / f"episode{i}.json", cd / "instructions" / f"episode{ep}.json")
            rows.append({"episode": i, "kind": "aug", "source_episode": ep, "params": p})
            print(f"[{i}] aug of episode{ep}", flush=True)
            i += 1
    elif args.arm == "augp":
        base = [r for r in map(json.loads, open(C.W_POL / "arms" / t / "aug_v11" / "episodes.jsonl")) if r["kind"] == "aug"]
        base = base[:args.limit_extra] if args.limit_extra else base
        K = len(base)
        drng = random.Random(f"{args.seed}:{t}:augp-domain")
        for r in base:
            ep = r["source_episode"]
            p = {**r["params"], **domain_params(drng)}
            vec, cams = aug_episode(cd / "data" / f"episode{ep}.hdf5", p)
            write_episode(out / "data" / f"episode{i}.hdf5", vec, cams)
            link(out / "instructions" / f"episode{i}.json", cd / "instructions" / f"episode{ep}.json")
            rows.append({"episode": i, "kind": "aug", "source_episode": ep, "params": p, "base_episode": r["episode"]})
            print(f"[{i}] aug+ of episode{ep} {sorted(set(p) - set(r['params']))}", flush=True)
            i += 1
    elif args.arm == "dr":
        K = min(K, args.limit_extra) if args.limit_extra else K
        rd = C.rand_dir(t)
        n_rand = len(C.episode_seeds(rd))
        for ep in sorted(rng.sample(range(n_rand), min(K, n_rand))):
            link(out / "data" / f"episode{i}.hdf5", rd / "data" / f"episode{ep}.hdf5")
            link(out / "instructions" / f"episode{i}.json", rd / "instructions" / f"episode{ep}.json")
            rows.append({"episode": i, "kind": "dr", "official": f"{t}/randomized_500/episode{ep}"})
            i += 1
    elif args.arm == "src100":
        # scripts/policy/collect_src100.sh: episodes 50..99 = upstream collector on the next clean seeds (no language
        # instructions: DP does not read them)
        sd = C.W_POL / "src100_collect" / t / "mw_src100_clean" / "data"
        for ep in range(C.N_DEMOS, 2 * C.N_DEMOS):
            link(out / "data" / f"episode{i}.hdf5", sd / f"episode{ep}.hdf5")
            rows.append({"episode": i, "kind": "src_extra", "collected": str(sd / f"episode{ep}.hdf5")})
            i += 1
    with (out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_ok = sum(r["kind"] != "render_failed" for r in rows)
    print(f"{t}/{args.arm}: {n_ok} episodes ({n_ok - args.limit_src} extra, K={K}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
