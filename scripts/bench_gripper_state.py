#!/usr/bin/env python3
"""W1: validate gripper-state readers on source videos against GT finger qpos.

    python scripts/bench_gripper_state.py split                      # calibration + eval sample (CPU)
    python scripts/bench_gripper_state.py feats --shard 0 --nshard 3 # DINOv3 crop features (GPU)
    python scripts/bench_gripper_state.py probe                      # fit on calibration, score eval (CPU)
    python scripts/bench_gripper_state.py sam2|locate|vlm --shard ... # other readers on eval sources (GPU)
    python scripts/bench_gripper_state.py report

Everything is written under outputs/bench/cache/w1/grip/. Eval sources never enter probe training.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.metrics import gripper_state as G  # noqa: E402

SOURCES = REPO / "outputs/bench/sources"
OUT = REPO / "outputs/bench/cache/w1/grip"
FEAT_RES = 224
VIEW_RES = 512
JITTER = (0.1, 0.1)
SUBSAMPLE = 3            # frame stride for the per-image readers (locate, vlm)
VLM_BATCH = 8
LOCATE_PHRASE = "robot gripper finger"


def read_video(path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    return np.stack(frames)


def load_split() -> dict:
    return json.loads((OUT / "split.json").read_text())


def shard(items: list, args) -> list:
    return items[args.shard::args.nshard]


# ----------------------------------------------------------------------------- split

def cmd_split(args) -> None:
    cal = json.loads((REPO / "configs/bench/sources_calibration.json").read_text())["sources"]
    calib = [s for v in cal.values() for s in v if (SOURCES / s / "source.json").exists()]
    cal_eps = {re.sub(r"-(left|right|wrist|head)$", "", s) for s in calib}
    rng = np.random.default_rng(0)
    rc, rt = defaultdict(list), defaultdict(list)
    for s in sorted(os.listdir(SOURCES)):
        if not (SOURCES / s / "source.json").exists() or s in calib or re.sub(r"-(left|right|wrist|head)$", "", s) in cal_eps:
            continue
        rec = json.loads((SOURCES / s / "source.json").read_text())
        if rec["tier"] == "calibration":
            continue
        if s.startswith("rc-"):
            rc[(rec["task"], rec["camera"] == "eye_in_hand")].append(s)
        elif s.startswith("rt-"):
            rt[(s.split("-")[1], rec["camera"] == "head_camera")].append(s)
    smoke = ["rc-PickPlaceCounterToSink-ep000047-left", "rc-OpenDrawer-ep000020-left", "rc-CloseFridge-ep000024-left"]
    ev = [s for s in smoke if (SOURCES / s / "source.json").exists()]
    for (task, wrist), v in sorted(rc.items()):
        pick = [x for x in v if x not in ev]
        if pick and (not wrist or len([e for e in ev if e.endswith("-wrist")]) < 3):
            ev.append(pick[int(rng.integers(len(pick)))])
    for key, v in sorted(rt.items()):
        ev.append(v[int(rng.integers(len(v)))])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps({"calibration": calib, "eval": ev}, indent=1))
    print(f"calibration {len(calib)}  eval {len(ev)} (rc {sum(s.startswith('rc-') for s in ev)}, rt {sum(s.startswith('rt-') for s in ev)})")


# ----------------------------------------------------------------------------- DINOv3 features

def arm_meta(sid: str, arms: list[G.ArmTrack]) -> dict:
    return {"source_id": sid, "embodiment": [a.embodiment for a in arms], "column": [a.column for a in arms],
            "size": [a.size for a in arms]}


def cmd_feats(args) -> None:
    split = load_split()
    items = [(s, "calibration") for s in split["calibration"]] + [(s, "eval") for s in split["eval"]]
    dino = G.DinoFeatures(grid=args.grid)
    d = OUT / args.feat_dir
    d.mkdir(parents=True, exist_ok=True)
    for sid, part in shard(items, args):
        f = d / f"{sid}.npz"
        if f.exists():
            continue
        t0 = time.time()
        arms = G.source_arms(SOURCES / sid)
        frames = read_video(SOURCES / sid / "source.mp4")
        out = {"meta": json.dumps(arm_meta(sid, arms))}
        views = [("gt", (0.0, 0.0))] + [(f"j{k}", JITTER) for k in range(2 if part == "calibration" else 1)]
        for i, a in enumerate(arms):
            n = min(len(frames), len(a.center))
            for name, jit in views:
                crops, _ = G.crop_frames(frames[:n], a.center[:n], a.size, args.feat_res, jit, seed=zlib.crc32(f"{sid}{i}{name}".encode()))
                out[f"a{i}_{name}"] = dino(crops)
            out[f"a{i}_valid"], out[f"a{i}_closed"] = a.valid[:n], a.closed[:n]
            out[f"a{i}_cmd"], out[f"a{i}_ap"] = a.closed_cmd[:n], a.aperture_m[:n]
        np.savez_compressed(f, **out)
        print(f"[feats] {sid} arms={len(arms)} {time.time() - t0:.1f}s", flush=True)


def cmd_tipvis(args) -> None:
    split = load_split()
    d = OUT / "tipvis"
    d.mkdir(parents=True, exist_ok=True)
    for sid in shard(split["calibration"] + split["eval"], args):
        arms = G.source_arms(SOURCES / sid)
        out = {f"a{i}": (a.tips_visible if a.tips_visible is not None else np.ones(len(a.valid), bool))
               for i, a in enumerate(arms)}
        np.savez_compressed(d / f"{sid}.npz", **out)
        print(f"[tipvis] {sid} " + " ".join(f"{v.mean():.2f}" for v in out.values()), flush=True)


def usable(sid: str, i: int, z) -> np.ndarray:
    """Frames where the gripper centre is in frame and both fingertips are unoccluded."""
    v = z[f"a{i}_valid"].copy()
    f = OUT / "tipvis" / f"{sid}.npz"
    if f.exists():
        tv = np.load(f)[f"a{i}"]
        n = min(len(v), len(tv))
        v[:n] &= tv[:n]
        v[n:] = False
    return v


def iter_feats(sids: list[str], feat_dir: str = "feats"):
    for sid in sids:
        f = OUT / feat_dir / f"{sid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        for i, emb in enumerate(meta["embodiment"]):
            yield sid, i, emb, z


def cmd_probe(args) -> None:
    split = load_split()
    xs, ys, groups = [], [], []
    for sid, i, emb, z in iter_feats(split["calibration"], args.feat_dir):
        v = usable(sid, i, z)
        for name in ("gt", "j0", "j1"):
            xs.append(center_feats(z[f"a{i}_{name}"], v)[v])
            ys.append(z[f"a{i}_closed"][v])
            groups += [sid.rsplit("-", 1)[0]] * int(v.sum())
    x, y = np.concatenate(xs).astype(np.float32), np.concatenate(ys)
    print(f"[probe] train {len(x)} crops, closed {y.mean():.2f}", flush=True)
    # C chosen on grouped folds of the calibration set only
    ug = np.array(sorted(set(groups)))
    gidx = np.searchsorted(ug, np.array(groups))
    fold = np.random.default_rng(0).permutation(len(ug))[gidx] % 4
    best = None
    for c in (0.001, 0.01, 0.1):
        accs = []
        for k in range(4):
            p = G.LinearProbe.fit(x[fold != k], y[fold != k], c)
            accs.append(G.balanced_accuracy(p.predict(x[fold == k]) < 0.5, y[fold == k]))
        m = float(np.mean(accs))
        print(f"[probe] C={c} cv bal-acc {m:.3f}", flush=True)
        if best is None or m > best[1]:
            best = (c, m)
    probe = G.LinearProbe.fit(x, y, best[0])
    probe.save(OUT / "probe_dinov3.npz")
    rows = []
    for sid, i, emb, z in iter_feats(split["eval"], args.feat_dir):
        row = {"source_id": sid, "arm": i, "embodiment": emb}
        v = usable(sid, i, z)
        for name in ("gt", "j0"):
            o = probe.predict(center_feats(z[f"a{i}_{name}"], v))
            row[f"probe_{name}"] = G.balanced_accuracy(o < 0.5, z[f"a{i}_closed"], v)
            row[f"probe_{name}_smooth"] = G.balanced_accuracy(G.median_smooth(o) < 0.5, z[f"a{i}_closed"], v)
            np.save(OUT / args.feat_dir / f"{sid}.a{i}.probe_{name}.npy", o.astype(np.float32))
        row["cmd_vs_qpos"] = G.balanced_accuracy(z[f"a{i}_cmd"], z[f"a{i}_closed"], v)
        row["n"] = int(v.sum())
        row["closed_frac"] = float(z[f"a{i}_closed"][v].mean()) if v.any() else None
        rows.append(row)
    (OUT / "probe_eval.json").write_text(json.dumps({"C": best[0], "cv": best[1], "rows": rows}, indent=1))
    print(f"[probe] C={best[0]} eval rows {len(rows)}", flush=True)


def center_feats(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Subtract the per-video mean over usable frames: removes scene / viewpoint identity, which a
    probe trained on few calibration scenes otherwise latches onto."""
    x = np.asarray(x, np.float32)
    return x - (x[v].mean(0) if v.any() else x.mean(0))


# ----------------------------------------------------------------------------- SAM 2.1 / LocateAnything / VLM

def eval_arms(args):
    split = load_split()
    for sid in shard(sum((split.get(p, []) for p in args.parts.split(",")), []), args):
        arms = G.source_arms(SOURCES / sid)
        if not arms:
            continue
        frames = read_video(SOURCES / sid / "source.mp4")
        yield sid, arms, frames


def first_tip_frame(a: G.ArmTrack) -> int | None:
    ok = a.valid & np.isfinite(a.tips).all((1, 2))
    return int(np.argmax(ok)) if ok.any() else None


def cmd_sam2(args) -> None:
    from manyworlds.bench.metrics.segment import Sam2PromptSegmenter

    seg = Sam2PromptSegmenter()
    d = OUT / "sam2"
    d.mkdir(parents=True, exist_ok=True)
    for sid, arms, frames in eval_arms(args):
        for i, a in enumerate(arms):
            f = d / f"{sid}.a{i}.npz"
            f0 = first_tip_frame(a)
            if f.exists() or f0 is None:
                continue
            t0 = time.time()
            n = min(len(frames), len(a.center))
            crops, maps = G.crop_frames(frames[:n], a.center[:n], a.size, VIEW_RES)
            tips = np.stack([G.apply_affine(maps[f0], a.tips[f0, k]) for k in (0, 1)])
            prompts = {1: {"frame": f0, "points": tips[[0, 1]], "labels": [1, 0]},
                       2: {"frame": f0, "points": tips[[1, 0]], "labels": [1, 0]}}
            m = seg.segment(crops, prompts)
            c1, c2 = (_centroids(m[k]) for k in (1, 2))
            openness = np.linalg.norm(c1 - c2, axis=-1) / VIEW_RES
            np.savez_compressed(f, openness=openness.astype(np.float32), area1=m[1].reshape(n, -1).sum(1),
                                area2=m[2].reshape(n, -1).sum(1))
            print(f"[sam2] {sid} a{i} {time.time() - t0:.1f}s", flush=True)


def _centroids(m: np.ndarray) -> np.ndarray:
    out = np.full((len(m), 2), np.nan, np.float32)
    for t, x in enumerate(m):
        ys, xs = np.nonzero(x)
        if len(xs):
            out[t] = xs.mean(), ys.mean()
    return out


def cmd_locate(args) -> None:
    from PIL import Image

    from manyworlds.bench.pseudo_gt.locate import LocateAnything

    loc = LocateAnything()
    d = OUT / "locate"
    d.mkdir(parents=True, exist_ok=True)
    for sid, arms, frames in eval_arms(args):
        for i, a in enumerate(arms):
            f = d / f"{sid}.a{i}.npz"
            if f.exists():
                continue
            t0 = time.time()
            n = min(len(frames), len(a.center))
            idx = np.arange(0, n, SUBSAMPLE)
            crops, _ = G.crop_frames(frames[idx], a.center[idx], a.size, VIEW_RES)
            openness = np.full(len(idx), np.nan, np.float32)
            nbox = np.zeros(len(idx), np.int16)
            for k, c in enumerate(crops):
                boxes, _ = loc.ground(Image.fromarray(c), LOCATE_PHRASE, multi=True)
                nbox[k] = len(boxes)
                if len(boxes) >= 2:
                    ctr = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes])
                    dd = np.linalg.norm(ctr[:, None] - ctr[None], axis=-1)
                    openness[k] = dd.max() / VIEW_RES
                elif len(boxes) == 1:
                    openness[k] = 0.0
            np.savez_compressed(f, idx=idx, openness=openness, nbox=nbox)
            print(f"[locate] {sid} a{i} {len(idx)} crops {time.time() - t0:.1f}s", flush=True)


VLM_PROMPT = ("Each of the {n} images is a zoomed crop around the same robot gripper at a different time. "
              "For each image, in order, say whether the gripper fingers are open, partially closed, or closed. "
              "Reply with exactly {n} words separated by spaces, each one of: open partial closed.")


def cmd_vlm(args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import requests

    from manyworlds.bench.metrics.vlm_judge import encode_jpeg

    url = args.vlm_url.rstrip("/") + "/chat/completions"
    sess = requests.Session()
    sess.trust_env = False
    score = {"open": 1.0, "partial": 0.5, "partially": 0.5, "closed": 0.0}

    def ask(batch: np.ndarray) -> list[float]:
        content = [{"type": "image_url", "image_url": {"url": encode_jpeg(c, 512)}} for c in batch]
        content.append({"type": "text", "text": VLM_PROMPT.format(n=len(batch))})
        body = {"model": "ubench-judge", "messages": [{"role": "user", "content": content}], "temperature": 0.0,
                "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(5):
            try:
                r = sess.post(url, json=body, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        words = re.findall(r"open|partially|partial|closed", r.json()["choices"][0]["message"]["content"].lower())
        vals = [score[w] for w in words][: len(batch)]
        return vals + [np.nan] * (len(batch) - len(vals))

    d = OUT / "vlm"
    d.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for sid, arms, frames in eval_arms(args):
            for i, a in enumerate(arms):
                f = d / f"{sid}.a{i}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                n = min(len(frames), len(a.center))
                idx = np.arange(0, n, SUBSAMPLE)
                crops, _ = G.crop_frames(frames[idx], a.center[idx], a.size, VIEW_RES)
                batches = [crops[k:k + VLM_BATCH] for k in range(0, len(crops), VLM_BATCH)]
                openness = np.array(sum(pool.map(ask, batches), []), np.float32)
                np.savez_compressed(f, idx=idx, openness=openness)
                print(f"[vlm] {sid} a{i} {len(idx)} crops {time.time() - t0:.1f}s", flush=True)


# ----------------------------------------------------------------------------- silhouette probe

def cmd_split_extra(args) -> None:
    """Every other RoboTwin head-camera eval source (few RoboTwin arms have visible fingertips)."""
    split = load_split()
    have = set(split["calibration"]) | set(split["eval"])
    cal_eps = {re.sub(r"-(left|right|head)$", "", s) for s in split["calibration"]}
    extra = []
    for s in sorted(os.listdir(SOURCES)):
        if not s.startswith("rt-") or not s.endswith("-head") or s in have or re.sub(r"-head$", "", s) in cal_eps:
            continue
        p = SOURCES / s / "source.json"
        if p.exists() and json.loads(p.read_text())["tier"] != "calibration":
            extra.append(s)
    split["eval_rt_extra"] = extra
    (OUT / "split.json").write_text(json.dumps(split, indent=1))
    print(f"eval_rt_extra {len(extra)}")


def gt_robot_mask(sid: str, width: int) -> np.ndarray:
    gt = np.load(SOURCES / sid / "gt.npz", allow_pickle=True)
    return np.unpackbits(gt["robot_mask"], axis=-1, count=width).astype(bool)


def cmd_sam3masks(args) -> None:
    from manyworlds.bench.metrics.segment import ROBOT_BOX_TEXT, Sam3Segmenter, mask_to_box_xyxy

    seg = Sam3Segmenter()
    d = OUT / "sam3masks"
    d.mkdir(parents=True, exist_ok=True)
    split = load_split()
    for sid in shard(split["eval"] + split.get("eval_rt_extra", []), args):
        f = d / f"{sid}.npz"
        if f.exists():
            continue
        t0 = time.time()
        rec = json.loads((SOURCES / sid / "source.json").read_text())
        gm = gt_robot_mask(sid, rec["width"])
        box = mask_to_box_xyxy(gm[0])
        if box is None:
            continue
        try:
            m = seg.segment_box(str(SOURCES / sid / "source.mp4"), box, len(gm), rec["height"], rec["width"],
                                ROBOT_BOX_TEXT, select="union")
        except RuntimeError as e:
            print(f"[sam3] {sid} failed: {e}", flush=True)
            continue
        inter = (m & gm).reshape(len(gm), -1).sum(1)
        union = (m | gm).reshape(len(gm), -1).sum(1)
        np.savez_compressed(f, mask=np.packbits(m, axis=-1), iou=inter / np.maximum(union, 1))
        print(f"[sam3] {sid} iou {np.mean(inter / np.maximum(union, 1)):.3f} {time.time() - t0:.0f}s", flush=True)


def sil_arms(sid: str, views: dict[str, tuple]):
    """Yields (arm index, ArmTrack, usable (T,), {view: features}) for GT masks and, when cached, SAM 3.1."""
    rec = json.loads((SOURCES / sid / "source.json").read_text())
    arms = G.source_arms(SOURCES / sid)
    if not arms:
        return
    masks = {"gtmask": gt_robot_mask(sid, rec["width"])}
    f = OUT / "sam3masks" / f"{sid}.npz"
    if f.exists():
        masks["sam3"] = np.unpackbits(np.load(f)["mask"], axis=-1, count=rec["width"]).astype(bool)
    for i, a in enumerate(arms):
        n = min(len(masks["gtmask"]), len(a.center))
        v = a.valid[:n] & (a.tips_visible[:n] if a.tips_visible is not None else True)
        feats = {}
        for mname, m in masks.items():
            for vname, jit in views.items():
                c = a.center[:n]
                if jit[0] > 0:
                    rng = np.random.default_rng(zlib.crc32(f"{sid}{i}{vname}".encode()))
                    c = c + rng.normal(0, jit[0] * a.size, c.shape).astype(np.float32)
                feats[f"{mname}_{vname}"] = G.silhouette_features(m[:n], c, a.size)
        yield i, a, v, n, feats


def cmd_silprobe(args) -> None:
    split = load_split()
    xs, ys = [], []
    for sid in split["calibration"]:
        for i, a, v, n, feats in sil_arms(sid, {"gt": (0, 0), "j0": JITTER, "j1": JITTER}):
            for k in ("gtmask_gt", "gtmask_j0", "gtmask_j1"):
                xs.append(feats[k][v])
                ys.append(a.closed[:n][v])
    x, y = np.concatenate(xs), np.concatenate(ys)
    probe = G.SilhouetteProbe.fit(x, y)
    probe.save(OUT / "probe_silhouette.npz")
    print(f"[silprobe] train {len(x)} crops closed {y.mean():.2f}", flush=True)
    rows = []
    for part in ("eval", "eval_rt_extra"):
        for sid in split.get(part, []):
            for i, a, v, n, feats in sil_arms(sid, {"gt": (0, 0), "j0": JITTER}):
                row = {"source_id": sid, "arm": i, "embodiment": a.embodiment, "part": part, "n": int(v.sum()),
                       "usable_frac": float(v.mean())}
                gt = a.closed[:n]
                for k, fx in feats.items():
                    o = probe.predict(fx)
                    row[k] = G.balanced_accuracy(G.median_smooth(o) < 0.5, gt, v) if v.any() else None
                    row[k + "_pred"] = (G.median_smooth(o) < 0.5)[v].tolist()
                row["gt"] = gt[v].tolist()
                rows.append(row)
    (OUT / "silprobe_eval.json").write_text(json.dumps(rows))
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        dom = "robocasa" if r["source_id"].startswith("rc-") else "robotwin"
        for k in [k for k in r if k.endswith("_pred")]:
            per[(dom, r["embodiment"])][k[:-5]].append((np.array(r[k], bool), np.array(r["gt"], bool)))
        per[(dom, r["embodiment"])]["_arms"].append((np.array([r["n"] > 0]), np.array([r["n"]])))
    table = {}
    for key, d in sorted(per.items()):
        arms = d.pop("_arms")
        row = {"arms_total": len(arms), "arms_usable": int(sum(a[0][0] for a in arms)),
               "frames": int(sum(a[1][0] for a in arms))}
        for k, lst in d.items():
            p = np.concatenate([a for a, _ in lst]) if lst else np.zeros(0, bool)
            g = np.concatenate([b for _, b in lst]) if lst else np.zeros(0, bool)
            ba = G.balanced_accuracy(p, g) if len(p) else None
            row[k] = None if ba is None else round(ba, 3)
        table[f"{key[0]}:{key[1]}"] = row
    (OUT / "silprobe_report.json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(k, v, flush=True)


def cmd_vlmreport(args) -> None:
    """VLM crop reader on every eval part, per domain:embodiment, on usable frames."""
    split = load_split()
    per = defaultdict(list)
    for part in ("eval", "eval_rt_extra"):
        for sid in split.get(part, []):
            for i, a in enumerate(G.source_arms(SOURCES / sid)):
                q = OUT / "vlm" / f"{sid}.a{i}.npz"
                if not q.exists():
                    continue
                zz = np.load(q)
                idx, o = zz["idx"], zz["openness"]
                v = G.arm_usable(a)[idx]
                dom = "robocasa" if sid.startswith("rc-") else "robotwin"
                per[f"{dom}:{a.embodiment}"].append((sid, (np.nan_to_num(o, nan=1.0) < 0.75)[v], a.closed[idx][v]))
    table = {}
    for key, lst in sorted(per.items()):
        p = np.concatenate([x[1] for x in lst])
        g = np.concatenate([x[2] for x in lst])
        ba = G.balanced_accuracy(p, g)
        per_arm = [G.balanced_accuracy(x[1], x[2]) for x in lst]
        table[key] = {"arms": len(lst), "arms_usable": int(sum(len(x[1]) > 0 for x in lst)), "frames": int(len(p)),
                      "closed_frac": round(float(g.mean()), 3) if len(g) else None,
                      "vlm": None if ba is None else round(ba, 3),
                      "vlm_arm_median": None if not [b for b in per_arm if b is not None]
                      else round(float(np.median([b for b in per_arm if b is not None])), 3)}
        print(key, table[key], flush=True)
    (OUT / "vlm_report.json").write_text(json.dumps(table, indent=1))


# ----------------------------------------------------------------------------- report

def cmd_report(args) -> None:
    split = load_split()
    per = defaultdict(lambda: defaultdict(list))   # embodiment -> reader -> [(pred, gt)]
    arms_n = defaultdict(int)
    cover = defaultdict(list)
    for sid in split["eval"]:
        f = OUT / "feats" / f"{sid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        for i, emb in enumerate(meta["embodiment"]):
            v, gt = usable(sid, i, z), z[f"a{i}_closed"]
            arms_n[emb] += 1
            cover[emb].append(v.mean())
            per[emb]["cmd"].append((z[f"a{i}_cmd"][v], gt[v]))
            for name in ("gt", "j0"):
                p = OUT / args.feat_dir / f"{sid}.a{i}.probe_{name}.npy"
                if p.exists():
                    o = np.load(p)
                    per[emb][f"probe_{name}"].append(((G.median_smooth(o) < 0.5)[v], gt[v]))
            s = OUT / "sam2" / f"{sid}.a{i}.npz"
            if s.exists():
                o = np.load(s)["openness"]
                per[emb]["sam2"].append((G.relative_closed(o)[v[: len(o)]], gt[: len(o)][v[: len(o)]]))
            for r in ("locate", "vlm"):
                q = OUT / r / f"{sid}.a{i}.npz"
                if q.exists():
                    zz = np.load(q)
                    idx, o = zz["idx"], zz["openness"]
                    pred = G.relative_closed(o) if r == "locate" else np.nan_to_num(o, nan=1.0) < 0.75
                    per[emb][r].append((pred[v[idx]], gt[idx][v[idx]]))
    table = {}
    for emb in sorted(per):
        table[emb] = {"arms": arms_n[emb], "usable_frac": round(float(np.mean(cover[emb])), 3)}
        for r, lst in per[emb].items():
            p = np.concatenate([a for a, _ in lst])
            g = np.concatenate([b for _, b in lst])
            table[emb][r] = None if G.balanced_accuracy(p, g) is None else round(G.balanced_accuracy(p, g), 3)
    (OUT / "report.json").write_text(json.dumps(table, indent=1))
    readers = ["cmd", "probe_gt", "probe_j0", "sam2", "locate", "vlm"]
    print("embodiment arms usable " + " ".join(readers))
    for emb, row in table.items():
        print(emb, row["arms"], row["usable_frac"], " ".join(str(row.get(r)) for r in readers))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "split_extra", "feats", "tipvis", "probe", "sam2", "locate", "vlm",
                                       "sam3masks", "silprobe", "vlmreport", "report"])
    ap.add_argument("--parts", default="eval")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18300/v1")
    ap.add_argument("--feat-dir", default="feats")
    ap.add_argument("--feat-res", type=int, default=FEAT_RES)
    ap.add_argument("--grid", type=int, default=0)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
