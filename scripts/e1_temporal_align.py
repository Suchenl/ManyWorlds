#!/usr/bin/env python3
"""E1 temporal/contact alignment for paper figure fig:temporal-action (CPU only, no GPU).

For one production unit (source demo + generated attempt/run), build a reproducible
alignment table of visible action/contact events: source-side events come from the
recorded GT (gripper close/release, contact onset/offset, object at rest); generated-side
event times are estimated from visible change signals (pixel diff + Farneback flow) on a
GT-guided object/gripper crop of the generated video. Also documents the source->generated
temporal resampling mapping used by the motion gate (nearest-frame resampling in
scripts/bench_score_preservation.py::align_to_source).

    python scripts/e1_temporal_align.py cases \
        --root ${MANYWORLDS_OUTPUT}/policy_rt \
        --run h3_sv_turbo --manifest-line 0 --manifest-line 12 ...   # candidate unit lines
    python scripts/e1_temporal_align.py unit --root <W> --run <run> --unit <unit_id> \
        [--frames-out outputs/e1_temporal/<unit>] [--md-out docs/e1_temporal/<unit>.md]

Outputs markdown (stdout or --md-out): event table source-time vs generated-time vs lag,
material paths, and explicit statements of what is not observable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]

CROP_OUT = 96
FLOW_WIN = int(__import__("os").environ.get("E1_EVENT_WINDOW", 5))  # frames either side of a source event
GEN_FPS_DEFAULT = 24.0


# ---------------------------------------------------------------- io helpers

def read_video(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    return np.stack(frames)


def probe_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return {"frames": n, "fps": fps, "dur_s": (n / fps if fps else None)}


def resample_map(n_gen: int, n_src: int) -> np.ndarray:
    """The mapping the motion gate uses: nearest generated frame for each source frame
    (scripts/bench_score_preservation.py::align_to_source)."""
    return np.round(np.linspace(0, n_gen - 1, n_src)).astype(int)


# ---------------------------------------------------------------- event extraction

def events_from_gt(gt: dict) -> list[dict]:
    """Visible events from recorded per-frame GT: gripper close/release, contact, rest."""
    evs = []
    fps = None  # filled by caller through .append
    gc = np.asarray(gt["gripper_closed"], bool)  # (T, 2)
    contact = np.asarray(gt["contact"], bool)     # (T,)
    rest = np.asarray(gt["object_at_rest"], bool) if "object_at_rest" in gt else None
    transitions = []
    for arm in range(gc.shape[1]):
        d = np.diff(gc[:, arm].astype(int))
        for i in np.nonzero(d != 0)[0]:
            transitions.append((i + 1, "close", f"arm{arm}") if d[i] > 0 else (i + 1, "release", f"arm{arm}"))
    dc = np.diff(contact.astype(int))
    for i in np.nonzero(dc != 0)[0]:
        transitions.append((i + 1, "contact_on", "object") if dc[i] > 0 else (i + 1, "contact_off", "object"))
    if rest is not None:
        dr = np.diff(rest.astype(int))
        for i in np.nonzero(dr != 0)[0]:
            transitions.append((i + 1, "rest_change", "object") if dr[i] > 0 else (i + 1, "rest_change", "object"))
    T = len(contact)
    for frame, kind, who in sorted(transitions):
        evs.append({"frame": int(min(frame, T - 1)), "kind": kind, "who": who})
    return evs


def signal_on_crop(gen: np.ndarray, centers_src: np.ndarray, src2gen: np.ndarray,
                   crop_out: int = CROP_OUT) -> dict:
    """Per-frame change signals (pix diff, Farneback flow magnitude) inside a square crop
    centered on the tracked point for each frame. Crop centers are defined on the source
    frame grid (GT object centroid); each generated frame uses the center of its nearest
    resampled source frame."""
    H, W = gen.shape[1:3]
    h2 = crop_out // 2
    inv = np.abs(src2gen[:, None] - np.arange(len(gen))[None, :]).argmin(axis=0)
    centers = centers_src[inv]
    pix, flow = [], []
    prev_gray = None
    for t in range(len(gen)):
        cx = int(np.clip(round(centers[t][0]), h2, W - h2 - 1))
        cy = int(np.clip(round(centers[t][1]), h2, H - h2 - 1))
        crop = gen[t][cy - h2:cy + h2, cx - h2:cx + h2]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if prev_gray is not None:
            pix.append(float(np.abs(gray - prev_gray).mean()))
            fl = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
            flow.append(float(np.linalg.norm(fl, axis=-1).mean()))
        else:
            pix.append(0.0)
            flow.append(0.0)
        prev_gray = gray
    return {"pix": np.array(pix), "flow": np.array(flow)}


def xcorr_lag(a: np.ndarray, b: np.ndarray, src_fps: float, gen_fps: float,
              src2gen: np.ndarray, max_lag_src: int = 20) -> dict:
    """Global visible-change misalignment: normalised cross-correlation of source and
    generated change signals (both on the source frame grid), over +-max_lag_src source
    frames. Positive lag = generated change happens later than source (in source frames,
    converted to seconds both ways)."""
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return {"lag_src_frames": 0, "lag_src_s": 0.0, "corr": 0.0}
    lags = range(-max_lag_src, max_lag_src + 1)
    best, best_c = 0, -2.0
    for L in lags:
        if L >= 0:
            x, y = a[L:], b[:len(b) - L]
        else:
            x, y = a[:len(a) + L], b[-L:]
        if len(x) < 4:
            continue
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
        if c > best_c:
            best_c, best = c, L
    return {"lag_src_frames": int(best), "lag_src_s": round(best / src_fps, 4), "corr": round(best_c, 4)}


def peak_lag(sig: np.ndarray, event_frame: int, src2gen: np.ndarray, window: int = FLOW_WIN) -> dict:
    g0 = int(src2gen[event_frame])
    lo, hi = max(1, g0 - window), min(len(sig) - 1, g0 + window)
    if hi <= lo:
        return {"gen_frame": g0, "lag_gen_frames": 0, "peak_val": float(sig[g0])}
    j = lo + int(np.argmax(sig[lo:hi + 1]))
    return {"gen_frame": j, "lag_gen_frames": int(j - g0), "peak_val": float(sig[j])}


# ---------------------------------------------------------------- per-unit analysis

def extract_frames(root: Path, run: str, rec: dict, out_dir: Path, crop_out: int = 240) -> list[dict]:
    """Material pack: dump PNG frames of source and generated video at every event
    (source event frame, resampled generated frame, detected generated peak frames)."""
    gen_dir = root / "generations" / run / rec["unit"]
    src_dir = root / "sources" / rec["source_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    src = read_video(src_dir / "source.mp4")
    gen = read_video(gen_dir / "output.mp4")
    gt = dict(np.load(src_dir / "gt.npz", allow_pickle=True))
    centers = np.asarray(gt["object_centroid"], np.float32)
    map_gen = np.array(rec["src2gen"]["map"])
    dumped = []

    def save(img, name, cx, cy):
        H, W = img.shape[:2]
        h2 = crop_out // 2
        cx = int(np.clip(cx, h2, W - h2 - 1))
        cy = int(np.clip(cy, h2, H - h2 - 1))
        crop = img[cy - h2:cy + h2, cx - h2:cx + h2]
        p = out_dir / name
        cv2.imwrite(str(p), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        dumped.append({"path": str(p), "center": [int(cx), int(cy)]})

    for e in rec["events"]:
        i = e["frame"]
        cx, cy = centers[i]
        tag = f"{e['kind']}_{e['who']}_f{i:03d}"
        save(src[i], f"source_{tag}.png", cx, cy)
        save(gen[e["gen_frame_mapped"]], f"gen_mapped_{tag}.png", cx, cy)
        for s in ("pix", "flow"):
            j = e[f"peak_{s}_gen_frame"]
            inv = int(np.abs(map_gen - j).argmin())
            save(gen[j], f"gen_{s}peak_{tag}.png", centers[inv][0], centers[inv][1])
    return dumped


def motion_profile(root: Path, run: str, rec: dict) -> dict | None:
    """Per-frame keypoint deviation between source GT and the generated video's tracked
    keypoints (motion_v8 v8 tracks, already on the source frame grid), plus the worst
    +-window. Label provenance: CoTracker pass (model), not human."""
    src_p = root / "motion_v8" / "_src" / f"{rec['source_id']}.s1.npz"
    trk_p = root / "motion_v8" / "_tracks" / run / f"{rec['unit']}.npz"
    if not src_p.exists() or not trk_p.exists():
        return None
    s = np.load(src_p, allow_pickle=True)
    t = np.load(trk_p, allow_pickle=True)
    src_dir = root / "sources" / rec["source_id"]
    gt = dict(np.load(src_dir / "gt.npz", allow_pickle=True))
    kp = np.asarray(gt["keypoints"], np.float32)
    vis = np.asarray(gt["keypoint_visible"], bool)
    # stored v8 tracks are sparse by construction: kf covers points visible in frame 0,
    # kb covers points visible in the last frame; use whichever has better coverage
    best = None
    for key in ("kf", "kb"):
        arr = np.asarray(t[key], np.float32)
        fin = np.isfinite(arr).all(-1)
        cov = float((fin & vis[:len(arr)]).sum() / max(1, vis[:len(arr)].sum()))
        if best is None or cov > best[0]:
            best = (cov, arr, fin, key)
    cov, arr, fin, key = best
    T = min(len(kp), len(arr))
    err = np.full(T, np.nan)
    for i in range(T):
        m = vis[i] & fin[i]
        if m.sum() >= 2:
            d = np.linalg.norm(kp[i][m] - arr[i][m], axis=-1)
            err[i] = float(d.mean())
    if np.all(np.isnan(err)):
        return {"coverage": round(cov, 3), "track_key": key, "note": "insufficient tracked points (>=2) per frame; per-frame profile not computable"}
    # worst window of 8 source frames by mean normalised error
    w = 8
    means = [np.nanmean(err[i:i + w]) for i in range(0, T - w + 1)]
    wi = int(np.nanargmax(means))
    diag = float(np.hypot(*np.asarray(gt["keypoints"]).shape[-2:]))
    return {"track_key": key, "coverage": round(cov, 3),
            "per_frame_mean_err_px": [None if np.isnan(v) else round(float(v), 2) for v in err],
            "err_norm_by_diag": round(float(np.nanmean(err)) / diag, 4),
            "worst_window": [wi, wi + w], "worst_window_mean_err_px": round(float(means[wi]), 2)}


def analyze_unit(root: Path, run: str, unit: str, manifest_lines: dict[str, int] | None = None) -> dict:
    gen_dir = root / "generations" / run / unit
    g = json.loads((gen_dir / "generation.json").read_text())
    src_dir = root / "sources" / g["source_id"]
    srec = json.loads((src_dir / "source.json").read_text())
    gt = dict(np.load(src_dir / "gt.npz", allow_pickle=True))
    src = read_video(src_dir / "source.mp4")
    gen = read_video(gen_dir / "output.mp4")

    n_src, n_gen = len(src), len(gen)
    src_fps = float(srec["fps"])
    gen_probe = probe_video(gen_dir / "output.mp4")
    gen_fps = gen_probe["fps"] or GEN_FPS_DEFAULT
    map_gen = resample_map(n_gen, n_src)  # source frame i -> generated frame map_gen[i]

    evs = events_from_gt(gt)
    centers = np.asarray(gt["object_centroid"], np.float32)
    if "keypoints" in gt:  # also track the closing arm's gripper links when available
        kp = np.asarray(gt["keypoints"], np.float32)
        vis = np.asarray(gt["keypoint_visible"], bool)
    else:
        kp = vis = None

    rec = {
        "unit": unit, "run": run, "source_id": g["source_id"], "seed": g.get("seed"),
        "n_src": n_src, "src_fps": round(src_fps, 4), "src_dur_s": round(n_src / src_fps, 4),
        "n_gen": gen_probe["frames"], "gen_fps": gen_fps, "gen_dur_s": round(gen_probe["dur_s"], 3),
        "src2gen": {"convention": "nearest-frame resample (align_to_source): gen_frame = round(linspace(0,Ngen-1,Nsrc))[src_frame]",
                    "map": map_gen.tolist()},
        "manifest_line": (manifest_lines or {}).get(unit),
        "events": [],
    }
    signals = signal_on_crop(gen, centers, map_gen)
    src_signals = signal_on_crop(src, centers, np.arange(n_src, dtype=int))
    for e in evs:
        i = e["frame"]
        row = dict(e)
        row["src_t_s"] = round(i / src_fps, 4)
        row["gen_frame_mapped"] = int(map_gen[i])
        row["gen_t_mapped_s"] = round(map_gen[i] / gen_fps, 4)
        for name in ("pix", "flow"):
            pl = peak_lag(signals[name], i, map_gen)
            row[f"peak_{name}_gen_frame"] = pl["gen_frame"]
            row[f"peak_{name}_lag_gen_frames"] = pl["lag_gen_frames"]
            row[f"peak_{name}_lag_gen_s"] = round(pl["lag_gen_frames"] / gen_fps, 4)
            row[f"peak_{name}_val"] = round(pl["peak_val"], 5)
        rec["events"].append(row)
    # global visible-change misalignment: cross-correlate source vs generated signals on the
    # source frame grid (generated signals resampled back onto source frames)
    rec["global_lag"] = {}
    for name in ("pix", "flow"):
        a = src_signals[name]
        b = signals[name][map_gen]
        rec["global_lag"][name] = xcorr_lag(a, b, src_fps, gen_fps, map_gen)
    mp = motion_profile(root, run, rec)
    if mp:
        rec["motion_profile"] = mp

    # gate + summary provenance
    gate = None
    gp = root / "gate_v11.jsonl"
    if gp.exists():
        for line in gp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("unit") == unit:
                gate = r
                break
    rec["gate"] = {k: gate.get(k) for k in ("status", "failed", "attempt", "version", "motion", "p_arm")
                   } if gate else None
    return rec


def md_table(rec: dict) -> str:
    L = []
    L.append(f"## {rec['unit']}")
    L.append("")
    L.append(f"- run/attempt: `{rec['run']}` (attempt {rec['gate']['attempt'] if rec['gate'] else '?'}, "
             f"seed {rec['seed']}), manifest line: {rec['manifest_line']}")
    L.append(f"- source: {rec['n_src']} frames @ {rec['src_fps']} fps ({rec['src_dur_s']} s)")
    L.append(f"- generated: {rec['n_gen']} frames @ {rec['gen_fps']} fps ({rec['gen_dur_s']} s)")
    L.append(f"- resample map (src frame -> gen frame): `{rec['src2gen']['convention']}`")
    if rec["gate"]:
        L.append(f"- gate_v11: status={rec['gate']['status']}, failed={rec['gate']['failed']}, "
                 f"motion={rec['gate']['motion']}, p_arm={rec['gate']['p_arm']}")
    L.append("")
    L.append(f"- global visible-change misalignment (xcorr on source grid): "
             f"pix lag={rec['global_lag']['pix']['lag_src_s']} s (corr {rec['global_lag']['pix']['corr']}), "
             f"flow lag={rec['global_lag']['flow']['lag_src_s']} s (corr {rec['global_lag']['flow']['corr']}); "
             f"positive = generated change later than source")
    if rec.get("motion_profile") and "err_norm_by_diag" in rec["motion_profile"]:
        m = rec["motion_profile"]
        L.append(f"- motion track profile (model CoTracker key `{m['track_key']}`, coverage {m['coverage']} of visible GT points, source grid): mean err {m['err_norm_by_diag']} "
                 f"(norm by frame diag), worst 8-frame window f{m['worst_window'][0]}-f{m['worst_window'][1]} "
                 f"mean {m['worst_window_mean_err_px']} px")
    elif rec.get("motion_profile"):
        L.append(f"- motion track profile: {rec['motion_profile']['note']} (coverage {rec['motion_profile']['coverage']})")
    L.append("")
    L.append("| event | who | src frame | src t (s) | gen frame (mapped) | gen t (s) | pix peak gen frame | pix lag (gen s) | flow peak gen frame | flow lag (gen s) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for e in rec["events"]:
        L.append(f"| {e['kind']} | {e['who']} | {e['frame']} | {e['src_t_s']} | {e['gen_frame_mapped']} | "
                 f"{e['gen_t_mapped_s']} | {e['peak_pix_gen_frame']} | {e['peak_pix_lag_gen_s']} | "
                 f"{e['peak_flow_gen_frame']} | {e['peak_flow_lag_gen_s']} |")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- candidate scan

def scan_cases(root: Path, run: str, limit: int) -> tuple[list[str], dict[str, int], dict[str, dict]]:
    """Candidate units: accepted control + motion-incompatible rejects from gate_v11."""
    rows, manifest_lines = [], {}
    for i, line in enumerate((root / "manifest.jsonl").read_text().splitlines()):
        if not line.strip():
            continue
        u = json.loads(line).get("unit_id")
        if u:
            manifest_lines[u] = i + 1  # 1-based
    for line in (root / "gate_v11.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("run") == run:
                rows.append(r)
    acc = [r for r in rows if r["status"] == "accepted" and (root / "generations" / run / r["unit"]).exists()]
    rej_motion = [r for r in rows if r["status"] == "rejected" and "motion_sym_pck03" in (r.get("failed") or [])
                  and (root / "generations" / run / r["unit"]).exists()]
    return acc, rej_motion, manifest_lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["unit", "scan"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", default="h3_sv_turbo")
    ap.add_argument("--unit")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--task", default=None, help="filter scan by task family substring of source_id")
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--frames-out", default=None, help="dump event PNG frames to this dir")
    args = ap.parse_args()
    root = Path(args.root)

    if args.cmd == "scan":
        acc, rej, _ = scan_cases(root, args.run, args.limit)
        if args.task:
            acc = [r for r in acc if args.task in r["unit"]]
            rej = [r for r in rej if args.task in r["unit"]]
        print("ACCEPTED (control candidates):")
        for r in acc[:args.limit]:
            print(" ", r["unit"], "p_arm=", round(r.get("p_arm") or 0, 4))
        print("REJECTED motion_sym_pck03 (action-incompatible candidates):")
        for r in rej[:args.limit]:
            print(" ", r["unit"], "p_arm=", round(r.get("p_arm") or 0, 4))
        return 0

    manifest_lines = {}
    mp = root / "manifest.jsonl"
    if mp.exists():
        for i, line in enumerate(mp.read_text().splitlines()):
            u = json.loads(line).get("unit_id")
            if u:
                manifest_lines[u] = i + 1
    rec = analyze_unit(root, args.run, args.unit, manifest_lines)
    text = md_table(rec)
    if args.frames_out:
        dumped = extract_frames(root, args.run, rec, Path(args.frames_out))
        text += "\nMaterial frames:\n" + "\n".join(f"- {d['path']}" for d in dumped) + "\n"
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())