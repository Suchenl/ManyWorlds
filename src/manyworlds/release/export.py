"""Package generated units (video + the source trajectory's recorded actions / states) as LeRobot v2.1.

Each generated unit ``generations/<root?>/<model>/<source_id>__<request_id>/`` becomes one episode:
  * video  = ``output_canonical.mp4`` (generator crop / resize inverted to the source geometry) when it
    exists, else ``output.mp4``. When the generator kept only some source frames (H3: <= 243), the clip is
    expanded to one frame per source frame (``temporal_expand``, default RIFE) and the dataset fps is the
    source fps; with ``temporal_expand="none"`` (the v1 81K release) it is copied unchanged at the
    generator's fps;
  * state / action = ``signals.read_signals(source)`` resampled to the generated frames with
    ``align.gen_to_source_index`` (columns ``source_frame_index`` / ``source_timestamp`` keep the map);
  * metadata = source, request, generator config, every verification score and the gate verdict
    (``meta/manyworlds_episodes.jsonl`` and the top-level ``manifest.jsonl``).

Accepted units go to ``<out>/release/<group>/``, the rest (rejected or not yet scored) to
``<out>/rejected/<group>/`` in the same format. A group is one action space (domain, embodiment,
state / action layout, video size, fps), because a LeRobot dataset has fixed feature shapes.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manyworlds.bench.paths import BENCH_OUT
from manyworlds.release import gate as G
from manyworlds.release import temporal_expand as TE
from manyworlds.release.align import gen_to_source_index
from manyworlds.release.lerobot_v21 import LeRobotV21Writer, probe_video, validate
from manyworlds.release.signals import Signals, SignalsUnavailable, load_source, read_signals

VIDEO_KEY = "observation.images.rendered"
SIM_CONDITIONS = {"clean", "randomized", "sim"}
VARIANTS = ("mild", "moderate", "strong")


@dataclass
class UnitRef:
    model: str
    root: str            # "" for generations/<model>, else the underscore root (e.g. "_object_pilot")
    unit: str
    path: Path

    @property
    def source_id(self) -> str:
        return self.unit.split("__", 1)[0]

    @property
    def request_id(self) -> str:
        return self.unit.split("__", 1)[1]


def unit_ref(path: str | Path, generations: Path = BENCH_OUT / "generations") -> UnitRef:
    p = Path(path).absolute()
    rel = p.relative_to(generations.absolute()).parts
    root, model = (rel[0], rel[1]) if rel[0].startswith("_") else ("", rel[0])
    return UnitRef(model=model, root=root, unit=p.name, path=p)


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


# --------------------------------------------------------------------------- metadata

def load_requests(*paths: Path) -> dict[str, dict]:
    out = {}
    for p in paths:
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out.setdefault(r["request_id"], r)
                    if r.get("unit_id"):
                        out[r["unit_id"]] = r  # dataset manifests reuse request_id across sources
    return out


def request_meta(gen: dict, request_id: str, requests: dict[str, dict], unit: str | None = None) -> dict:
    ex = gen.get("extra") or {}
    req = requests.get(unit) or requests.get(request_id, {})
    family, variant = req.get("family"), req.get("strength")
    if family is None:
        m = re.match(r"(.+)_(%s)$" % "|".join(VARIANTS), request_id)
        family, variant = (m.group(1), m.group(2)) if m else (ex.get("family", request_id), None)
    m = re.search(r"The requested visual variation is: (.*)", gen.get("prompt") or "")
    text = m.group(1).strip() if m else req.get("text", "")
    planned = any(ex.get(k) is not None for k in ("old_object", "new_object", "object_color", "object_material", "planner"))
    return {"edit_family": ex.get("family", family), "variant": variant, "request_id": request_id,
            "request_source": ex.get("request_source") or ("vlm" if planned else "library"),
            "edit_text": text, "fidelity_question": ex.get("fidelity_question") or req.get("fidelity_question"),
            "planner": {k: ex[k] for k in ("old_object", "new_object", "object_color", "object_material") if k in ex} or None}


def generator_meta(gen: dict) -> dict:
    ex = gen.get("extra") or {}
    srv = ex.get("server") or {}
    ckpt = ex.get("checkpoint") or srv.get("checkpoint")
    lora = srv.get("lora")
    steps = ex.get("steps") or srv.get("steps")
    return {"model": gen.get("model"), "track": gen.get("track"), "backbone": ex.get("backbone"),
            "adapter": ex.get("adapter"), "checkpoint": ckpt, "lora": lora, "config_version": ex.get("config_version"),
            "turbo": bool((lora and "turbo" in str(lora).lower()) or (ckpt and "turbo" in str(ckpt).lower())),
            "steps": steps, "seed": gen.get("seed"), "resolution_hw": ex.get("resolution"), "frames": ex.get("frames"),
            "fps": ex.get("fps"), "frame_policy": ex.get("frame_policy"), "seconds": gen.get("seconds"),
            "status": gen.get("status")}


def source_meta(src: dict) -> dict:
    ex = src.get("extra") or {}
    return {"source_id": src["source_id"], "source_dataset": ex.get("dataset") or src["domain"],
            "source_domain": src["domain"], "episode_key": ex.get("episode_key") or ex.get("published_episode"),
            "embodiment": src["embodiment"], "robot_description": src.get("robot_description", ""),
            "camera": src["camera"], "camera_moving": src.get("camera_moving"),
            "sim_or_real": "sim" if src.get("scene_condition") in SIM_CONDITIONS else "real",
            "scene_condition": src.get("scene_condition"), "task": src.get("task"),
            "task_sentence": src.get("task_sentence") or src.get("task"), "source_fps": src["fps"],
            "source_frames": src["num_frames"], "source_clip": (ex.get("clip") or {"start": 0, "end": src["num_frames"]}),
            "license": ex.get("license"), "license_non_commercial": ex.get("license_non_commercial"),
            "gt_kind": src.get("gt_kind")}


def group_key(src: dict, sig: Signals, vinfo: dict) -> str:
    names = stable_hash("|".join(sig.state_names) + "#" + "|".join(sig.action_names))[:6]
    emb = re.sub(r"[^a-z0-9]+", "-", src["embodiment"].lower()).strip("-")
    fps = int(round(vinfo["fps"]))
    return (f"{src['domain']}.{emb}.s{sig.state.shape[1]}a{sig.action.shape[1]}-{names}"
            f".{vinfo['width']}x{vinfo['height']}.{fps}fps")


# --------------------------------------------------------------------------- one unit

def build_sample(ref: UnitRef, sources_root: Path, requests: dict[str, dict], prefer_canonical: bool = True,
                 report: Path = G.REPORT, extra_score_dirs: tuple[Path, ...] = (), require_view: bool = False,
                 require_edit: bool = False, motion_dirs: tuple[Path, ...] = (), motion_rescue: bool = True,
                 motion_vlm_dirs: tuple[Path, ...] = (), temporal_expand: str = TE.DEFAULT_METHOD) -> dict:
    gen = json.loads((ref.path / "generation.json").read_text())
    if gen.get("status", "ok") != "ok":
        raise RuntimeError(f"generation status {gen.get('status')}")
    src = load_source(gen.get("source_id") or ref.source_id, sources_root)
    video, vfrom = ref.path / "output.mp4", "output.mp4"
    can = ref.path / "canonical.json"
    if prefer_canonical and can.exists():
        c = json.loads(can.read_text())
        cv = Path(c.get("video") or ref.path / "output_canonical.mp4")
        if not cv.exists():
            cv = ref.path / "output_canonical.mp4"
        if cv.exists():
            video, vfrom = cv, "output_canonical.mp4"
    vinfo = probe_video(video)
    if vinfo["fps"] is None or abs(vinfo["fps"] - round(vinfo["fps"])) > 1e-3:
        raise RuntimeError(f"non-integer video fps {vinfo['fps']}")
    sig = read_signals(src)
    idx, rule = gen_to_source_index(vinfo["frames"], int(src["num_frames"]), (gen.get("extra") or {}).get("frame_indices"))
    n_gen, expand = int(vinfo["frames"]), None
    if TE.needs_expand(rule, n_gen, int(src["num_frames"]), temporal_expand):
        n_src = int(src["num_frames"])
        full = ref.path / f"{Path(vfrom).stem}_full_{temporal_expand}.mp4"
        expand = TE.expand_video(video, idx.tolist(), n_src, full, float(src["fps"]), temporal_expand)
        video, vfrom = full, full.name
        vinfo = probe_video(video)
        if vinfo["frames"] != n_src or vinfo["fps"] is None or abs(vinfo["fps"] - round(vinfo["fps"])) > 1e-3:
            raise RuntimeError(f"expanded video has {vinfo['frames']} frames at {vinfo['fps']} fps, need {n_src}")
        idx, rule = np.arange(n_src, dtype=np.int64), f"{rule}+{expand.get('method', temporal_expand)}"
    req = request_meta(gen, ref.request_id, requests, ref.unit)
    g = G.evaluate(ref.model, ref.unit, req["edit_family"], ref.root, report, extra_score_dirs, require_view,
                   require_edit, motion_dirs=motion_dirs, motion_rescue=motion_rescue, motion_vlm_dirs=motion_vlm_dirs)
    src_fps = float(src["fps"])
    smeta = source_meta(src)
    meta = {
        "unit_id": f"{ref.root + '/' if ref.root else ''}{ref.model}/{ref.unit}",
        **smeta, **req,
        "generator": generator_meta(gen),
        "video": {"generated_from": vfrom, "frames": vinfo["frames"], "fps": vinfo["fps"], "width": vinfo["width"],
                  "height": vinfo["height"], "codec": vinfo["codec"]},
        "alignment": {"rule": rule, "n_generated": n_gen, "temporal_expand": expand, "n_source": int(src["num_frames"]),
                      "source_fps": src_fps, "dataset_fps": vinfo["fps"],
                      "robot_time_hz": round(len(idx) / (src["num_frames"] / src_fps), 4),
                      "source_frame_index": "column source_frame_index (index into source.mp4 / clip)",
                      "first_last_source_frame": [int(idx[0]), int(idx[-1])]},
        "signals": {"action_kind": sig.action_kind, "provenance": sig.provenance},
        "gate": {k: v for k, v in g.to_dict().items() if k != "metrics"},
        "metrics": g.metrics,
        "released": bool(g.passed),
    }
    return {"ref": ref, "src": src, "video": video, "vinfo": vinfo, "sig": sig, "idx": idx, "meta": meta,
            "group": group_key(src, sig, vinfo)}


# --------------------------------------------------------------------------- dataset

def export(units: list[UnitRef], out: Path, sources_root: Path = BENCH_OUT / "sources",
           requests: dict[str, dict] | None = None, prefer_canonical: bool = True, link_videos: bool = False,
           report: Path = G.REPORT, extra_score_dirs: tuple[Path, ...] = (), require_view: bool = False,
           require_edit: bool = False, motion_dirs: tuple[Path, ...] = (), motion_rescue: bool = True,
           motion_vlm_dirs: tuple[Path, ...] = (), temporal_expand: str = TE.DEFAULT_METHOD, log=print) -> dict:
    out = Path(out)
    if (out / "manifest.jsonl").exists():
        raise FileExistsError(f"{out} already holds an export; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    if requests is None:
        requests = load_requests(BENCH_OUT / "requests.jsonl", BENCH_OUT / "requests_object_draft.jsonl")
    writers: dict[tuple[str, str], LeRobotV21Writer] = {}
    manifest, failures = [], []
    for k, ref in enumerate(units):
        try:
            s = build_sample(ref, sources_root, requests, prefer_canonical, report, extra_score_dirs, require_view,
                             require_edit, motion_dirs, motion_rescue, motion_vlm_dirs, temporal_expand)
        except (SignalsUnavailable, RuntimeError, FileNotFoundError, KeyError, ValueError) as err:
            failures.append({"unit": ref.unit, "model": ref.model, "root": ref.root, "domain_hint": ref.source_id.split("-")[0],
                             "error": f"{type(err).__name__}: {err}"})
            log(f"[{k + 1}/{len(units)}] SKIP {ref.unit}: {err}")
            continue
        subset = "release" if s["meta"]["released"] else "rejected"
        key = (subset, s["group"])
        sig, idx, src = s["sig"], s["idx"], s["src"]
        if key not in writers:
            writers[key] = LeRobotV21Writer(out / subset / s["group"], fps=int(round(s["vinfo"]["fps"])),
                                            robot_type=src["embodiment"], video_key=VIDEO_KEY, video_info=s["vinfo"],
                                            state_names=sig.state_names, action_names=sig.action_names,
                                            link_videos=link_videos)
        w = writers[key]
        m = s["meta"]
        ep = w.add_episode(s["video"], sig.state[idx], sig.action[idx], m["task_sentence"] or src["task"],
                           extra_cols={"source_frame_index": idx, "source_timestamp": idx / float(src["fps"])},
                           meta=m, episode_fields={"source_id": m["source_id"], "unit_id": m["unit_id"],
                                                   "gate_status": m["gate"]["status"]})
        manifest.append({"subset": subset, "group": s["group"], "episode_index": ep,
                         "path": str((out / subset / s["group"]).relative_to(out)), **m})
        log(f"[{k + 1}/{len(units)}] {subset:8s} {s['group']}  ep{ep}  {ref.unit}  gate={m['gate']['status']}")
    for (subset, grp), w in writers.items():
        w.finalize({"subset": subset, "group": grp, "gate_version": G.GATE_VERSION, "video_key": VIDEO_KEY,
                    "temporal_expand": temporal_expand,
                    "note": "dataset fps = video fps (source fps when the clip was expanded); "
                            "robot time per frame in column source_timestamp"})
    with open(out / "manifest.jsonl", "w") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(out / "skipped_units.jsonl", "w") as f:
        for r in failures:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"out": str(out), "units": len(units), "exported": len(manifest), "skipped": len(failures),
               "release": sum(r["subset"] == "release" for r in manifest),
               "rejected": sum(r["subset"] == "rejected" and r["gate"]["status"] == "rejected" for r in manifest),
               "unscored": sum(r["gate"]["status"] == "unscored" for r in manifest),
               "groups": sorted(f"{s}/{g}" for s, g in writers), "gate_version": G.GATE_VERSION}
    (out / "export_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def validate_export(out: Path, decode: bool = True) -> list[dict]:
    out = Path(out)
    return [validate(p.parent.parent, decode) for p in sorted(out.glob("*/*/meta/info.json"))]


def probe_sources(sources_root: Path = BENCH_OUT / "sources", per_domain: int | None = None, log=print) -> dict:
    """Try ``read_signals`` on every source (or ``per_domain`` per domain): per-domain readable counts,
    dims, action kinds and the failures."""
    from collections import defaultdict

    res: dict[str, dict] = defaultdict(lambda: {"ok": 0, "fail": 0, "state_dims": set(), "action_dims": set(),
                                                 "action_kind": set(), "errors": []})
    for p in sorted(Path(sources_root).iterdir()):
        try:
            src = json.loads((p / "source.json").read_text())
        except (OSError, ValueError):
            continue
        r = res[src["domain"]]
        if per_domain is not None and r["ok"] + r["fail"] >= per_domain:
            continue
        try:
            sig = read_signals(src)
            r["ok"] += 1
            r["state_dims"].add(sig.state.shape[1])
            r["action_dims"].add(sig.action.shape[1])
            r["action_kind"].add(sig.action_kind)
        except SignalsUnavailable as err:
            r["fail"] += 1
            r["errors"].append({"source_id": src["source_id"], "error": str(err)[:300]})
            log(f"FAIL {src['source_id']}: {err}")
    return {d: {**v, "state_dims": sorted(v["state_dims"]), "action_dims": sorted(v["action_dims"]),
                "action_kind": sorted(v["action_kind"])} for d, v in sorted(res.items())}


# --------------------------------------------------------------------------- unit selection

def list_units(model: str = "h3_sv", root: str = "", generations: Path = BENCH_OUT / "generations") -> list[UnitRef]:
    base = generations / root / model if root else generations / model
    return [UnitRef(model, root, p.name, p) for p in sorted(base.iterdir())
            if "__" in p.name and (p / "generation.json").exists()]


def select_units(units: list[UnitRef], quota: dict[str, int], prefer_scored: bool = True,
                 salt: str = "release") -> list[UnitRef]:
    """Per unit-name prefix quota (``{"rc": 4, "droid": 2, "oxe-bridge": 1}``; longest prefix wins),
    scored units first, then stable-hash order, at most one unit per source."""
    prefixes = sorted(quota, key=len, reverse=True)
    picked: dict[str, list[UnitRef]] = {p: [] for p in quota}
    seen_src: set[str] = set()

    def key(u: UnitRef):
        scored = G.score_file(u.model, u.unit, u.root) is not None
        return (not scored if prefer_scored else False, stable_hash(f"{salt}:{u.unit}"))
    for u in sorted(units, key=key):
        p = next((p for p in prefixes if u.unit.startswith(p + "-") or u.unit.startswith(p)), None)
        if p is None or len(picked[p]) >= quota[p] or u.source_id in seen_src:
            continue
        picked[p].append(u)
        seen_src.add(u.source_id)
    return [u for p in quota for u in picked[p]]
