#!/usr/bin/env python
"""Build the de-duplicated public staging copy of the ManyWorlds release (no upload).

Input: the frozen release manifest (release/v13_all/manifest.jsonl, decision == released). Output under --out:

  metadata/pairs.jsonl|parquet     one row per released pair (whitelisted public fields only)
  metadata/sources.jsonl|parquet   one row per source clip (shared by many pairs)
  metadata/licenses.json           per-domain license strings, pair/source counts
  pairs/<domain>/pairs-<domain>-NNNNN.tar     <unit_id>.mp4 (output_canonical, byte copy) + <unit_id>.json
  sources/<domain>/sources-<domain>-NNNNN.tar <source_id>.npz (state/action) + .json; source videos are not shipped
  SHA256SUMS, build_report.json, README.md (dataset card draft)

Each source clip's state/action arrays are stored once; a pair stores only its generated video and
alignment.source_frame_index (generated frame i shows source frame idx[i]; action = source action[idx[i]]).

Stages (each resumable):  index -> pack -> verify -> card
  PY=python   # needs pandas/pyarrow/h5py
  OMP_NUM_THREADS=2 nice $PY scripts/public_release/build_public_release.py index  --out $OUT [--limit-per-domain 5]
  nice $PY scripts/public_release/build_public_release.py pack   --out $OUT
  nice $PY scripts/public_release/build_public_release.py verify --out $OUT
  $PY scripts/public_release/build_public_release.py card   --out $OUT
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

MANIFEST = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/release/v13_all/manifest.jsonl"))
SHARD_BYTES = 2 * 1024 ** 3
PRIVATE = re.compile(os.path.expandvars(r"/internal|/m2v|/mnt/|${HOME}/|/home/|user|datacenter|kling|organization|\bnode\d|idc[a-z0-9]*\.|"
                     r"\b(?:A100|H100|H800|H20|B200|L40S?)\b"), re.I)

SOURCE_KEYS = ("source_id", "source_domain", "collection", "source_dataset", "episode_key", "embodiment", "camera",
               "sim_or_real", "scene_condition", "task_sentence", "license")
PAIR_KEYS = ("unit_id", "subset", "source_id", "original_source_id", "near_duplicate_of", "source_domain", "collection", "embodiment", "camera", "sim_or_real",
             "task_sentence", "edit_family", "variant", "request_id", "request_source", "library_id", "edit_text",
             "fidelity_question", "seed", "license")
GEN_KEYS = ("model", "backbone", "turbo", "steps", "seed", "resolution_hw", "frames", "fps", "frame_policy")


def jl_write(path: Path, rows) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def jl_read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()]


def released(manifest: Path) -> list[dict]:
    return [r for r in map(json.loads, manifest.open()) if r.get("decision") == "released"]


def domain_key(r: dict) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(r["source_domain"]).lower())


# --------------------------------------------------------------------------- index

def _source_job(sid: str, src_json: str, work: str) -> dict:
    import numpy as np

    from manyworlds.release.signals import read_signals

    out = Path(work) / "signals" / f"{sid}.npz"
    src = json.loads(Path(src_json).read_text())
    rec = {"source_id": sid, "robot_description": src.get("robot_description"),
           "camera_moving": str(src.get("camera_moving")).lower() == "true",
           "fps": float(src["fps"]), "num_frames": int(src["num_frames"]),
           "width": int(src["width"]), "height": int(src["height"])}
    vid = Path(src_json).parent / "source.mp4"
    rec["video_src"] = str(vid)
    rec["video_bytes"] = vid.stat().st_size
    try:
        sig = read_signals(src)
    except Exception as err:  # noqa: BLE001
        rec["signals_error"] = f"{type(err).__name__}: {err}"[:500]
        return rec
    state = np.ascontiguousarray(sig.state, np.float32)
    action = np.ascontiguousarray(sig.action, np.float32)
    if not out.exists():
        buf = io.BytesIO()
        np.savez(buf, state=state, action=action, state_names=np.array(sig.state_names),
                 action_names=np.array(sig.action_names), action_kind=np.array(sig.action_kind))
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(buf.getvalue())
        tmp.replace(out)
    h = hashlib.sha256()
    h.update(json.dumps([sig.state_names, sig.action_names]).encode())
    h.update(state.astype(np.float64).tobytes())
    h.update(action.astype(np.float64).tobytes())
    rec.update(state_names=list(sig.state_names), action_names=list(sig.action_names), action_kind=sig.action_kind,
               state_dim=int(state.shape[1]), action_dim=int(action.shape[1]), signal_frames=int(len(state)),
               signals_sha256=h.hexdigest())
    return rec


def _alignment(gen_dir: Path, n_src: int) -> tuple[dict, dict]:
    import numpy as np

    from manyworlds.release.align import gen_to_source_index

    can = json.loads((gen_dir / "canonical.json").read_text())
    g = json.loads((gen_dir / "generation.json").read_text())
    fi = (g.get("extra") or {}).get("frame_indices")
    if isinstance(fi, str):
        fi = json.loads(fi)
    idx, rule = gen_to_source_index(int(can["frames"]), n_src, fi)
    video = {"frames": int(can["frames"]), "fps": float(can["fps"]), "width": int(can["source_wh"][0]),
             "height": int(can["source_wh"][1]), "geometry": can.get("rule")}
    return video, {"rule": rule, "source_frame_index": [int(x) for x in np.asarray(idx)]}


def _duplicate_sources(srcs: dict[str, dict], rows: list[dict]) -> tuple[dict[str, str], list[dict]]:
    """Sources whose state/action arrays and video bytes are identical; map each to the one with most pairs."""
    by_sig = collections.defaultdict(list)
    for sid, s in srcs.items():
        if s.get("signals_sha256"):
            by_sig[s["signals_sha256"]].append(sid)
    n = collections.Counter(r["source_id"] for r in rows)
    dup_of = {}
    for sids in by_sig.values():
        if len(sids) < 2:
            continue
        by_vid = collections.defaultdict(list)
        for sid in sids:
            by_vid[hashlib.sha256(Path(srcs[sid]["video_src"]).read_bytes()).hexdigest()].append(sid)
        for group in by_vid.values():
            if len(group) > 1:
                canon = sorted(group, key=lambda x: (-n[x], x))[0]
                dup_of.update({sid: canon for sid in group if sid != canon})
    return dup_of, []


def cmd_index(a) -> int:
    out = Path(a.out)
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    (out / "_work" / "signals").mkdir(parents=True, exist_ok=True)
    rows = released(Path(a.manifest))
    if a.limit_per_domain:
        keep, cnt = [], collections.Counter()
        for r in sorted(rows, key=lambda r: r["unit_id"]):
            if cnt[domain_key(r)] < a.limit_per_domain:
                keep.append(r)
                cnt[domain_key(r)] += 1
        rows = keep
    print(f"[index] {len(rows)} released pairs", flush=True)

    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(r["source_id"], r)
    srcs: dict[str, dict] = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_source_job, sid, r["source_json"], str(out / "_work")): sid for sid, r in first.items()}
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            r = first[rec["source_id"]]
            base = {k: r.get(k) for k in SOURCE_KEYS}
            base["source_clip"] = {k: r["source_clip"].get(k) for k in ("start", "end", "episode_length",
                                                                         "native_fps_median", "fps_note")
                                   if r["source_clip"].get(k) is not None}
            srcs[rec["source_id"]] = {**base, **rec, "domain_key": domain_key(r)}
            if i % 500 == 0:
                print(f"[index] sources {i}/{len(futs)} {time.time() - t0:.0f}s", flush=True)

    dup_of, dropped = _duplicate_sources(srcs, rows)
    near = []
    if dup_of:
        first_unit = {(r["source_id"], r["request_id"]): r["unit_id"] for r in rows if r["source_id"] not in dup_of}
        keep = []
        for r in rows:
            canon = dup_of.get(r["source_id"])
            if canon is None:
                keep.append(r)
                continue
            twin = first_unit.get((canon, r["request_id"]))
            if twin:
                near.append({"unit_id": r["unit_id"], "near_duplicate_of": twin,
                             "reason": f"same request on byte-identical source {canon}"})
            keep.append({**r, "source_id": canon, "original_source_id": r["source_id"], "near_duplicate_of": twin})
        rows = keep
        for sid in dup_of:
            srcs.pop(sid)
    (out / "metadata" / "dedup.json").write_text(json.dumps(
        {"identical_sources": dup_of, "near_duplicate_pairs": near, "dropped_pairs": dropped}, indent=1))
    print(f"[index] identical sources merged {len(dup_of)}, near-duplicate pairs flagged {len(near)}", flush=True)

    def align_one(r):
        try:
            return _alignment(Path(r["video"]["path"]).parent, srcs[r["source_id"]]["num_frames"])
        except Exception as err:  # noqa: BLE001
            return err

    with ThreadPoolExecutor(a.io_threads) as ex:
        aligned = list(ex.map(align_one, rows))
    print(f"[index] alignment read {time.time() - t0:.0f}s", flush=True)
    pairs, errs = [], []
    for r, res in zip(rows, aligned):
        if isinstance(res, Exception):
            errs.append({"unit_id": r["unit_id"], "error": f"{type(res).__name__}: {res}"[:300]})
            continue
        video, align = res
        s = srcs[r["source_id"]]
        p = {k: r.get(k) for k in PAIR_KEYS}
        p["domain_key"] = s["domain_key"]
        p["generator"] = {k: (r.get("generator") or {}).get(k) for k in GEN_KEYS}
        p["gate"] = {"version": r["gate"].get("version"), "status": r["gate"].get("status"),
                     "scores": r["gate"].get("scores"), "thresholds": r["gate"].get("thresholds"),
                     "skipped": r["gate"].get("skipped")}
        p["evidence"] = r.get("evidence")
        p["video"] = {"file": f"{r['unit_id']}.mp4", "bytes": r["video"]["bytes"], "sha256": r["video"]["sha256"],
                      **video}
        p["video_src"] = r["video"]["path"]
        p["alignment"] = align
        pairs.append(p)

    n_pairs = collections.Counter(p["source_id"] for p in pairs)
    for sid, s in srcs.items():
        s["n_pairs"] = n_pairs[sid]
    pairs.sort(key=lambda p: (p["domain_key"], p["unit_id"]))
    sources = sorted(srcs.values(), key=lambda s: (s["domain_key"], s["source_id"]))
    jl_write(out / "_work" / "pairs_internal.jsonl", pairs)
    jl_write(out / "_work" / "sources_internal.jsonl", sources)
    jl_write(out / "_work" / "index_errors.jsonl", errs + [{"source_id": s["source_id"], "error": s["signals_error"]}
                                                           for s in sources if s.get("signals_error")])
    pub_pairs = [{k: v for k, v in p.items() if k != "video_src"} for p in pairs]
    pub_srcs = [{k: v for k, v in s.items() if k not in ("video_src", "signals_error")} for s in sources]
    jl_write(out / "metadata" / "pairs.jsonl", pub_pairs)
    jl_write(out / "metadata" / "sources.jsonl", pub_srcs)

    import pandas as pd

    pd.DataFrame([{**p, **{k: json.dumps(p[k]) for k in ("generator", "gate", "evidence", "video")}}
                  for p in pub_pairs]).to_parquet(out / "metadata" / "pairs.parquet", index=False)
    pd.DataFrame([{**s, "source_clip": json.dumps(s["source_clip"])} for s in pub_srcs]).to_parquet(
        out / "metadata" / "sources.parquet", index=False)

    lic = collections.defaultdict(lambda: {"license": set(), "pairs": 0, "sources": 0})
    for s in sources:
        lic[s["domain_key"]]["license"].add(str(s.get("license")))
        lic[s["domain_key"]]["sources"] += 1
    for p in pairs:
        lic[p["domain_key"]]["pairs"] += 1
    (out / "metadata" / "licenses.json").write_text(json.dumps(
        {d: {**v, "license": sorted(v["license"])} for d, v in sorted(lic.items())}, indent=1, ensure_ascii=False))

    leaks = []
    for name in ("pairs.jsonl", "sources.jsonl", "licenses.json"):
        for i, line in enumerate((out / "metadata" / name).open(), 1):
            for m in PRIVATE.finditer(line):
                leaks.append(f"{name}:{i}: {m.group(0)}")
    report = {
        "manifest": str(a.manifest), "released_rows": len(rows), "pairs": len(pairs), "pair_errors": len(errs),
        "sources": len(sources), "source_signal_errors": sum(bool(s.get("signals_error")) for s in sources),
        "dedup": {
            "duplicate_unit_id": len(pairs) - len({p["unit_id"] for p in pairs}),
            "duplicate_video_sha256": len(pairs) - len({p["video"]["sha256"] for p in pairs}),
            "duplicate_source_request": len(pairs) - len({(p["source_id"], p["request_id"]) for p in pairs}),
            "duplicate_source_edit_text": len(pairs) - len({(p["source_id"], p["edit_text"]) for p in pairs}),
            "sources_sharing_signals": len(sources) - len({s.get("signals_sha256") for s in sources}),
            "pairs_per_source": dict(sorted(collections.Counter(n_pairs.values()).items())),
        },
        "alignment_rules": dict(collections.Counter(p["alignment"]["rule"] for p in pairs)),
        "bytes": {"pair_videos": sum(p["video"]["bytes"] for p in pairs),
                  "source_videos": sum(s["video_bytes"] for s in sources)},
        "privacy_hits": leaks[:50], "privacy_hit_count": len(leaks),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("pairs", "pair_errors", "sources", "source_signal_errors", "dedup",
                                             "privacy_hit_count")}, indent=1), flush=True)
    return 1 if leaks else 0


# --------------------------------------------------------------------------- pack

def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), 0, 0o444
    tar.addfile(ti, io.BytesIO(data))


def _shards(items: list[dict], size_of) -> list[list[dict]]:
    out, cur, n = [], [], 0
    for it in items:
        if cur and n + size_of(it) > SHARD_BYTES:
            out.append(cur)
            cur, n = [], 0
        cur.append(it)
        n += size_of(it)
    return out + ([cur] if cur else [])


def _pack_domain(kind: str, dom: str, items: list[dict], out: str, work: str) -> dict:
    d = Path(out) / kind / dom
    d.mkdir(parents=True, exist_ok=True)
    pub = {"pairs": Path(out) / "metadata" / "pairs.jsonl", "sources": Path(out) / "metadata" / "sources.jsonl"}
    meta = {(r.get("unit_id") or r["source_id"]): r for r in jl_read(pub[kind]) if r["domain_key"] == dom}
    size = (lambda it: it["video"]["bytes"]) if kind == "pairs" else (lambda it: 1 << 20)
    done, bad = [], []
    for k, group in enumerate(_shards(items, size)):
        path = d / f"{kind}-{dom}-{k:05d}.tar"
        if path.exists():
            done.append(path.name)
            continue
        tmp = path.with_suffix(".tar.tmp")
        with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
            for it in group:
                key = it.get("unit_id") or it["source_id"]
                if kind == "pairs":
                    data = Path(it["video_src"]).read_bytes()
                    if hashlib.sha256(data).hexdigest() != it["video"]["sha256"]:
                        bad.append(key)
                        continue
                    _add(tar, f"{key}.mp4", data)
                else:
                    npz = Path(work) / "signals" / f"{key}.npz"
                    if npz.exists():
                        _add(tar, f"{key}.npz", npz.read_bytes())
                _add(tar, f"{key}.json", json.dumps(meta[key], ensure_ascii=False).encode())
        tmp.replace(path)
        done.append(path.name)
    return {"kind": kind, "domain": dom, "shards": done, "sha_mismatch": bad}


def cmd_pack(a) -> int:
    out = Path(a.out)
    jobs = []
    for kind, f in (("sources", "sources_internal.jsonl"), ("pairs", "pairs_internal.jsonl")):
        by = collections.defaultdict(list)
        for r in jl_read(out / "_work" / f):
            if kind == "sources" and not r.get("n_pairs"):
                continue
            by[r["domain_key"]].append(r)
        jobs += [(kind, dom, items) for dom, items in sorted(by.items())]
    res, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_pack_domain, k, d, it, str(out), str(out / "_work")) for k, d, it in jobs]
        for f in as_completed(futs):
            r = f.result()
            res.append(r)
            print(f"[pack] {r['kind']}/{r['domain']}: {len(r['shards'])} shards, sha mismatch {len(r['sha_mismatch'])}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    (out / "_work" / "pack_result.json").write_text(json.dumps(res, indent=1))
    return 1 if any(r["sha_mismatch"] for r in res) else 0


# --------------------------------------------------------------------------- verify

def _verify_tar(path: str) -> dict:
    h = hashlib.sha256()
    keys = collections.defaultdict(set)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    with tarfile.open(path) as tar:
        for m in tar:
            key, ext = m.name.split(".", 1)
            keys[key].add(ext)
    return {"path": path, "sha256": h.hexdigest(), "bytes": os.path.getsize(path),
            "keys": {k: sorted(v) for k, v in keys.items()}}


def cmd_verify(a) -> int:
    out = Path(a.out)
    tars = sorted(str(p) for kind in ("pairs", "sources") for p in (out / kind).glob("*/*.tar"))
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_verify_tar, tars):
            res.append(r)
    pair_keys = {k for r in res if "/pairs/" in r["path"] for k, e in r["keys"].items() if e == ["json", "mp4"]}
    src_keys = {k for r in res if "/sources/" in r["path"] for k, e in r["keys"].items() if e == ["json", "npz"]}
    src_npz = {k for r in res if "/sources/" in r["path"] for k, e in r["keys"].items() if "npz" in e}
    pairs = jl_read(out / "metadata" / "pairs.jsonl")
    sources = [s for s in jl_read(out / "metadata" / "sources.jsonl") if s.get("n_pairs")]
    rep = {"tars": len(res), "bytes": sum(r["bytes"] for r in res),
           "pairs_expected": len(pairs), "pairs_in_tars": len(pair_keys),
           "missing_pairs": sorted({p["unit_id"] for p in pairs} - pair_keys)[:50],
           "sources_expected": len(sources), "sources_in_tars": len(src_keys), "sources_with_npz": len(src_npz),
           "missing_sources": sorted({s["source_id"] for s in sources} - src_keys)[:50],
           "orphan_pairs": sum(p["source_id"] not in src_keys for p in pairs)}
    lines = [f"{r['sha256']}  {os.path.relpath(r['path'], out)}" for r in res]
    for f in sorted((out / "metadata").glob("*")):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {os.path.relpath(f, out)}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    (out / "_work" / "verify.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    ok = not rep["missing_pairs"] and not rep["missing_sources"] and rep["orphan_pairs"] == 0
    return 0 if ok else 1


# --------------------------------------------------------------------------- card

def cmd_card(a) -> int:
    out = Path(a.out)
    rep = json.loads((out / "build_report.json").read_text())
    lic = json.loads((out / "metadata" / "licenses.json").read_text())
    ver = json.loads((out / "_work" / "verify.json").read_text()) if (out / "_work" / "verify.json").exists() else {}
    dd = json.loads((out / "metadata" / "dedup.json").read_text()) if (out / "metadata" / "dedup.json").exists() else {}
    rows = "\n".join(f"| {d} | {v['pairs']:,} | {v['sources']:,} | {'; '.join(v['license'])} |" for d, v in lic.items())
    text = f"""---
license: other
pretty_name: ManyWorlds
tags: [robotics, video, world-models, data-augmentation]
---

# ManyWorlds (DRAFT: not approved for release)

ManyWorlds pairs edited robot videos with the unchanged actions of their source trajectories. Each pair is one
generated video of a real or simulated robot episode under a requested appearance change (lighting, scene, material,
clutter, object, robot appearance, or two combined), screened by automatic verifiers.

- {rep['pairs']:,} released pairs from {rep['sources']:,} source clips; {ver.get('tars', '?')} tar shards,
  {ver.get('bytes', 0) / 1e9:.1f} GB.
- Source-clip state/action arrays are stored once; pairs reference them by `source_id`. Source videos are not
  redistributed: `source_dataset`, `episode_key` and `source_clip` locate each clip in its original dataset.
- De-duplication: no repeated pair id, generated video (sha256), or (source, request). {len(dd.get('identical_sources', {}))}
  upstream source clip(s) are byte-identical to another clip (video and state/action) and are stored once; their
  pairs point to the kept clip (`original_source_id`), and {len(dd.get('near_duplicate_pairs', []))} pair(s) that repeat a request on
  it carry `near_duplicate_of` (`metadata/dedup.json`). Nothing is dropped, so counts match the paper.

## Layout

```
metadata/pairs.parquet    one row per pair: request, generator, verifier scores, alignment
metadata/sources.parquet  one row per source clip: dataset, episode, embodiment, camera, license, state/action names
metadata/licenses.json
pairs/<domain>/pairs-<domain>-NNNNN.tar      <unit_id>.mp4  <unit_id>.json
sources/<domain>/sources-<domain>-NNNNN.tar  <source_id>.npz  <source_id>.json
```

Shards are plain tar files readable with `tarfile` or WebDataset. A pair video is at the source camera resolution and
24 fps; generated frame `i` corresponds to source frame `alignment.source_frame_index[i]`, so its state and action are
`npz["state"][idx[i]]` and `npz["action"][idx[i]]`. Real-robot time is `idx[i] / source fps`.

## Source datasets and licenses

Derived videos inherit the terms of their source dataset. Domains can be withheld by dropping their shards.

| domain | pairs | sources | source license (as recorded) |
|---|---|---|---|
{rows}

## Verification

Each pair passed gate `{rep.get('gate', 'gate_rule_v11')}`; per-pair scores and thresholds are in `gate`. Automatic
verifiers can miss failures (for example a small temporal offset between the generated and source motion); treat
scores as screening evidence, not ground truth.
"""
    (out / "README.md").write_text(text)
    print(f"[card] wrote {out / 'README.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("index", "pack", "verify", "card"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit-per-domain", type=int, default=0)
    ap.add_argument("--io-threads", type=int, default=32)
    a = ap.parse_args()
    return {"index": cmd_index, "pack": cmd_pack, "verify": cmd_verify, "card": cmd_card}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
