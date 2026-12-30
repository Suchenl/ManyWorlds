#!/usr/bin/env python3
"""Frozen release manifests for a gate pick (default: rule v11, main 30,914 units and incl. v3 92,893 units).

Three stages; ``scan`` and ``hash`` read the production workspace only and are CPU / IO jobs (run them on a remote
node), ``build`` writes the release directory and makes it read-only.

    PY=python      # numpy, h5py, pandas + pyarrow, cv2
    nice -n 15 $PY scripts/dataset/build_release_manifest.py scan  --workers 32
    nice -n 15 $PY scripts/dataset/build_release_manifest.py hash  --workers 16
    $PY scripts/dataset/build_release_manifest.py build                     # needs git for the commit / tag info
    $PY scripts/dataset/build_release_manifest.py verify [--files]          # counts + manifest sha256 (+ every file)

scan   per unit of the incl.-v3 pick: re-evaluates the picked attempt with the rule (scan_checks.py fields: scores,
       thresholds, failed, skipped, motion / view mode), the v8r motion-domain boundary of the same attempt (strict
       tier), the released video (output_canonical.mp4, else output.mp4, as release/export.py), request / source /
       generator metadata (release/export.py helpers) and every render attempt with its seed; per source: the action
       labels via release/signals.read_signals (provenance, label files, sha256 of the state / action arrays).
hash   sha256 + size of every picked video and every label file (tar / TFRecord members: of the member bytes).
build  manifest_{main,incl_v3}.jsonl (one row per unit), rejected_{main,incl_v3}.jsonl (rejected + unscored, same
       rows), attempts_incl_v3.jsonl (every render attempt, seed, which attempt each gate version v8r..v11 picked and
       its decision), SHA256SUMS{,_labels} (sha256sum -c format), missing_files.jsonl, RELEASE.json.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/audit"))
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))
OUT = Path(os.path.expandvars("${MANYWORLDS_OUTPUT}/release/v11"))
RULE = "v11"
PICKS = {"main": W / "tmp/gate_v11_all.jsonl", "incl_v3": W / "tmp/gate_v11_all_v3.jsonl"}
# unit-level pick of every published gate version (v10 = gate_v10pre_*: the pre-registered v10 of the paper)
GATE_PICKS = {"v8r": "gate_v8_all", "v9": "gate_v9_all", "v10": "gate_v10pre_all", "v11": "gate_v11_all"}
RUNS = ("h3_sv_turbo", "h3_sv_turbo_pf", "h3_sv_turbo_s1", "h3_sv_turbo_s2", "h3_sv_turbo_gf")
EXPECT = {"main": {"released": 19010, "rejected": 11609, "unscored": 295, "units": 30914},
          "incl_v3": {"released": 55348, "units": 92893}}
DECISION = {"accepted": "released", "rejected": "rejected", "unscored": "unscored"}
LEAK_PROMPT_COMMIT = "2ee086c"


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def write_jl(p: Path, rows) -> None:
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    tmp.replace(p)


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- scan

def released_video(gdir: Path) -> tuple[Path, str]:
    can = gdir / "canonical.json"
    if can.exists():
        cv = Path(json.loads(can.read_text()).get("video") or gdir / "output_canonical.mp4")
        if not cv.exists():
            cv = gdir / "output_canonical.mp4"
        if cv.exists():
            return cv, "output_canonical.mp4"
    return gdir / "output.mp4", "output.mp4"


def pending_reasons(res) -> list[str]:
    s = res.sources
    out = [] if "score_file" in s else ["no_score_file"]
    out += [f"scorer_error:{k}" for k in s.get("scorer_errors") or []]
    out += [f"missing:{k}" for k in res.skipped if k in ("p_edit", "luma", "view")]
    out += [f"{k}:{v}" for k, v in s.items() if isinstance(v, str) and v.startswith("pending")]
    return out


def label_record(sid: str, src_json: str) -> dict:
    import numpy as np

    from manyworlds.release.signals import SignalsUnavailable, read_signals

    src = json.loads(Path(src_json).read_text())
    rec = {"source_id": sid, "source_json": src_json, "domain": src["domain"]}
    try:
        sig = read_signals(src)
    except (SignalsUnavailable, Exception) as err:  # noqa: BLE001
        rec["error"] = f"{type(err).__name__}: {err}"
        return rec
    h = hashlib.sha256()
    h.update(json.dumps([sig.state_names, sig.action_names]).encode())
    h.update(np.ascontiguousarray(sig.state, np.float64).tobytes())
    h.update(np.ascontiguousarray(sig.action, np.float64).tobytes())
    pv = sig.provenance
    files, members = [], []
    if pv.get("file") and "::" not in str(pv["file"]):
        files.append(str(pv["file"]))
    elif pv.get("file"):
        tar, member = str(pv["file"]).split("::", 1)
        members.append(member_hash_tar(tar, member))
    if pv.get("parquet"):
        files.append(str(pv["parquet"]))
    if pv.get("trial"):                                   # rh20t: the three arrays read_rh20t uses
        d = Path(pv["trial"])
        serial = src["camera"].replace("cam_", "", 1)
        files += [str(d / f"cam_{serial}" / "timestamps.npy"), str(d / "transformed" / "tcp_base.npy"),
                  str(d / "transformed" / "gripper.npy")]
    if pv.get("members"):                                 # table30: jsonl members of the split task tar
        from manyworlds.bench.sources_extra import table30 as T

        task = src["extra"]["episode_key"].split("/")[0]
        idx = T.task_index(task)
        for m in pv["members"]:
            b = T._read(task, idx[m])
            members.append({"container": [str(p) for p in T.parts(task)], "member": m, "bytes": len(b),
                            "sha256": hashlib.sha256(b).hexdigest()})
    if pv.get("shard"):                                   # RLDS TFRecord: the episode's record bytes
        from manyworlds.release.tfrecord import read_record

        b = read_record(Path(pv["shard"]), int(pv["record"]))
        members.append({"container": [str(pv["shard"])], "member": f"record {int(pv['record'])}", "bytes": len(b),
                        "sha256": hashlib.sha256(b).hexdigest()})
    rec.update(action_kind=sig.action_kind, provenance=pv, label_files=sorted(set(files)), label_members=members,
               state_dim=int(sig.state.shape[1]), action_dim=int(sig.action.shape[1]), frames=int(len(sig.state)),
               signals_sha256=h.hexdigest())
    return rec


def member_hash_tar(tar: str, member: str) -> dict:
    import tarfile

    with tarfile.open(tar) as tf:
        while True:
            m = tf.next()
            if m is None:
                raise FileNotFoundError(f"{tar}: no {member}")
            if m.name.endswith(member):
                b = tf.extractfile(m).read()
                return {"container": [tar], "member": m.name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
            tf.members = []


def cmd_scan(a) -> int:
    import scan_checks as S
    from manyworlds.release import export as E

    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    recs = jl(PICKS["incl_v3"])
    if a.limit:
        recs = recs[: a.limit]
    v8r = {r["unit"]: r for r in jl(W / f"tmp/{GATE_PICKS['v8r']}_v3.jsonl")}
    requests = E.load_requests(*S.MANIFESTS)
    listing = {run: set(os.listdir(W / "generations" / run)) for run in RUNS}

    def one(r: dict) -> dict:
        unit, run = r["unit"], r["run"]
        sid, rid = unit.split("__", 1)
        gdir = W / "generations" / run / unit
        o = {k: r.get(k) for k in ("unit", "run", "attempt", "family", "variant", "request_source", "status",
                                   "failed", "skipped", "version")}
        o["src"] = S.source_meta(sid)
        try:
            gen = json.loads((gdir / "generation.json").read_text())
            o["request"] = E.request_meta(gen, rid, requests, unit)
            o["library_id"] = (requests.get(unit) or {}).get("library_id")
            o["generator"] = E.generator_meta(gen)
        except (OSError, ValueError) as err:
            o["gen_error"] = f"{type(err).__name__}: {err}"
        vid, vfrom = released_video(gdir)
        o["video"] = {"path": str(vid), "generated_from": vfrom}
        try:
            res = S.ev(run, unit, r["family"], RULE)
            o.update(rescan_status=res.status, rescan_failed=res.failed, scores=res.scores,
                     thresholds=res.thresholds, gate_sources={k: v for k, v in res.sources.items()
                                                              if not isinstance(v, (dict, list)) or k == "scorer_errors"},
                     motion=res.sources.get("motion"), motion_rescue=res.sources.get("motion_rescue"),
                     view_mode=S.view_mode(res.scores), **S.motion_meta(run, unit, res.metrics))
            if res.status == "unscored":
                o["pending"] = pending_reasons(res)
        except Exception as err:  # noqa: BLE001
            o["error"] = f"{type(err).__name__}: {err}"
        p8 = v8r.get(unit)
        o["v8r_same_pick"] = bool(p8 and (p8["run"], p8["attempt"]) == (run, r["attempt"]))
        if o["v8r_same_pick"]:
            try:
                o["v8r_boundary"] = S.ev(run, unit, r["family"], "v8r").sources.get("motion_boundary")
            except Exception as err:  # noqa: BLE001
                o["v8r_error"] = f"{type(err).__name__}: {err}"
        atts = []
        for rr in RUNS:
            if unit in listing[rr]:
                d = W / "generations" / rr / unit
                try:
                    seed = json.loads((d / "generation.json").read_text()).get("seed")
                except (OSError, ValueError):
                    seed = None
                atts.append({"run": rr, "seed": seed, "dir": str(d)})
        o["attempts"] = atts
        return o

    n_err = n_mis = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as ex, open(work / "scan_units.jsonl.tmp", "w") as fh:
        for i, o in enumerate(ex.map(one, recs)):
            with lock:
                n_err += "error" in o
                n_mis += o.get("rescan_status") not in (None, o["status"])
                fh.write(json.dumps(o, default=str) + "\n")
            if (i + 1) % 5000 == 0:
                print(f"units {i + 1}/{len(recs)} errors={n_err} status_mismatch={n_mis}", flush=True)
    (work / "scan_units.jsonl.tmp").replace(work / "scan_units.jsonl")
    print(f"units done: {len(recs)} errors={n_err} status_mismatch={n_mis}", flush=True)

    srcs = {}
    for r in recs:
        sid = r["unit"].split("__", 1)[0]
        if sid not in srcs:
            m = S.source_meta(sid)
            srcs[sid] = m.get("source_json")
    with ThreadPoolExecutor(min(a.workers, 16)) as ex:
        labels = list(ex.map(lambda kv: label_record(*kv) if kv[1] else {"source_id": kv[0], "error": "no source.json"},
                             srcs.items()))
    write_jl(work / "labels.jsonl", labels)
    print(f"labels: {len(labels)} sources, errors={sum('error' in x for x in labels)}", flush=True)
    return 0


# --------------------------------------------------------------------------- hash

def _hash_one(p: str) -> dict:
    try:
        st = os.stat(p)
        if not stat.S_ISREG(st.st_mode):
            return {"path": p, "error": "not a regular file"}
        return {"path": p, "bytes": st.st_size, "sha256": sha256_file(p)}
    except OSError as err:
        return {"path": p, "error": f"{type(err).__name__}: {err}"}


def cmd_hash(a) -> int:
    work = OUT / "work"
    paths = [o["video"]["path"] for o in jl(work / "scan_units.jsonl")]
    paths += [f for x in jl(work / "labels.jsonl") for f in x.get("label_files", [])]
    paths = sorted(set(paths))
    done = {}
    out = work / "sha256.jsonl"
    if out.exists():
        done = {x["path"]: x for x in jl(out) if "sha256" in x}
    todo = [p for p in paths if p not in done]
    print(f"hash: {len(paths)} files, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        for i, x in enumerate(ex.map(_hash_one, todo, chunksize=64)):
            fh.write(json.dumps(x) + "\n")
            if (i + 1) % 5000 == 0:
                fh.flush()
                print(f"hashed {i + 1}/{len(todo)}", flush=True)
    return 0


# --------------------------------------------------------------------------- build

def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def tier(o: dict) -> dict:
    from coverage_matrix import unit_cov

    u = unit_cov({**o, "scores": o.get("scores") or {}, "boundary": o.get("v8r_boundary")})
    strict = bool(u["all"] and u["mot"] == "v8" and o.get("v8r_same_pick") and o.get("v8r_boundary") == [])
    return {"tier": "strict" if strict else ("all_checks" if u["all"] else "partial"), "all_checks": bool(u["all"]),
            "strict": strict, "camera": u["cam"], "motion": u["mot"], "object_scored": u["obj"],
            "edit_scored": u["edit"], "exposure_scored": u["expo"], "ghost_scored": u["ghost"],
            "temporal_scored": u["temporal"], "inside_motion_domain": o.get("v8r_boundary") == []}


def cmd_build(a) -> int:
    from functools import lru_cache

    from coverage_matrix import COLL
    from manyworlds.release import gate as G
    from manyworlds.release.export import source_meta

    src_meta = lru_cache(maxsize=None)(lambda p: source_meta(json.loads(Path(p).read_text())))

    work = OUT / "work"
    scan = {o["unit"]: o for o in jl(work / "scan_units.jsonl")}
    labels = {x["source_id"]: x for x in jl(work / "labels.jsonl")}
    sha = {x["path"]: x for x in jl(work / "sha256.jsonl")}
    picks = {k: jl(p) for k, p in PICKS.items()}
    by_gate = {v: {r["unit"]: r for r in jl(W / f"tmp/{f}_v3.jsonl")} for v, f in GATE_PICKS.items()}
    main_units = {r["unit"] for r in picks["main"]}
    problems = []

    def fileinfo(p: str) -> dict:
        x = sha.get(p) or {"path": p, "error": "not hashed"}
        if "error" in x or not x.get("bytes"):
            problems.append({"path": p, "problem": x.get("error") or "zero bytes"})
        return {k: x.get(k) for k in ("path", "bytes", "sha256", "error") if x.get(k) is not None}

    def row(r: dict) -> dict:
        o = scan[r["unit"]]
        assert (o["run"], o["attempt"], o["status"]) == (r["run"], r["attempt"], r["status"]), r["unit"]
        s, lab = o["src"], labels.get(o["src"]["source_id"], {})
        req = o.get("request") or {}
        sm = src_meta(s["source_json"]) if s.get("source_json") else {}
        lf = [fileinfo(f) for f in lab.get("label_files", [])]
        return {
            "unit_id": r["unit"], "subset": "main" if r["unit"] in main_units else "v3",
            "decision": DECISION[r["status"]],
            "picked_attempt": r["attempt"], "picked_run": r["run"],
            "seed": (o.get("generator") or {}).get("seed"),
            "edit_family": r["family"], "variant": r["variant"], "request_id": r["unit"].split("__", 1)[1],
            "request_source": r["request_source"], "library_id": o.get("library_id"),
            "edit_text": req.get("edit_text"), "fidelity_question": req.get("fidelity_question"),
            "planner": req.get("planner"),
            "collection": COLL.get(s.get("domain"), s.get("domain")), "source_domain": s.get("domain"),
            "source_id": s.get("source_id"), "source_dataset": sm.get("source_dataset"),
            "episode_key": sm.get("episode_key"), "source_clip": sm.get("source_clip"),
            "embodiment": s.get("embodiment"), "camera": s.get("camera"),
            "sim_or_real": "real" if s.get("real") else "sim", "scene_condition": sm.get("scene_condition"),
            "task_sentence": s.get("task_sentence"), "license": sm.get("license"),
            "evidence": tier(o),
            "gate": {"rule": RULE, "version": r["version"], "status": r["status"], "failed": r["failed"],
                     "skipped": r["skipped"], "pending": o.get("pending"), "scores": o.get("scores"),
                     "thresholds": o.get("thresholds"), "motion": o.get("motion"), "view_mode": o.get("view_mode"),
                     "sources": o.get("gate_sources")},
            "decisions_by_gate": {v: {"decision": DECISION[g[r["unit"]]["status"]], "run": g[r["unit"]]["run"],
                                      "attempt": g[r["unit"]]["attempt"], "failed": g[r["unit"]]["failed"]}
                                  for v, g in by_gate.items() if r["unit"] in g},
            "generator": o.get("generator"),
            "video": {**fileinfo(o["video"]["path"]), "generated_from": o["video"]["generated_from"]},
            "source_json": s.get("source_json"),
            "labels": {"action_kind": lab.get("action_kind"), "format": (lab.get("provenance") or {}).get("format"),
                       "rows": (lab.get("provenance") or {}).get("rows"), "files": lf,
                       "members": lab.get("label_members") or [], "signals_sha256": lab.get("signals_sha256"),
                       "state_dim": lab.get("state_dim"), "action_dim": lab.get("action_dim"),
                       **({"error": lab["error"]} if "error" in lab else {})},
        }

    rows = {k: [row(r) for r in v] for k, v in picks.items()}
    for k, rs in rows.items():
        for x in rs:
            if x["labels"].get("error"):
                problems.append({"unit_id": x["unit_id"], "problem": "labels: " + x["labels"]["error"]})
    attempts = []
    for r in picks["incl_v3"]:
        o = scan[r["unit"]]
        for t in o["attempts"]:
            d = Path(t["dir"])
            v, vfrom = released_video(d)
            attempts.append({"unit_id": r["unit"], "run": t["run"], "seed": t["seed"], "video": str(v),
                             "generated_from": vfrom,
                             "picked_by": {g: by[r["unit"]]["run"] == t["run"] for g, by in by_gate.items()
                                           if r["unit"] in by},
                             "unit_decision_by_gate": {g: DECISION[by[r["unit"]]["status"]]
                                                       for g, by in by_gate.items() if r["unit"] in by}})

    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for k in ("main", "incl_v3"):
        files[f"manifest_{k}.jsonl"] = rows[k]
        files[f"rejected_{k}.jsonl"] = [x for x in rows[k] if x["decision"] != "released"]
    files["attempts_incl_v3.jsonl"] = attempts
    seen = {}
    for p in sorted(problems, key=lambda x: json.dumps(x, sort_keys=True)):
        seen[json.dumps(p, sort_keys=True)] = p
    files["missing_files.jsonl"] = list(seen.values())
    for name, rs in files.items():
        if (OUT / name).exists():
            raise FileExistsError(f"{OUT / name} exists (frozen); refusing to overwrite")
        write_jl(OUT / name, rs)
    sums = sorted({(x["video"]["sha256"], x["video"]["path"]) for x in rows["incl_v3"]
                   if x["decision"] == "released" and x["video"].get("sha256")}, key=lambda t: t[1])
    sums_all = sorted({(x["video"]["sha256"], x["video"]["path"]) for x in rows["incl_v3"] if x["video"].get("sha256")},
                      key=lambda t: t[1])
    lab = sorted({(f["sha256"], f["path"]) for x in rows["incl_v3"] for f in x["labels"]["files"] if f.get("sha256")},
                 key=lambda t: t[1])
    for name, ls in (("SHA256SUMS_released_videos", sums), ("SHA256SUMS_all_videos", sums_all),
                     ("SHA256SUMS_labels", lab)):
        (OUT / name).write_text("".join(f"{h}  {p}\n" for h, p in ls))

    def counts(rs):
        c = collections.Counter(x["decision"] for x in rs)
        rel = [x for x in rs if x["decision"] == "released"]
        vb = lambda xs: sum(x["video"].get("bytes") or 0 for x in xs)  # noqa: E731
        lab_files = {f["path"]: f.get("bytes") or 0 for x in rel for f in x["labels"]["files"]}
        tiers = collections.Counter(x["evidence"]["tier"] for x in rel)
        return {"units": len(rs), "released": c["released"], "rejected": c["rejected"], "unscored": c["unscored"],
                "release_pct": round(100 * c["released"] / len(rs), 2),
                "released_video_bytes": vb(rel), "all_video_bytes": vb(rs),
                "released_label_files": len(lab_files), "released_label_bytes": sum(lab_files.values()),
                "released_label_members": len({(m["container"][0], m["member"]) for x in rel
                                               for m in x["labels"]["members"]}),
                "released_sources": len({x["source_id"] for x in rel}),
                "released_sim_real": dict(collections.Counter(x["sim_or_real"] for x in rel)),
                "released_tier": dict(tiers),
                "released_all_checks_pct": round(100 * (tiers["all_checks"] + tiers["strict"]) / max(1, len(rel)), 1),
                "released_strict_pct": round(100 * tiers["strict"] / max(1, len(rel)), 1)}

    cnt = {k: counts(v) for k, v in rows.items()}
    for k, exp in EXPECT.items():
        for f, v in exp.items():
            assert cnt[k][f] == v, f"{k}.{f}: {cnt[k][f]} != {v}"
    gate_rel = "src/manyworlds/release/gate.py"
    gate_commit = git("log", "-1", "--format=%H", "--", gate_rel)
    leak_files = sorted(Path(G.DEFAULT_V11["leak"]["dir"]).glob("leak_*.jsonl"))
    rule_params = {"RULES.v11": G.RULES[RULE], "DEFAULT_V9": G.DEFAULT_V9, "DEFAULT_V10": G.DEFAULT_V10,
                   "DEFAULT_V11": {k: {kk: vv for kk, vv in v.items() if kk != "dir"} for k, v in G.DEFAULT_V11.items()}}
    leak_src = git("show", f"{LEAK_PROMPT_COMMIT}:scripts/audit/leak_vlm.py")
    assert hashlib.sha256((leak_src + "\n").encode()).hexdigest().startswith("d353763a05ef"), "leak prompt sha"
    rel = {
        "release": "ManyWorlds data-v11", "rule": RULE, "gate_version": G.GATE_VERSION_V11,
        "location": str(OUT), "counts": cnt,
        "picked_attempt_note": "attempt fixed to the v10 pick (a leak reject is not re-picked to a later seed)",
        "gate_code": {"commit": gate_commit, "file": gate_rel,
                      "gate_py_sha256": sha256_file(REPO / gate_rel),
                      "worktree_clean": git("status", "--porcelain", "--", gate_rel) == "",
                      "rule_params_sha256": hashlib.sha256(json.dumps(rule_params, sort_keys=True, default=str)
                                                           .encode()).hexdigest(),
                      "rule_params": rule_params},
        "leak_prompt": {"file": "scripts/audit/leak_vlm.py", "commit": LEAK_PROMPT_COMMIT,
                        "sha256": hashlib.sha256((leak_src + "\n").encode()).hexdigest(),
                        "judge": "Qwen3.8-27B (vLLM, no-think, 1 token, p_leak = p(Yes))", "theta": 0.3},
        "inputs_sha256": {**{p.name: sha256_file(p) for k in ("v8r", "v9", "v10", "v11")
                             for p in (W / f"tmp/{GATE_PICKS[k]}.jsonl", W / f"tmp/{GATE_PICKS[k]}_v3.jsonl")},
                          **{f"gate_v11_{s}.units": sha256_file(W / f"tmp/gate_v11_{s}.units") for s in ("all", "all_v3")},
                          **{f"leak/{p.name}": sha256_file(p) for p in leak_files}},
        "gate_picks": {k: str(W / f"tmp/{f}{{,_v3}}.jsonl") for k, f in GATE_PICKS.items()},
        "builder": {"script": "scripts/dataset/build_release_manifest.py", "repo_head": git("rev-parse", "HEAD")},
        "problems": {"missing_or_unreadable_or_zero_byte": len(files["missing_files.jsonl"])},
        "files_sha256": {},
    }
    for name in [*files, "SHA256SUMS_released_videos", "SHA256SUMS_all_videos", "SHA256SUMS_labels"]:
        p = OUT / name
        rel["files_sha256"][name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size,
                                     "rows": sum(1 for _ in open(p))}
    (OUT / "RELEASE.json").write_text(json.dumps(rel, indent=1, default=str) + "\n")
    for name in [*rel["files_sha256"], "RELEASE.json"]:
        p = OUT / name
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"counts": cnt, "problems": len(files["missing_files.jsonl"]),
                      "RELEASE.json": sha256_file(OUT / "RELEASE.json")}, indent=1))
    return 0


def cmd_verify(a) -> int:
    rel = json.loads((OUT / "RELEASE.json").read_text())
    bad = 0
    for name, x in rel["files_sha256"].items():
        ok = sha256_file(OUT / name) == x["sha256"]
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name}")
    for k in ("main", "incl_v3"):
        c = collections.Counter(json.loads(x)["decision"] for x in open(OUT / f"manifest_{k}.jsonl"))
        exp = rel["counts"][k]
        ok = all(c[d] == exp[d] for d in ("released", "rejected", "unscored"))
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} counts {k}: {dict(c)}")
    if a.files:
        for name in ("SHA256SUMS_all_videos", "SHA256SUMS_labels"):
            r = subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / name)])
            bad += r.returncode != 0
            print(f"{'OK ' if r.returncode == 0 else 'BAD'} {name}")
    return int(bad > 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--limit", type=int, default=0)
    h = sub.add_parser("hash")
    h.add_argument("--workers", type=int, default=16)
    sub.add_parser("build")
    v = sub.add_parser("verify")
    v.add_argument("--files", action="store_true", help="also re-hash every video and label file (sha256sum -c)")
    a = ap.parse_args()
    return {"scan": cmd_scan, "hash": cmd_hash, "build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
