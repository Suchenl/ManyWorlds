#!/usr/bin/env python3
"""Merge frozen release parts into one dataset release (default spec: configs/dataset/release_v11_all.json).

A part is a frozen release directory (its own RELEASE.json with sha256 per file) plus the manifest / attempts files to
take from it. The merged release concatenates the part rows byte for byte (no field is added or changed, so every row
keeps the hash it had in its part), checks that unit ids are unique across parts and writes its own RELEASE.json and
checksums. Frozen part files are only read. Adding a data source = append a part to the spec, run ``costs`` for it,
then ``build`` into a new output directory.

    PY=python
    nice -n 15 $PY scripts/dataset/merge_release.py [--spec ...] costs [--part v11]   # IO only (timing logs)
    $PY scripts/dataset/merge_release.py [--spec ...] build
    $PY scripts/dataset/merge_release.py [--spec ...] verify

costs  GPU-seconds of every render attempt of a part, from the logs written at production time:
       render = generation.json "seconds" (render with source preparation), scoring pass = VERIFY_S per attempt,
       v8 motion tracking = motion_v8/<run>/<unit>.json t_gen_s + t_src_s, temporal metrics = metrics_v9 gen.json
       unit_s / 3 processes per card, ghost judge = GHOST_GPU_S per judged attempt, start-state judge = the measured
       per-item cost on every judged attempt. Each attempt is tagged ``prefix`` (at or before the picked attempt in
       the run order), ``later`` (after it) or ``superseded`` (a render replaced by a re-render with a fixed prompt).
       -> <out>/work/attempt_costs_<part>.jsonl
build  manifest.jsonl (all units), rejected.jsonl (rejected + unscored rows), attempts.jsonl, attempt_costs.jsonl,
       SHA256SUMS_{released_videos,all_videos,labels}, RELEASE.json; files are made read-only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = REPO / "configs/dataset/release_v11_all.json"
VERIFY_S = 43
GHOST_GPU_S = 3 * 630 / 5613
MV_PROCS = 3


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def load_spec(p: str | Path) -> dict:
    s = json.loads(Path(p).read_text())
    s["out"] = Path(s["out"])
    for part in s["parts"]:
        part["dir"] = Path(part["dir"])
    return s


def part_file(part: dict, key: str) -> Path:
    """A part file, checked against the sha256 its own RELEASE.json records."""
    p = part["dir"] / part[key]
    rel = json.loads((part["dir"] / "RELEASE.json").read_text())
    want = rel["files_sha256"][part[key]]["sha256"]
    got = sha256_file(p)
    if got != want:
        raise SystemExit(f"{p}: sha256 {got} != {want} recorded in {part['dir'] / 'RELEASE.json'}")
    return p


# --------------------------------------------------------------------------- costs

def cmd_costs(a) -> int:
    spec = load_spec(a.spec)
    for part in spec["parts"]:
        if a.part and part["name"] != a.part:
            continue
        c = part["costs"]
        ws = Path(c["workspace"])
        order = {r: i for i, r in enumerate(c["run_order"])}
        superseded = c.get("superseded_by", {})
        leak_per = c["leak_gpu_s_per_item"]
        ghost, leak = set(), set()
        for f in c["ghost_jsonl"]:
            if Path(f).exists():
                for line in open(f):
                    d = json.loads(line)
                    if "error" not in d:
                        ghost.add((d["run"], d["unit"]))
        for pat in c["leak_jsonl_globs"]:
            for f in sorted(Path(pat).parent.glob(Path(pat).name)):
                for line in open(f):
                    d = json.loads(line)
                    if d.get("p_leak") is not None:
                        leak.add(tuple(d["key"].split("|", 1)) if "key" in d else (d["run"], d["unit"]))
        picked = {}
        for line in open(part_file(part, "manifest")):
            d = json.loads(line)
            picked[d["unit_id"]] = d["picked_run"]
        atts = [json.loads(x) for x in open(part_file(part, "attempts"))]
        runs_of = collections.defaultdict(set)
        for t in atts:
            runs_of[t["unit_id"]].add(t["run"])

        def one(t: dict) -> dict:
            run, unit = t["run"], t["unit_id"]
            o = {"unit_id": unit, "run": run}
            try:
                g = json.loads((ws / "generations" / run / unit / "generation.json").read_text())
                o["render_s"], o["frames"] = g.get("seconds") or 0.0, (g.get("extra") or {}).get("frames")
            except Exception:  # noqa: BLE001
                o["render_s"] = None
            o["verify_s"] = VERIFY_S
            try:
                m = json.loads((ws / "motion_v8" / run / f"{unit}.json").read_text())
                o["motion_s"] = (m.get("t_gen_s") or 0.0) + (m.get("t_src_s") or 0.0)
            except Exception:  # noqa: BLE001
                o["motion_s"] = None
            o["metrics_s"] = None
            for d in c["metrics_dirs"]:
                p = Path(d) / run / unit / "gen.json"
                if p.exists():
                    try:
                        o["metrics_s"] = (json.loads(p.read_text()).get("unit_s") or 0.0) / MV_PROCS
                    except Exception:  # noqa: BLE001
                        pass
                    break
            o["ghost_s"] = GHOST_GPU_S if (run, unit) in ghost else 0.0
            o["leak_s"] = leak_per if (run, unit) in leak else 0.0
            if run in superseded and superseded[run] in runs_of[unit]:
                o["billing"] = "superseded"
            else:
                pr = picked[unit]
                pr = pr if pr in order else run
                o["billing"] = "prefix" if order[run] <= order[pr] else "later"
            return o

        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, atts, chunksize=64))
        out = spec["out"] / "work"
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"attempt_costs_{part['name']}.jsonl"
        with open(p.with_suffix(".tmp"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        p.with_suffix(".tmp").replace(p)
        print(json.dumps(summarize_costs(rows), indent=1))
    return 0


def summarize_costs(rows: list[dict]) -> dict:
    res = {}
    for tag, sel in (("all", lambda r: True), ("prefix", lambda r: r["billing"] == "prefix"),
                     ("later", lambda r: r["billing"] == "later"), ("superseded", lambda r: r["billing"] == "superseded")):
        rs = [r for r in rows if sel(r)]
        s = {k: sum(r.get(k) or 0.0 for r in rs) / 3600 for k in
             ("render_s", "verify_s", "motion_s", "metrics_s", "ghost_s", "leak_s")}
        res[tag] = {"attempts": len(rs), "logged_render": sum(r["render_s"] is not None for r in rs),
                    "with_motion": sum(r["motion_s"] is not None for r in rs),
                    "gpu_h": round(sum(s.values()), 1), **{k.replace("_s", "_h"): round(v, 2) for k, v in s.items()}}
    return res


# --------------------------------------------------------------------------- build

def cmd_build(a) -> int:
    spec = load_spec(a.spec)
    out = spec["out"]
    if (out / "RELEASE.json").exists():
        raise SystemExit(f"{out}/RELEASE.json exists (frozen); build into a new directory")
    out.mkdir(parents=True, exist_ok=True)
    seen, parts, lines = set(), [], collections.defaultdict(list)
    for part in spec["parts"]:
        n = 0
        for key, dst in (("manifest", "manifest.jsonl"), ("attempts", "attempts.jsonl")):
            for line in open(part_file(part, key)):
                if not line.strip():
                    continue
                if key == "manifest":
                    u = json.loads(line)["unit_id"]
                    if u in seen:
                        raise SystemExit(f"unit {u} appears in two parts")
                    seen.add(u)
                    n += 1
                lines[dst].append(line if line.endswith("\n") else line + "\n")
        cp = out / "work" / f"attempt_costs_{part['name']}.jsonl"
        if not cp.exists():
            raise SystemExit(f"{cp} missing: run `costs --part {part['name']}` first")
        lines["attempt_costs.jsonl"] += open(cp).readlines()
        parts.append({"name": part["name"], "dir": str(part["dir"]), "units": n,
                      "release_json_sha256": sha256_file(part["dir"] / "RELEASE.json"),
                      "manifest": part["manifest"], "attempts": part["attempts"],
                      "audit_frame": part.get("audit_frame")})
    rows = [json.loads(x) for x in lines["manifest.jsonl"]]
    lines["rejected.jsonl"] = [x for x, r in zip(lines["manifest.jsonl"], rows) if r["decision"] != "released"]
    for name, ls in lines.items():
        (out / name).write_text("".join(ls))
    sums = sorted({(r["video"]["sha256"], r["video"]["path"]) for r in rows
                   if r["decision"] == "released" and r["video"].get("sha256")}, key=lambda t: t[1])
    sums_all = sorted({(r["video"]["sha256"], r["video"]["path"]) for r in rows if r["video"].get("sha256")},
                      key=lambda t: t[1])
    lab = sorted({(f["sha256"], f["path"]) for r in rows for f in r["labels"]["files"] if f.get("sha256")},
                 key=lambda t: t[1])
    for name, ls in (("SHA256SUMS_released_videos", sums), ("SHA256SUMS_all_videos", sums_all),
                     ("SHA256SUMS_labels", lab)):
        (out / name).write_text("".join(f"{h}  {p}\n" for h, p in ls))
    c = collections.Counter(r["decision"] for r in rows)
    rel = {
        "release": spec["name"], "location": str(out), "parts": parts,
        "counts": {"units": len(rows), "released": c["released"], "rejected": c["rejected"],
                   "unscored": c["unscored"], "release_pct": round(100 * c["released"] / len(rows), 2)},
        "note": spec.get("note"),
        "builder": {"script": "scripts/dataset/merge_release.py", "spec": str(Path(a.spec).resolve()),
                    "spec_sha256": sha256_file(a.spec), "repo_head": git("rev-parse", "HEAD")},
        "files_sha256": {},
    }
    for name in [*lines, "SHA256SUMS_released_videos", "SHA256SUMS_all_videos", "SHA256SUMS_labels"]:
        p = out / name
        rel["files_sha256"][name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "rows": len(open(p).readlines())}
    (out / "RELEASE.json").write_text(json.dumps(rel, indent=1) + "\n")
    for name in [*rel["files_sha256"], "RELEASE.json"]:
        p = out / name
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"counts": rel["counts"], "parts": parts, "RELEASE.json": sha256_file(out / "RELEASE.json")},
                     indent=1))
    return 0


def cmd_verify(a) -> int:
    spec = load_spec(a.spec)
    rel = json.loads((spec["out"] / "RELEASE.json").read_text())
    bad = 0
    for name, x in rel["files_sha256"].items():
        ok = sha256_file(spec["out"] / name) == x["sha256"]
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name}")
    for part in rel["parts"]:
        ok = sha256_file(Path(part["dir"]) / "RELEASE.json") == part["release_json_sha256"]
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} part {part['name']} RELEASE.json")
    c = collections.Counter(json.loads(x)["decision"] for x in open(spec["out"] / "manifest.jsonl"))
    ok = all(c[d] == rel["counts"][d] for d in ("released", "rejected", "unscored"))
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} counts {dict(c)}")
    return int(bad > 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=str(SPEC))
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("costs")
    c.add_argument("--part", default=None)
    c.add_argument("--workers", type=int, default=32)
    sub.add_parser("build")
    sub.add_parser("verify")
    a = ap.parse_args()
    return {"costs": cmd_costs, "build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
