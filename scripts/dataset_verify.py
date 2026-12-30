#!/usr/bin/env python3
"""Release-gate checks outside the W1 scorer, merged into <root>/scores/<model>/<unit>.json.

    view         camera view consistency (CPU; SIFT + ECC fallback)        -> view_err, match_frac, struct_err, struct_cc
    object_edit  Qwen3-VL-32B paired judge (HTTP); object family only, or every family with --families all -> p_edit
    exposure     mean luma of K generated / source frames (CPU)           -> luma, luma_src

Run on a remote node (never on the dev host), after or alongside scripts/bench_score_preservation.py --bench-root <root>:

    tgpu --ip <ip> bash -lc 'cd <repo> && PYTHONPATH=src <python> scripts/dataset_verify.py view \
        --root outputs/dataset --model h3_sv_turbo --shard 0 --nshard 8'
    ... scripts/dataset_verify.py object_edit --root outputs/dataset --model h3_sv_turbo --urls http://<ip>:18741/v1

Existing keys of other checks in the score file are kept; a unit whose keys are already present is skipped unless
--overwrite.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manyworlds.verify import exposure, object_edit, view  # noqa: E402

KEYS = {"view": ("view_err", "match_frac"), "object_edit": ("p_edit",), "exposure": ("luma", "luma_src")}


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def merge(path: Path, g: dict, metrics: dict, meta: dict) -> None:
    with locked(path):
        rec = json.loads(path.read_text()) if path.exists() else {
            "model": g["model"], "source_id": g["source_id"], "request_id": g["request_id"], "metrics": {},
            "usable": None, "extra": {}}
        rec["metrics"].update(metrics)
        rec.setdefault("extra", {}).setdefault("verify", {}).update(meta)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        tmp.replace(path)


def gen_video(d: Path) -> Path | None:
    return next((d / n for n in ("output_canonical.mp4", "output.mp4") if (d / n).exists()), None)


def family(g: dict) -> str:
    return (g.get("extra") or {}).get("family") or g["request_id"].rsplit("_", 1)[0]


def units(args) -> list[tuple[dict, Path, Path, Path]]:
    root = Path(args.root)
    out = []
    for gp in sorted((root / "generations" / args.model).glob("*/generation.json"))[args.shard :: args.nshard]:
        g = json.loads(gp.read_text())
        if g.get("status") != "ok" or (args.check == "object_edit" and args.families != "all"
                                       and family(g) != "object"):
            continue
        gv, sv = gen_video(gp.parent), root / "sources" / g["source_id"] / "source.mp4"
        sp = root / "scores" / args.model / f"{g['source_id']}__{g['request_id']}.json"
        if gv is None or not sv.exists():
            continue
        if not args.overwrite and sp.exists():
            m = json.loads(sp.read_text()).get("metrics", {})
            if all(k in m for k in KEYS[args.check]):
                continue
        out.append((g, gv, sv, sp))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=sorted(KEYS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--urls", default="", help="comma-separated OpenAI-compatible base URLs (object_edit)")
    ap.add_argument("--families", choices=("object", "all"), default="object", help="object_edit: families judged")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.check == "object_edit" and not args.urls:
        ap.error("--urls is required for object_edit")
    todo = units(args)
    print(f"[verify] {args.check} {args.model}: {len(todo)} units", flush=True)
    judge = object_edit.Judge(args.urls.split(",")) if args.check == "object_edit" else None

    def one(item) -> bool:
        g, gv, sv, sp = item
        try:
            if args.check == "view":
                merge(sp, g, view.check(sv, gv), {"view": {"video": gv.name, "k": view.K}})
            elif args.check == "exposure":
                merge(sp, g, {"luma": exposure.mean_luma(gv), "luma_src": exposure.mean_luma(sv)},
                      {"exposure": {"video": gv.name, "k": exposure.K}})
            elif parts := (g.get("extra") or {}).get("parts"):
                # compositional edit: every part must be visible, so p_edit is the weakest part's
                edits = [p["text"].replace('"', "'") for p in parts]
                ps = [judge.p_edit(sv, gv, e) for e in edits]
                p = None if any(x is None for x in ps) else min(ps)
                merge(sp, g, {"p_edit": p, "p_edit_parts": ps},
                      {"object_edit": {"video": gv.name, "edit": edits, "k": object_edit.K}})
            else:
                edit = object_edit.edit_text(g.get("prompt", ""), (g.get("extra") or {}).get("fidelity_question", ""))
                merge(sp, g, {"p_edit": judge.p_edit(sv, gv, edit)},
                      {"object_edit": {"video": gv.name, "edit": edit, "k": object_edit.K}})
            return True
        except Exception:  # noqa: BLE001 - one bad unit must not stop the shard
            print(f"[verify] {sp.stem} FAILED\n{traceback.format_exc()}", flush=True)
            return False

    with ThreadPoolExecutor(args.workers) as ex:
        ok = sum(ex.map(one, todo))
    print(f"[verify] {args.check} done {ok}/{len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
