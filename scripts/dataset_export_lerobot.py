#!/usr/bin/env python
"""Export generated units as LeRobot v2.1 datasets (accepted -> release/, others -> rejected/).

Examples
  # 20-unit end-to-end test over several source datasets
  python scripts/dataset_export_lerobot.py --model h3_sv --out outputs/dataset/release_test \
      --quota rc:4,agibot:2,coin:2,dexora:1,droid:2,galaxea:1,oxe-bridge:1,oxe-fractal:1,oxe-toto:1,rh20t:1,rm2:2,rsw:1,t30:1 \
      --validate
  # explicit units (unit dir names under generations/<model>/, or full paths)
  python scripts/dataset_export_lerobot.py --model h3_sv --units rc-CloseFridge-ep000033-left__scene_strong --out /tmp/x
  # dataset pilot outside bench (scores merged by dataset_verify.py; release needs a view check)
  python scripts/dataset_export_lerobot.py --generations $W/generations --model h3_sv_turbo --all \
      --sources $W/sources --requests $W/pilot.jsonl --score-dir $W/scores --require-view --out $W/export
  # official loader check of an existing export (lerobot<=0.3.x on PYTHONPATH)
  python scripts/dataset_export_lerobot.py --out outputs/dataset/release_test --check-only --lerobot-check

Lists every source whose actions cannot be read in <out>/skipped_units.jsonl. IO only; keep
OMP_NUM_THREADS small and run under nice on the shared dev machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.paths import BENCH_OUT  # noqa: E402
from manyworlds.release.export import (  # noqa: E402
    export, list_units, load_requests, select_units, unit_ref, validate_export,
)


def parse_quota(text: str) -> dict[str, int]:
    out = {}
    for part in text.split(","):
        if part.strip():
            k, v = part.split(":")
            out[k.strip()] = int(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="h3_sv")
    ap.add_argument("--root", default="", help="generation root ('' = generations/<model>, or e.g. _object_pilot)")
    ap.add_argument("--units", nargs="*", default=None, help="unit names or unit directories")
    ap.add_argument("--units-file", default=None, help="text file, one unit name / path per line")
    ap.add_argument("--quota", default=None, help="prefix:count,... automatic selection (scored units first)")
    ap.add_argument("--all", action="store_true", help="export every unit of --model/--root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--generations", default=str(BENCH_OUT / "generations"),
                    help="generations directory holding <model>/ (e.g. a pilot workspace outside bench)")
    ap.add_argument("--requests", action="append", default=[],
                    help="request jsonl(s) (dataset manifests are matched by unit_id); default bench requests")
    ap.add_argument("--sources", default=str(BENCH_OUT / "sources"))
    ap.add_argument("--no-canonical", action="store_true", help="use output.mp4 even when output_canonical.mp4 exists")
    ap.add_argument("--link-videos", action="store_true", help="symlink videos instead of copying")
    ap.add_argument("--temporal-expand", choices=["rife", "nn", "none"], default="rife",
                    help="expand subsampled generator clips to one frame per source frame (none = v1 81K release)")
    ap.add_argument("--score-dir", action="append", default=[], help="extra scores/<model>/<unit>.json roots (searched first)")
    ap.add_argument("--motion-dir", action="append", default=[],
                    help="gate v8 motion results <dir>/<model>/<unit>.json (e.g. <W>/motion_v8)")
    ap.add_argument("--motion-vlm-dir", action="append", default=[],
                    help="gate v8 rescue VLM scores <dir>/<model>/<unit>.json (e.g. <W>/motion_vlm)")
    ap.add_argument("--no-motion-rescue", action="store_true", help="pure gate v8 (no VLM rescue outside the boundary)")
    ap.add_argument("--require-view", action="store_true", help="units without a view check stay unreleased (dataset)")
    ap.add_argument("--require-edit", action="store_true",
                    help="gate v7: non-object p_edit + luma floor; units missing them stay unreleased")
    ap.add_argument("--validate", action="store_true", help="structural validation after export")
    ap.add_argument("--lerobot-check", action="store_true", help="load with the official lerobot (v2.1) loader")
    ap.add_argument("--video-backend", default=None, help="lerobot video backend (pyav | torchcodec)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--probe-sources", action="store_true",
                    help="only try the action readers on every bench source; writes <out>/source_signal_coverage.json")
    args = ap.parse_args()
    out = Path(args.out)

    if args.probe_sources:
        from manyworlds.release.export import probe_sources

        cov = probe_sources(Path(args.sources))
        out.mkdir(parents=True, exist_ok=True)
        (out / "source_signal_coverage.json").write_text(json.dumps(cov, indent=1))
        for d, v in cov.items():
            print(f"{d:20s} ok={v['ok']:4d} fail={v['fail']:3d} state={v['state_dims']} action={v['action_dims']} {v['action_kind']}")
        return 0 if all(v["fail"] == 0 for v in cov.values()) else 1

    if not args.check_only:
        gens = Path(args.generations)
        base = gens / args.root / args.model if args.root else gens / args.model
        names = list(args.units or [])
        if args.units_file:
            names += [l.strip() for l in Path(args.units_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
        if names:
            units = [unit_ref(n if "/" in n else base / n, gens) for n in names]
        else:
            units = list_units(args.model, args.root, gens)
            if args.quota:
                units = select_units(units, parse_quota(args.quota))
            elif not args.all:
                ap.error("give --units/--units-file, --quota or --all")
        requests = load_requests(*map(Path, args.requests)) if args.requests else None
        summary = export(units, out, Path(args.sources), requests, prefer_canonical=not args.no_canonical,
                         link_videos=args.link_videos, extra_score_dirs=tuple(Path(d) for d in args.score_dir),
                         require_view=args.require_view, require_edit=args.require_edit,
                         motion_dirs=tuple(Path(d) for d in args.motion_dir), motion_rescue=not args.no_motion_rescue,
                         motion_vlm_dirs=tuple(Path(d) for d in args.motion_vlm_dir),
                         temporal_expand=args.temporal_expand)
        print(json.dumps(summary, indent=1))

    ok = True
    if args.validate or args.check_only:
        res = validate_export(out)
        (out / "validation.json").write_text(json.dumps(res, indent=1))
        for r in res:
            print(f"validate {'OK ' if r['ok'] else 'ERR'} {r['root']} episodes={r['episodes']} frames={r['frames']} {r['errors'][:3]}")
        ok &= all(r["ok"] for r in res)
    if args.lerobot_check:
        from manyworlds.release.lerobot_check import check_export

        res = check_export(out, args.video_backend)
        (out / "lerobot_check.json").write_text(json.dumps(res, indent=1))
        for r in res:
            print(f"lerobot {'OK ' if r['ok'] else 'ERR'} {r['root']} {r.get('episodes')} eps {r.get('frames')} frames "
                  f"items={r.get('items_read')} backend={r.get('video_backend')} {r['errors'][:3]}")
        ok &= all(r["ok"] for r in res)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
