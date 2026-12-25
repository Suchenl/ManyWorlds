#!/usr/bin/env python3
"""Collect the project-page media: selected re-rendering clips and paper figures.

    python tools/make_site_media.py --media-root <internal page root> --paper <paper dir> --out <dir>

Clips are remuxed without re-encoding and with container metadata dropped; figures are rendered from
the paper PDFs with PyMuPDF. Writes <out>/assets/{media,img}/ and <out>/data/media.json. Needs ffmpeg
and PyMuPDF; run on a CPU node.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERO = [
    "rc-PickPlaceStoveToCounter-ep000048-right", "agibot-t555-ep789498-head", "droid-ep000596-exterior2",
    "rt-aloha-grab_roller-clean-pub29-head", "galaxea-arrangefruits-ep000018-headrgb",
    "t30-waterpottedplant-ep000891-globalrealsenser", "rh20t-t0103u0014s0011c0004-036422060909",
    "coin-galbotg1organizetable-ep000026-camleftheadrgb",
]
SKIP_REJECTED = {"rh20t-t0101u0007s0008c0002-037522062165__robot_appearance_moderate"}  # second keypoint example
PER_FAMILY = 4
FAMILIES = ["scene", "lighting", "material", "clutter", "robot_appearance", "object"]
FIGURES = {  # paper PDF (relative to the paper dir) -> page image name and width in px
    "fig/main/teaser/v12/teaser_comic_lightblue.pdf": ("teaser.jpg", 2400),
    "fig/main/method/v15/method_comic.pdf": ("pipeline.jpg", 2400),
    "fig/main/policy/results_v4.pdf": ("policy_results.png", 2000),
    "fig/main/dataset/dataset_v4.pdf": ("dataset.jpg", 2000),
    "fig/main/quality/gallery_v4.pdf": ("failures.jpg", 2000),
}
KEEP = ("dataset", "embodiment", "domain", "family", "variant", "task", "edit", "panels", "reason")


def remux(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v", "-c", "copy", "-map_metadata", "-1",
                    "-map_chapters", "-1", "-movflags", "+faststart", str(dst)], check=True)


def entry(item: dict, root: Path, out: Path) -> dict:
    v = item["video"]
    for key in ("src", "poster"):
        src = root / v[key]
        if key == "src":
            remux(src, out / v[key])
        else:
            (out / v[key]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out / v[key])
    e = {k: item[k] for k in KEEP if k in item}
    e["video"] = {k: v[k] for k in ("src", "poster", "w", "h", "cols", "rows", "sec")}
    return e


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media-root", type=Path, required=True)
    ap.add_argument("--paper", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    media = json.loads((a.media_root / "data/media.json").read_text())
    by_src = {h["source"]: h for h in media["hero"]}
    gallery = []
    for fam in FAMILIES:
        items = [g for g in media["gallery"] if g["family"] == fam]
        seen, picked = set(), []
        for g in items:  # one clip per collection first, for variety
            if g["dataset"] not in seen:
                seen.add(g["dataset"]); picked.append(g)
        gallery += (picked + [g for g in items if g not in picked])[:PER_FAMILY]
    out = {
        "hero": [entry(by_src[s], a.media_root, a.out) | {"units": list(by_src[s]["units"])} for s in HERO],
        "gallery": [entry(g, a.media_root, a.out) for g in gallery],
        "combo": [entry(g, a.media_root, a.out) for g in media["combo"]],
        "rejected": [entry(r, a.media_root, a.out) for r in media["rejected"] if r["unit"] not in SKIP_REJECTED],
    }
    (a.out / "data").mkdir(parents=True, exist_ok=True)
    (a.out / "data/media.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    import pymupdf
    (a.out / "assets/img").mkdir(parents=True, exist_ok=True)
    for pdf, (name, width) in FIGURES.items():
        page = pymupdf.open(a.paper / pdf)[0]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(width / page.rect.width, width / page.rect.width), alpha=False)
        target = a.out / "assets/img" / name
        if name.endswith(".jpg"):
            pix.save(target, jpg_quality=86)
        else:
            pix.save(target)
        print(f"{target.name}: {pix.width}x{pix.height}, {target.stat().st_size / 1e6:.2f} MB")
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
