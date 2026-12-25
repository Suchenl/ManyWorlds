#!/usr/bin/env python3
"""Assemble the anonymous CVPR supplementary package and check it.

    python3 tools/build_supplementary.py --appendix supp.pdf --video overview_anonymous.mp4 --out <dir>

Writes <dir>/supplementary_materials/ (README.md, index.html with its assets, appendix.pdf, video/,
SHA256SUMS) and <dir>/supplementary_materials.zip. Fails if the package exceeds the size limit, if a
text file contains an identifying string, if a PDF carries author metadata, or if a video carries
container tags beyond the encoder. Needs ffprobe; standard library otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_MB = 100
ALLOWED_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}
sys.path.insert(0, str(ROOT / "tools"))
from build_site import IDENTIFYING as PUBLIC_PATTERNS, private_patterns  # noqa: E402

IDENTIFYING = re.compile("|".join(PUBLIC_PATTERNS + private_patterns()), re.I)
README = """# Anonymous CVPR 2027 supplementary material

Open `index.html` in a browser (no server needed; the 中文 button switches the page to Chinese). The page summarizes the method and results and routes to:

- `appendix.pdf` — the supplementary appendix (cross-referenced from the main paper as Supp. A–E).
- `video/ManyWorlds_overview.mp4` — a {minutes} overview video with English voice-over, on-screen subtitles and background music (also embedded at the top of `index.html`).
- Released and rejected re-renderings (Gallery, Rejected and Ghost arm sections; files in `assets/media/`): each
  clip shows the source demonstration and the re-rendering side by side; the Benchmark section compares generators
  on the same unit.
- Real-robot rollouts (the "Policy check" section at the end; files in `assets/media/real/`): π0.5 trained on
  2D Aug + Verified data, base and wrist cameras side by side at 4× speed.
- RoboTwin rollouts (same section; files in `assets/media/robotwin/`): Diffusion Policy trained on Source vs. Verified
  data replaying the same test episode of the paper evaluation, head camera, real time.

All numbers follow the submitted paper. File names, container metadata and page text contain no author or
institution information. `SHA256SUMS` lists every file.
"""


def probe_tags(f: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(f)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    tags = dict(j.get("format", {}).get("tags", {}))
    for s in j.get("streams", []):
        tags.update({f"stream:{k}": v for k, v in s.get("tags", {}).items()})
    return tags


def pdf_info(f: Path) -> str:
    raw = f.read_bytes()
    m = re.search(rb"/Author\s*\(([^)]*)\)", raw)
    return m.group(1).decode(errors="replace") if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--appendix", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pkg = a.out / "supplementary_materials"
    if pkg.exists():
        shutil.rmtree(pkg)
    subprocess.run([sys.executable, str(ROOT / "tools/build_site.py"), "--anonymous", "--out", str(pkg),
                    "--video", "video/ManyWorlds_overview.mp4"], check=True)
    shutil.copyfile(a.appendix, pkg / "appendix.pdf")
    (pkg / "video").mkdir()
    shutil.copyfile(a.video, pkg / "video/ManyWorlds_overview.mp4")
    sec = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a.video)],
                               capture_output=True, text=True, check=True).stdout)
    (pkg / "README.md").write_text(README.format(minutes=f"{int(sec // 60)}:{int(sec % 60):02d}-minute"))

    problems = []
    for f in sorted(pkg.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(pkg)
        if IDENTIFYING.search(str(rel)):
            problems.append(f"file name: {rel}")
        if f.suffix in {".html", ".css", ".js", ".json", ".md", ".svg", ".txt"}:
            problems += [f"{rel}: {m.group(0)}" for m in IDENTIFYING.finditer(f.read_text(errors="replace"))]
        elif f.suffix == ".mp4":
            extra = {k: v for k, v in probe_tags(f).items() if k.split(":")[-1] not in ALLOWED_TAGS and
                     not (k == "stream:handler_name" and v in {"VideoHandler", "SoundHandler", "Core Media Video", "Core Media Audio"}) and k != "stream:vendor_id"
                     and k != "stream:language"}
            if extra:
                problems.append(f"{rel}: video tags {extra}")
        elif f.suffix == ".pdf" and pdf_info(f):
            problems.append(f"{rel}: PDF author {pdf_info(f)!r}")
    if problems:
        sys.exit("anonymity check failed:\n" + "\n".join(problems[:50]))

    files = sorted(p for p in pkg.rglob("*") if p.is_file())
    (pkg / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(pkg)}\n" for p in files))
    zpath = a.out / "supplementary_materials.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo(str(Path("supplementary_materials") / p.relative_to(pkg)), date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED if p.suffix in {".mp4", ".jpg", ".png", ".pdf"} else zipfile.ZIP_DEFLATED
                z.writestr(info, p.read_bytes())
    mb = zpath.stat().st_size / 1e6
    if mb > LIMIT_MB:
        sys.exit(f"{zpath.name} is {mb:.1f} MB, above the {LIMIT_MB} MB limit")
    print(f"{zpath}: {mb:.1f} MB, {len(files) + 1} files; anonymity checks passed")


if __name__ == "__main__":
    main()
