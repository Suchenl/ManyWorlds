#!/usr/bin/env python3
"""Build the ManyWorlds project page from site_src/ (index.html, data/*.json, assets/).

    python3 tools/build_site.py                                   # public page -> site/index.html (+ site/assets/img)
    python3 tools/build_site.py --anonymous --out <dir>           # anonymous offline page + only the media it uses

site_src/index.html marks variant-only blocks with <!--PUBLIC-->...<!--/PUBLIC--> and <!--ANON-->...<!--/ANON-->.
Authors, links and BibTeX come from site_src/authors.json; while it has "pending": true the public page shows a
placeholder and the build prints a warning. The page itself is assembled by site_src/tools/build_page.py (CSS, JS,
Chinese strings and data inlined into one file); videos and images stay external under assets/. The anonymous build
fails if any identifying string remains. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "site_src"
SITE = ROOT / "site"
sys.path.insert(0, str(SRC / "tools"))
from build_page import STATIC_RE, embed, fill, inline_assets, load_data, sync_numbers  # noqa: E402

BLOCK = {"public": ("PUBLIC", "ANON"), "anonymous": ("ANON", "PUBLIC")}
IDENTIFYING = [r"Suchenl", r"github\.com", r"github\.io", r"arxiv\.org"]
MEDIA_EXT = re.compile(r"\.(mp4|webm|jpe?g|png|webp|gif|svg)$", re.I)
ICON = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">{}</svg>')
PDF_ICON = ICON.format('<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>')
PLAY_ICON = ICON.format('<rect x="2" y="5" width="20" height="14" rx="2"/><path d="m10 9 5 3-5 3z"/>')


def private_patterns() -> list[str]:
    """Extra regexes (one per line) naming internal hosts, paths and people; kept out of the repository."""
    path = Path(os.environ.get("MANYWORLDS_ANON_PATTERNS", SRC / "anonymity_patterns.local.txt"))
    if not path.is_file():
        sys.exit(f"anonymous build needs the private pattern list {path} (or set MANYWORLDS_ANON_PATTERNS)")
    return [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]


def variant(text: str, keep: str, drop: str) -> str:
    text = re.sub(rf"[ \t]*<!--{drop}-->.*?<!--/{drop}-->\n?", "", text, flags=re.S)
    return text.replace(f"<!--{keep}-->", "").replace(f"<!--/{keep}-->", "")


def authors_html(cfg: dict) -> str:
    if cfg.get("pending"):
        return '<div class="authors">Author list to be announced</div>'
    names = []
    for a in cfg["authors"]:
        marks = [str(i) for i in a.get("affiliations", [])]
        if a.get("equal"):
            marks.append("†")
        if a.get("corresponding"):
            marks.append("*")
        if a.get("leader"):
            marks.append("‡")
        mark = ",".join(marks)
        label = html.escape(a["name"]) + (f"<sup>{mark}</sup>" if mark else "")
        names.append(f'<a href="{html.escape(a["url"])}">{label}</a>' if a.get("url") else label)
    affils = " · ".join(f"<sup>{i}</sup>{html.escape(n)}" for i, n in enumerate(cfg["affiliations"], 1))
    notes = " · ".join(html.escape(n) for n in cfg.get("notes", []))
    links = ", ".join(f'<span>{n}</span>' for n in names)
    return (f'<div class="authors no-i18n">{links}</div>'
            '<details class="credits"><summary class="local" data-zh-copy="单位与作者贡献">Affiliations and contributions</summary>'
            f'<div>{affils}<br>{notes}</div></details>')


def bibtex(cfg: dict, kind: str) -> str:
    if kind == "anonymous":
        return "\n".join([f"@misc{{manyworlds{cfg['year']},", f"  title = {{{cfg['title']}}},",
                          "  author = {Anonymous},", f"  year = {{{cfg['year']}}}", "}"])
    fields = {
        "title": cfg["title"],
        "author": " and ".join(a["name"] for a in cfg["authors"]),
        "year": cfg["year"],
        "eprint": cfg["arxiv_id"],
        "archivePrefix": "arXiv",
        "primaryClass": cfg["primary_class"],
        "url": f"https://arxiv.org/abs/{cfg['arxiv_id']}",
    }
    body = ",\n".join(f"  {key:13} = {{{value}}}" for key, value in fields.items())
    return "@misc{" + cfg["bibtex_key"] + ",\n" + body + "\n}"


def paper_meta(cfg: dict, url: str, pdf: str) -> str:
    tags = [("title", cfg["title"]), *(("author", a["name"]) for a in cfg["authors"]),
            ("date", cfg["submitted"]), ("arxiv_id", cfg["arxiv_id"]),
            ("abstract_html_url", url), ("pdf_url", pdf)]
    return "\n".join(f'<meta name="citation_{name}" content="{html.escape(value)}">' for name, value in tags)


def video_button(src: str | None) -> str:
    return f'<a class="btn" href="#overview">{PLAY_ICON}<span class="local" data-zh-copy="观看短片">Watch film</span></a>' if src else ""


def video_section(src: str | None, refs: set) -> str:
    if not src:
        return ""
    video = ('<figure id="overview"><div class="ovw">'
             f'<video controls playsinline preload="none" poster="assets/video/manyworlds_promo.jpg" src="{html.escape(src,quote=True)}"></video></div>')
    if src != "assets/video/manyworlds_promo.mp4":
        return video + "</figure>"
    # The movie carries open captions. The transcript provides search and seek on file:// too.
    cues = json.loads((SRC / "data/film_captions.json").read_text(encoding="utf-8"))
    # Optional stills generated by tools/make_transcript_preview.py. Fetch only the selected one.
    if (SRC / "assets/video/transcript").is_dir():
        for i, row in enumerate(cues):
            row["preview"] = f"assets/video/transcript/{i:02d}.webp"
            refs.add(row["preview"])
    payload = json.dumps(cues, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (video + '<figcaption class="no-i18n">'
            '<span class="film-meta local" data-zh-copy="项目短片 · 2 分 06 秒 · 中英双语字幕">Project film · 2:06 · English and Chinese subtitles</span>'
            '<span class="film-brief local" data-zh-copy="项目短片 · 2:06">Project film · 2:06</span>'
            '<div class="film-tools" hidden>'
            '<span class="film-clock" aria-hidden="true"><time>0:00</time> / 2:06</span>'
            '<button class="film-follow" type="button" aria-pressed="true" aria-controls="film-transcript">'
            '<span class="local" data-zh-copy="自动跟随">Auto-scroll</span>'
            '<span class="local" data-zh-copy="回到当前句">Resume sync</span></button></div>'
            '<button type="button" id="film-toggle" class="film-toggle" hidden aria-expanded="false" aria-controls="film-transcript">'
            '<span class="local" data-zh-copy="双语文稿">Transcript</span></button></figcaption>'
            '<div class="no-i18n" id="film-transcript" role="region" aria-labelledby="film-toggle" hidden></div>'
            f'<script type="application/json" id="film-cues">{payload}</script></figure>')


def media_refs(x, acc: set) -> set:
    if isinstance(x, dict):
        for v in x.values():
            media_refs(v, acc)
    elif isinstance(x, list):
        for v in x:
            media_refs(v, acc)
    elif isinstance(x, str) and x.startswith("assets/") and MEDIA_EXT.search(x):
        acc.add(x)
    return acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anonymous", action="store_true")
    ap.add_argument("--out", type=Path, help="output directory (default: site/)")
    ap.add_argument("--video", help="overview video path relative to the output directory")
    a = ap.parse_args()
    kind = "anonymous" if a.anonymous else "public"
    out = (a.out or SITE).resolve()
    cfg = json.loads((SRC / "authors.json").read_text())

    data = load_data()
    data["paper"] = sync_numbers(data["paper"], data["numbers"])
    data["paper"]["bibtex"] = bibtex(cfg, kind)
    paper_url = f"https://arxiv.org/abs/{cfg['arxiv_id']}"
    pdf_url = f"https://arxiv.org/pdf/{cfg['arxiv_id']}"
    data["paper"]["links"] = {"paper": None, "code": None, "dataset": None}
    if kind == "public":
        data["paper"]["links"].update(paper=paper_url, code="https://github.com/Suchenl/ManyWorlds",
                                      dataset="https://huggingface.co/datasets/Suchenl/ManyWorlds-81K")
    values = data["numbers"]["values"]
    data["paper"] = json.loads(fill(json.dumps(data["paper"], ensure_ascii=False), values))

    default_video = "assets/video/manyworlds_promo.mp4"
    vid = a.video or (default_video if kind == "public" and (SITE / default_video).is_file() else None)
    refs = media_refs(data["media"], set())
    page = variant((SRC / "index.html").read_text(encoding="utf-8"), *BLOCK[kind])
    page = (page.replace("@@AUTHORS@@", authors_html(cfg))
                .replace("@@PAPER_TITLE@@", html.escape(cfg["title"]))
                .replace("@@PAPER_META@@", paper_meta(cfg, paper_url, pdf_url))
                .replace("@@ARXIV_ID@@", cfg["arxiv_id"]).replace("@@ARXIV_URL@@", paper_url)
                .replace("@@PDF_URL@@", pdf_url).replace("@@PAPER_ICON@@", PDF_ICON)
                .replace("@@VIDEO_BUTTON@@", video_button(vid)).replace("@@VIDEO_SECTION@@", video_section(vid, refs)))
    if "@@" in page:
        sys.exit(f"unfilled placeholder: {sorted(set(re.findall(r'@@\\w+@@', page)))}")
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    page = embed(fill(page, values), {**data, "media_base": "", "prefer_embedded": True, "built": built})
    page = inline_assets(page, "")

    out.mkdir(parents=True, exist_ok=True)
    refs |= {m.group(2)[:-1] for m in STATIC_RE.finditer(page)}
    refs |= set(re.findall(r'(?:src|poster|href)="(assets/[^"]+)"', page))
    missing = sorted(r for r in refs if not (SRC / r).is_file())
    if missing:
        sys.exit(f"missing assets ({len(missing)}): {missing[:5]}")
    for r in sorted(refs):
        src, dst = (SRC / r).resolve(), out / r
        if src == dst.resolve():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    # Version the tab icon and the navbar logo together after resolving local paths.
    icon = "assets/favicon.svg"
    if icon in refs:
        version = hashlib.sha256((out / icon).read_bytes()).hexdigest()[:12]
        page = page.replace(f'"{icon}"', f'"{icon}?v={version}"')
    if kind == "public":
        (out / "manyworlds.bib").write_text(data["paper"]["bibtex"] + "\n", encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{out / 'index.html'}: {kind}, {len(page.encode()) / 1e6:.2f} MB, {len(refs)} assets")
    if kind == "public" and cfg.get("pending"):
        print("WARNING: site_src/authors.json is pending; the public page shows a placeholder author line.")
    if kind == "anonymous":
        names = [] if cfg.get("pending") else [re.escape(x["name"]) for x in cfg["authors"]] + \
                [re.escape(x) for x in cfg["affiliations"]]
        pattern = re.compile("|".join(IDENTIFYING + private_patterns() + names), re.I)
        hits = []
        for f in out.rglob("*"):
            rel = f.relative_to(out).as_posix()
            hits += [f"path {rel}: {m.group(0)}" for m in pattern.finditer(rel)]
            if f.is_file() and f.suffix in {".html", ".css", ".js", ".json", ".md", ".txt", ".svg"}:
                hits += [f"{rel}: {m.group(0)}" for m in pattern.finditer(f.read_text(errors="replace"))]
        if hits:
            sys.exit("identifying strings in the anonymous build:\n" + "\n".join(hits[:40]))
        print("anonymity scan: no identifying strings")


if __name__ == "__main__":
    main()
