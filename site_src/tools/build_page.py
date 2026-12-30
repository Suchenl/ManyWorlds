#!/usr/bin/env python3
"""Build the self-contained page and refresh the data snapshot embedded in index.html (v2 page).

    python3 tools/build_page.py                  # dist/index.html + refresh index.html embed
    python3 tools/build_page.py --no-sync-index  # only dist/index.html
    python3 tools/build_page.py --media-base "" --out ../site/index.html

dist/index.html inlines assets/css/site.css, assets/js/site.js and data/{paper,media,numbers}.json, so it renders when
opened alone (file://). Dataset numbers come from data/numbers.json (scripts/dataset/dataset_numbers.py): the structured
dataset fields of data/paper.json are re-synced from it (and written back), and {{key}} placeholders in paper.json and
index.html are filled (dist at build time; the source index.html at run time by site.js). Videos, posters and figures stay external and are referenced with --media-base
(default "../", i.e. site_src/assets/... as seen from dist/). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS_TAG = '<link rel="stylesheet" href="assets/css/site.css">'
JS_TAG = '<script src="assets/js/site.js"></script>'
I18N_TAG = '<script src="assets/js/i18n_zh.js"></script>'
EMBED_RE = re.compile(r'(<script type="application/json" id="page-data">)(.*?)(</script>)', re.S)
STATIC_RE = re.compile(r'((?:src|href)=")(assets/(?:img|media)/[^"]+")')


PH_RE = re.compile(r"\{\{(\w+)\}\}")
SHARE_KEY = {"Start": "start", "Cam": "camera", "Mot": "motion", "Obj": "object", "Edit": "edit", "Ghost": "ghost",
             "Temp": "temporal", "Vis": "visibility"}
FAM_NAME = {"scene": "Scene", "lighting": "Lighting", "material": "Material", "clutter": "Distractors",
            "robot_appearance": "Robot appearance", "object": "Object"}


def load_data() -> dict:
    return {n: json.loads((ROOT / "data" / f"{n}.json").read_text(encoding="utf-8")) for n in ("paper", "media", "numbers")}


def fill(text: str, values: dict) -> str:
    missing = sorted({k for k in PH_RE.findall(text) if k not in values})
    if missing:
        sys.exit(f"placeholders without a value in data/numbers.json: {missing}")
    return PH_RE.sub(lambda m: values[m.group(1)], text)


def sync_numbers(paper: dict, nums: dict) -> dict:
    """Structured dataset fields of paper.json from numbers.json (strings keep their {{key}} placeholders)."""
    v, fams = nums["values"], {f["family"]: f for f in nums["families"]}
    num = lambda k: int(v[k].replace(",", ""))  # noqa: E731
    stats = {"verified video–action pairs": "{{nRel}}", "of {{nGen}} requests released": "{{pRel}}%",
             "source demonstrations": "{{nSrcRel}}", "embodiments, simulated and real": "{{nEmb}}",
             "released pairs per GPU-hour, incl. verification": "{{nPerGPUh}}"}
    for s in paper["stats"]:
        if s["k"] in stats:
            s["v"] = stats[s["k"]]
    r = paper["release"]
    r.update(released=num("nRel"), rendered=num("nGen"), rate=float(v["pRel"]), hours=num("nRelHours"),
             frames=v["nRelFrames"])
    for f in r["families"]:
        f["rate"] = fams[f["key"]]["rate"]
        f["paper"] = f"{round(fams[f['key']]['rate'])}%"
    r["families"].sort(key=lambda f: -f["rate"])
    fm = paper["fail_modes"]
    col = {"View": "Cam", "Motion": "Mot", "Edit": "Edit", "Temporal": "Temp", "Ghost": "Ghost", "Start": "Start",
           "Visibility": "Vis", "Object": "Obj"}
    rows = []
    for key in ("scene", "lighting", "material", "clutter", "robot_appearance", "object"):
        f = fams[key]
        rows.append([FAM_NAME[key], f["rejected"], *[round(f["rejected_share"][col[c]]) for c in fm["columns"][1:]]])
    tot = sum(f["rejected"] for f in fams.values())
    rows.append(["All", tot, *[int(v["pRej" + col[c]]) for c in fm["columns"][1:]]])
    fm["rows"] = rows
    for f in paper["family_pipelines"]["families"]:
        g = fams[f["key"]]
        f["n"], f["rejected"] = g["units"], g["rejected"]
        f["share"] = {SHARE_KEY[k]: round(x) for k, x in g["rejected_share"].items()}
    paper["coverage"]["rows"] = [[c["collection"], f"{c['released']:,}", f"{c['all_checks_pct']:.1f}",
                                  f"{c['strict_pct']:.1f}"] for c in nums["coverage"]]
    for row in paper["throughput"]["rows"]:
        if row["cells"][0] == "H3 turbo (production)":
            row["cells"] = ["H3 turbo (production)", "{{nSPerAtt}}", "{{nAttPerGPUh}}", "{{pRel}}%", "{{nPerGPUh}}"]
    paper["dataset_compare"]["rows"][-1] = ["ManyWorlds-{{nRelK}}K", "{{nSrcRel}}", "{{nEmb}}", "S / R",
                                            "{{pRelPerTraj}} / traj.", "per sample"]
    return paper


def embed(html: str, payload: dict) -> str:
    if not EMBED_RE.search(html):
        sys.exit('index.html: <script type="application/json" id="page-data"> block not found')
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return EMBED_RE.sub(lambda m: m.group(1) + blob + m.group(3), html, count=1)


def inline_assets(html: str, media_base: str) -> str:
    css = (ROOT / "assets/css/site.css").read_text(encoding="utf-8")
    js = (ROOT / "assets/js/site.js").read_text(encoding="utf-8")
    i18n = (ROOT / "assets/js/i18n_zh.js").read_text(encoding="utf-8")
    for tag in (CSS_TAG, JS_TAG, I18N_TAG):
        if tag not in html:
            sys.exit(f"index.html: expected tag not found: {tag}")
    html = html.replace(CSS_TAG, "<style>\n" + css.replace("</style", "<\\/style") + "\n</style>", 1)
    html = html.replace(I18N_TAG, "<script>\n" + i18n.replace("</script", "<\\/script") + "\n</script>", 1)
    html = html.replace(JS_TAG, "<script>\n" + js.replace("</script", "<\\/script") + "\n</script>", 1)
    html = STATIC_RE.sub(lambda m: m.group(1) + media_base + m.group(2), html)
    return html.replace('<div class="nostyle-warning"', '<div class="nostyle-warning" hidden', 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "dist" / "index.html"))
    ap.add_argument("--media-base", default="../", help='prefix for relative asset paths (default "../")')
    ap.add_argument("--no-sync-index", action="store_true")
    args = ap.parse_args()

    index = ROOT / "index.html"
    src = index.read_text(encoding="utf-8")
    data = load_data()
    data["paper"] = sync_numbers(data["paper"], data["numbers"])
    paper_json = ROOT / "data" / "paper.json"
    synced_paper = json.dumps(data["paper"], ensure_ascii=False, indent=1) + "\n"
    if synced_paper != paper_json.read_text(encoding="utf-8"):
        paper_json.write_text(synced_paper, encoding="utf-8")
        print("data/paper.json: dataset fields re-synced from data/numbers.json")
    values = data["numbers"]["values"]
    filled = {**data, "paper": json.loads(fill(json.dumps(data["paper"], ensure_ascii=False), values))}
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not args.no_sync_index:
        synced = embed(src, {**filled, "media_base": "", "prefer_embedded": False, "built": built})
        if synced != src:
            index.write_text(synced, encoding="utf-8")
        src = synced
        print(f"index.html: embedded snapshot refreshed ({len(synced) / 1024:.0f} KB)")
    single = embed(fill(src, values), {**filled, "media_base": args.media_base, "prefer_embedded": True, "built": built})
    single = inline_assets(single, args.media_base)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(single, encoding="utf-8")
    print(f"{out}: {len(single) / 1024:.0f} KB, media base {args.media_base!r}")


if __name__ == "__main__":
    main()
