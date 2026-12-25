#!/usr/bin/env python
"""Build a blinded human-audit page for scored runs, and score returned labels.

  build   stratified sample (backbone x route x automatic decision) -> index.html
          with anonymous item IDs; the ID->run key is written to key.json, which
          the page never loads.
  score   compare exported human labels with the automatic acceptance decisions.

Serve the directory over HTTP (e.g. python -m http.server) so the videos load.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from manyworlds.engine.vlm_judge import JUDGED_TAGS

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ManyWorlds 盲审</title>
<style>body{{font-family:sans-serif;margin:16px;max-width:1100px}} .item{{border:1px solid #ccc;padding:10px;margin:14px 0}}
video{{width:480px;height:480px;background:#000}} .row{{display:flex;gap:10px}} .done{{background:#eef8ee}}
label{{margin-right:10px}}</style></head><body>
<h2>机器人视频增广 盲审（{n} 条）</h2>
<p>左：原始视频；右：生成视频。判断右边能否作为<b>与左边同一动作</b>的训练数据：机器人、动作时序、相机、任务物体都应保持，只允许所要求的视觉变化。标注自动保存在本浏览器；完成后点最下方"导出"。</p>
<div id="items">{items}</div>
<button onclick="exportLabels()">导出标注 JSON</button> <span id="progress"></span>
<script>
const KEY='unirobo_audit_v1';
let labels=JSON.parse(localStorage.getItem(KEY)||'{{}}');
function save(id){{
  const el=document.getElementById(id);
  const v=el.querySelector('input[name=v_'+id+']:checked');
  const tags=[...el.querySelectorAll('input.tag:checked')].map(x=>x.value);
  labels[id]={{usable: v? v.value==='1' : null, tags: tags, note: el.querySelector('textarea').value}};
  localStorage.setItem(KEY, JSON.stringify(labels)); refresh();
}}
function refresh(){{
  let n=0; for(const id in labels){{ if(labels[id].usable!==null){{n++; document.getElementById(id)?.classList.add('done');}} }}
  document.getElementById('progress').textContent='已标 '+n+' / {n}';
}}
function restore(){{
  for(const id in labels){{ const el=document.getElementById(id); if(!el) continue; const l=labels[id];
    if(l.usable!==null) el.querySelector('input[name=v_'+id+'][value="'+(l.usable?1:0)+'"]').checked=true;
    for(const t of l.tags) {{ const c=el.querySelector('input.tag[value="'+t+'"]'); if(c) c.checked=true; }}
    el.querySelector('textarea').value=l.note||''; }}
  refresh();
}}
function exportLabels(){{
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(labels,null,1)],{{type:'application/json'}}));
  a.download='human_audit_labels.json'; a.click();
}}
restore();
</script></body></html>"""

ITEM = """<div class="item" id="{id}"><b>{id}</b> · 任务：{task} · 要求的变化：{target}
<div class="row"><video src="{src}" controls loop muted></video><video src="{gen}" controls loop muted></video></div>
<div><label><input type="radio" name="v_{id}" value="1" onchange="save('{id}')">可用</label>
<label><input type="radio" name="v_{id}" value="0" onchange="save('{id}')">不可用</label></div>
<div>{tags}</div><textarea rows="1" cols="80" placeholder="备注（可选）" onchange="save('{id}')"></textarea></div>"""


def link(target: Path, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        os.symlink(os.path.relpath(target.resolve(), path.parent.resolve()), path)
    return path.relative_to(path.parents[1]).as_posix()


def cmd_build(a) -> None:
    out = Path(a.out_dir)
    strata = defaultdict(list)
    for root in a.run_root:
        for sp in sorted(Path(root).rglob("scores.json")):
            s = json.loads(sp.read_text())
            if s.get("action_consistency") is None or s["route"] not in ("direct", "visual_action"):
                continue
            strata[(s["backbone"], s["route"], bool(s["accepted"]))].append(sp.parent)
    rng = random.Random(a.seed)
    picked = []
    per = max(1, a.n // max(1, len(strata)))
    for key in sorted(strata):
        runs = strata[key]
        picked += rng.sample(runs, min(per, len(runs)))
    rng.shuffle(picked)
    key, items = {}, []
    for k, run in enumerate(picked):
        job = json.loads((run / "job.json").read_text())
        s = json.loads((run / "scores.json").read_text())
        iid = f"A{k:03d}"
        src = link(Path(job["source_video"]), out / "media" / f"{iid}_src.mp4")
        gen = link(run / "generated.mp4", out / "media" / f"{iid}_gen.mp4")
        tags = " ".join(f'<label><input type="checkbox" class="tag" value="{t}" onchange="save(\'{iid}\')">{t}</label>'
                        for t in JUDGED_TAGS)
        items.append(ITEM.format(id=iid, task=html.escape(job["case_metadata"].get("lang", "")),
                                 target=html.escape(job["target_prompt"]), src=src, gen=gen, tags=tags))
        key[iid] = {"run": str(run), "backbone": s["backbone"], "route": s["route"], "auto_accepted": s["accepted"],
                    "auto_tags": s["failure_tags"], "acceptance_version": s.get("acceptance_version")}
    (out / "index.html").write_text(PAGE.format(n=len(items), items="\n".join(items)), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(json.dumps({"items": len(items), "strata": {str(k): len(v) for k, v in strata.items()}}))


def cmd_score(a) -> None:
    key = json.loads(Path(a.key).read_text())
    labels = json.loads(Path(a.labels).read_text())
    rows = [(key[i], l) for i, l in labels.items() if i in key and l.get("usable") is not None]
    tp = sum(1 for k, l in rows if k["auto_accepted"] and l["usable"])
    fp = sum(1 for k, l in rows if k["auto_accepted"] and not l["usable"])
    fn = sum(1 for k, l in rows if not k["auto_accepted"] and l["usable"])
    tn = sum(1 for k, l in rows if not k["auto_accepted"] and not l["usable"])
    n = len(rows)
    res = {
        "n_labeled": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "agreement": (tp + tn) / n if n else None,
        "false_accept_rate": fp / (tp + fp) if tp + fp else None,
        "false_reject_rate": fn / (fn + tn) if fn + tn else None,
        "human_usable_rate_by_route": {
            r: (sum(l["usable"] for k, l in rows if k["route"] == r) / max(1, sum(1 for k, _ in rows if k["route"] == r)))
            for r in ("direct", "visual_action")
        },
    }
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res))


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--run-root", action="append", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--n", type=int, default=100)
    b.add_argument("--seed", type=int, default=20260925)
    s = sub.add_parser("score")
    s.add_argument("--key", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"build": cmd_build, "score": cmd_score}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
