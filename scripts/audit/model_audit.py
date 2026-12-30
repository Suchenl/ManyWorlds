#!/usr/bin/env python3
"""Batch runner for the frozen model auditor (prompt: scripts/audit/model_audit_prompt_v3.md, the short token-budget
version of v2; v1 = first draft; v2 = long form, used only for the eye120 consistency pilot).

    # 1. batches of contact sheets (fixed shuffled order), one JSON per batch
    python scripts/audit/model_audit.py prepare --audit-dir outputs/tmp/model_audit400 [--batch-size 25]
    python scripts/audit/model_audit.py prepare --audit-dir outputs/tmp/model_audit/eye120 --eye120
    # 2a. Cursor subagents (no API key needed): print the self-contained instruction for one batch; the subagent reads
    #     every sheet with its image tool and writes <audit>/raw/<auditor>/<batch>.jsonl
    python scripts/audit/model_audit.py instruct --audit-dir ... --batch b000 --auditor opus55
    # 2b. or an API model through manyworlds.production.semantic_provider (needs its api_key_env)
    python scripts/audit/model_audit.py api --audit-dir ... --config configs/semantic_models/claude_sonnet5.json --auditor sonnet5
    # 3. merge + validate -> <audit>/labels_<auditor>.jsonl (+ .meta.json: prompt sha256, model ids, missing items)
    python scripts/audit/model_audit.py collect --audit-dir ... --auditor opus55 --model-id claude-opus-5-5-medium

Raw outputs are never edited: re-runs of a batch go to a new file name (<batch>.r2.jsonl); collect keeps the first
valid answer per item.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
# MODEL_AUDIT_PROMPT=<path> swaps the prompt (e.g. model_audit_prompt_v3_split.md = v3 + the two-part object question).
PROMPT = Path(os.environ.get("MODEL_AUDIT_PROMPT") or HERE / "model_audit_prompt_v3.md").resolve()
PER_TURN = 5
AGENT_BASE_TOKENS = 12000  # subagent system prompt + tool schemas (approximate)
ENUMS = {"robot": {"same", "different", "unsure"}, "camera": {"same", "different", "unsure"},
         "object": {"same", "different", "unsure", "na"}, "ghost": {"no", "yes", "unsure"},
         "edit": {"yes", "partial", "no"}, "usable": {"yes", "no", "unsure"}}
if PROMPT.name == "model_audit_prompt_v3_split.md":
    ENUMS |= {"obj_behaviour": {"same", "different", "unsure", "na"}, "obj_appearance": {"same", "changed", "unsure", "na"},
              "scene_other": {"no", "yes", "unsure"}}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def eye120_items(audit: Path) -> list[dict]:
    a = json.loads((REPO / "outputs/bench/cache/w1/pilot/report/eye_audit_2026-10-01.json").read_text())
    out = []
    for i, (r, m, u) in enumerate(a["items"]):
        g = json.loads((REPO / "outputs/bench/generations" / r / "w1root/generations" / m / u / "generation.json").read_text())
        p = g.get("prompt") or ""
        edit = re.search(r"The requested visual variation is: (.*?)(?: The result must look like| Keep the robot|\n)", p)
        task = re.search(r"performing this task: (.*)", p)
        out.append({"item": f"e{i:03d}", "edit": edit.group(1).strip() if edit else "",
                    "task": task.group(1).strip().rstrip(".") if task else ""})
    return out


def jpeg_size(p: Path) -> tuple[int, int]:
    b, i = p.read_bytes(), 2
    while i < len(b):
        m, n = b[i + 1], int.from_bytes(b[i + 2:i + 4], "big")
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(b[i + 7:i + 9], "big"), int.from_bytes(b[i + 5:i + 7], "big")
        i += 2 + n
    raise ValueError(p)


def image_tokens(w: int, h: int) -> dict:
    """Approximate input tokens for one sheet: Claude (long side <= 1568, ~w*h/750, capped ~1600) and OpenAI high-detail
    tiles (fit 2048, short side 768, 170 per 512 tile + 85)."""
    s = min(1.0, 1568 / max(w, h))
    claude = min(1600, round(w * s * h * s / 750))
    s = min(1.0, 2048 / max(w, h))
    w2, h2 = w * s, h * s
    s = min(1.0, 768 / min(w2, h2))
    w2, h2 = w2 * s, h2 * s
    gpt = 85 + 170 * -(-int(w2) // 512) * -(-int(h2) // 512)
    return {"claude": claude, "openai": gpt}


def batch_tokens(sizes: list, text_tokens: int) -> dict:
    """Context processed by one subagent that reads PER_TURN sheets per turn (cumulative over turns; most of it is
    prompt-cache reads) and the fresh (non-repeated) part."""
    out = {}
    for fam in ("claude", "openai"):
        imgs = [image_tokens(w, h)[fam] for w, h in sizes]
        base = AGENT_BASE_TOKENS + text_tokens
        turns, ctx, cum = [base], base, base
        for k in range(0, len(imgs), PER_TURN):
            cum += ctx
            ctx += sum(imgs[k:k + PER_TURN])
        cum += ctx
        out[fam] = {"images": sum(imgs), "fresh_input": base + sum(imgs), "processed_input": cum,
                    "output": 60 * len(imgs)}
    return out


def prepare(a) -> None:
    audit = Path(a.audit_dir).absolute()
    if a.eye120:
        items = eye120_items(audit)
    else:
        items = [{"item": s["item"], "edit": s.get("edit") or "", "task": s["src"].get("task_sentence") or ""}
                 for s in map(json.loads, open(audit / "sample.jsonl"))]
    meta = json.loads((audit / "sheets_meta.json").read_text())
    items = [dict(x, sheet=str(audit / "sheets" / f"{x['item']}.jpg")) for x in items if "error" not in meta.get(x["item"], {"error": 1})]
    random.Random(a.seed).shuffle(items)
    bdir = audit / "batches"
    bdir.mkdir(exist_ok=True)
    names, tok = [], {}
    for k in range(0, len(items), a.batch_size):
        name = f"b{k // a.batch_size:03d}"
        chunk = items[k:k + a.batch_size]
        (bdir / f"{name}.json").write_text(json.dumps(chunk, indent=0, ensure_ascii=False))
        names.append(name)
        text = len(PROMPT.read_text()) // 4 + len(instruction(audit, name, "x", chunk)) // 4
        tok[name] = batch_tokens([jpeg_size(Path(x["sheet"])) for x in chunk], text)
    total = {f: {k: sum(v[f][k] for v in tok.values()) for k in ("images", "fresh_input", "processed_input", "output")}
             for f in ("claude", "openai")}
    (bdir / "index.json").write_text(json.dumps({"prompt": str(PROMPT), "prompt_sha256": sha(PROMPT), "seed": a.seed,
                                                 "batch_size": a.batch_size, "per_turn": PER_TURN, "items": len(items),
                                                 "batches": names, "token_estimate_total": total,
                                                 "token_estimate": tok}, indent=1))
    print(f"{len(items)} items -> {len(names)} batches in {bdir}")
    print(json.dumps({"token_estimate_total": total}))


def instruction(audit: Path, batch: str, auditor: str, items: list | None = None) -> str:
    out = audit / "raw" / auditor / f"{batch}.jsonl"
    items = items if items is not None else json.loads((audit / "batches" / f"{batch}.json").read_text())
    lines = "\n".join(f"- item {x['item']} | sheet: {x['sheet']} | task: {x['task']} | requested edit: {x['edit']}" for x in items)
    return f"""You are the frozen model auditor for a robot-video dataset audit. Work alone; do not edit any repository file
other than the single output file named below, and do not run shell commands that modify anything.

1. Read the auditor instructions in {PROMPT} (sha256 {sha(PROMPT)[:12]}) and follow them exactly.
2. Go through the {len(items)} items below in groups of {PER_TURN}: open the {PER_TURN} contact-sheet JPEGs of a group in ONE turn
   (parallel file reads), look at each (all 8 S/G pairs and the robot-crop strip), and produce the JSON line the
   instructions ask for. Judge each item independently; do not open any other file about these items. Keep your
   reasoning short; no commentary between groups.
3. After each group, rewrite {out} with your file-writing tool so it holds all JSON lines so far (one per item, in
   the order below); you may do that write in the same turn as the next group's reads.
4. Reply with only: the number of lines written and the counts of usable yes/no/unsure.

Items:
{lines}
"""


def instruct(a) -> None:
    audit = Path(a.audit_dir).absolute()
    (audit / "raw" / a.auditor).mkdir(parents=True, exist_ok=True)
    print(instruction(audit, a.batch, a.auditor))


def parse_line(line: str) -> dict | None:
    m = re.search(r"\{.*\}", line)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict) or "item" not in d:
        return None
    bad = [k for k, v in ENUMS.items() if d.get(k) not in v]
    d["_invalid"] = bad
    return d


def api(a) -> None:
    from manyworlds.production.semantic_provider import SemanticProviderConfig, complete_multimodal
    cfg = SemanticProviderConfig.from_json(a.config)
    audit = Path(a.audit_dir).resolve()
    rdir = audit / "raw" / a.auditor
    rdir.mkdir(parents=True, exist_ok=True)
    system = PROMPT.read_text()
    for b in json.loads((audit / "batches/index.json").read_text())["batches"]:
        dst = rdir / f"{b}.jsonl"
        done = {d["item"] for d in map(parse_line, dst.read_text().splitlines()) if d} if dst.exists() else set()
        for x in json.loads((audit / "batches" / f"{b}.json").read_text()):
            if x["item"] in done:
                continue
            img = base64.b64encode(Path(x["sheet"]).read_bytes()).decode()
            content = [{"type": "text", "text": f"item {x['item']}\ntask: {x['task']}\nrequested edit: {x['edit']}"},
                       {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}}]
            for attempt in range(3):
                try:
                    text, raw = complete_multimodal(cfg, system=system, content=content)
                    break
                except Exception as e:  # noqa: BLE001
                    text, raw = "", {"error": str(e)}
                    time.sleep(5 * (attempt + 1))
            with open(dst, "a") as fh:
                fh.write((text.strip().splitlines() or ['{"item": "%s", "error": "empty"}' % x["item"]])[-1] + "\n")
            with open(rdir / f"{b}.raw.jsonl", "a") as fh:
                fh.write(json.dumps({"item": x["item"], "model": cfg.model, "text": text, "raw": raw}) + "\n")
        print(b, "done", flush=True)


def collect(a) -> None:
    audit = Path(a.audit_dir).resolve()
    idx = json.loads((audit / "batches/index.json").read_text())
    want = {x["item"] for b in idx["batches"] for x in json.loads((audit / "batches" / f"{b}.json").read_text())}
    got, invalid, files = {}, [], sorted((audit / "raw" / a.auditor).glob("b*.jsonl"))
    for f in files:
        if f.name.endswith(".raw.jsonl"):
            continue
        for line in f.read_text().splitlines():
            d = parse_line(line)
            if d is None or d["item"] not in want:
                continue
            if d["_invalid"]:
                invalid.append(d)
                continue
            got.setdefault(d["item"], {**{k: v for k, v in d.items() if k != "_invalid"}, "_file": f.name})
    dst = audit / f"labels_{a.auditor}.jsonl"
    dst.write_text("".join(json.dumps(got[i]) + "\n" for i in sorted(got)))
    missing = sorted(want - set(got))
    meta = {"auditor": a.auditor, "model_id": a.model_id, "prompt": idx["prompt"], "prompt_sha256": idx["prompt_sha256"],
            "prompt_sha256_now": sha(PROMPT), "items": len(want), "labelled": len(got), "invalid": len(invalid),
            "missing": missing, "raw_files": [f.name for f in files], "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    dst.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    if meta["prompt_sha256"] != meta["prompt_sha256_now"]:
        print("WARNING: the prompt changed after the batches were prepared", file=sys.stderr)
    print(json.dumps({k: (v if k != "missing" else len(v)) for k, v in meta.items() if k != "raw_files"}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--eye120", action="store_true")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261011)
    p = sp.add_parser("instruct")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--auditor", required=True)
    p = sp.add_parser("api")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--auditor", required=True)
    p = sp.add_parser("collect")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--auditor", required=True)
    p.add_argument("--model-id", default=None)
    a = ap.parse_args()
    {"prepare": prepare, "instruct": instruct, "api": api, "collect": collect}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
