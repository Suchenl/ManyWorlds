"""Ask the Qwen3.8-27B judge endpoint for a concrete object phrase (task text + first frame) for sources whose
object keys are still pending, e.g. "item" -> "blue plastic cup". HTTP client only; the model runs remotely."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..metrics.vlm_judge import encode_jpeg
from .common import OUT, object_name, original_source, read_video, write_json

OBJECT_KEYS = {"object_mask", "object_centroid", "contact", "object_at_rest"}
PROMPT = (
    "This is the first frame of a robot manipulation video. The task instruction is: \"{task}\". "
    "The current description of the manipulated object is \"{old}\", which an open-vocabulary detector could not "
    "find reliably. Give a short, concrete, visually distinctive noun phrase (2-5 words: color, material, shape, "
    "object type) for the single object the robot manipulates, as it appears in this image. Name only that object, "
    "not the robot, the table or a container it is placed into. If it is not visible, still name it concretely "
    "from the task. Reply with JSON only: {{\"phrase\": \"...\", \"visible\": true or false}}"
)


def refine_targets() -> list[str]:
    """Built sources whose object is missing / rejected or whose object-derived keys are still pending."""
    out = []
    for p in sorted(OUT.glob("*/pseudo_gt.json")):
        d = json.loads(p.read_text())
        if OBJECT_KEYS & set(d.get("pending_after", [])) or d.get("object", {}).get("ok") is False:
            out.append(d["source_id"])
    return out


def flat(res: dict) -> dict[str, str]:
    """source id -> phrase, for PSEUDO_GT_PHRASES."""
    return {k: v["phrase"] for k, v in res.items() if v.get("phrase")}


def ask(sid: str, session, base_url: str, model: str) -> dict:
    s = original_source(sid)
    task = (s.get("task_sentence") or s.get("task") or "").strip()
    old = object_name(s) or "unknown"
    frame = read_video(s["video_path"], max_frames=1)[0]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": encode_jpeg(frame, max_side=768)}},
            {"type": "text", "text": PROMPT.format(task=task, old=old)}]}],
        "temperature": 0.0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
    }
    r = session.post(f"{base_url}/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    phrase = str(j.get("phrase", "")).strip().strip(".").lower()
    return {"phrase": phrase or None, "visible": j.get("visible"), "old": old, "task": task, "raw": raw}


RANK = {"robot_fail": 0, "partial": 1, "good": 2}
ARTIFACTS = ("locate.json", "pseudo.npz", "gt.npz", "pseudo_gt.json")


def better(new: dict, old: dict) -> bool:
    """Adopt only strict improvements: higher quality, or same quality with fewer pending keys. robot_fail sources
    stay as they are (a phrase change must not be what rescues a robot mask)."""
    if old.get("quality") == "robot_fail":
        return False
    rn, ro = RANK.get(new.get("quality"), -1), RANK.get(old.get("quality"), -1)
    return rn > ro or (rn == ro and len(new.get("pending_after", [])) < len(old.get("pending_after", [])))


GENERIC = {"item", "items", "object", "objects", "part", "parts", "thing", "things", "apparatus", "stuff"}


def consistent(old: str | None, new: str | None) -> str | None:
    """Reason to reject a VLM phrase, else None. The phrase may refine the object but not switch it: the head noun
    must be shared with the old phrase unless the old one was generic; never invent an object for "unknown"."""
    if not new:
        return "no phrase"
    if not old or old.lower() == "unknown":
        return "no object named in task/config"
    ow, nw = set(re.findall(r"[a-z]+", old.lower())), re.findall(r"[a-z]+", new.lower())
    if ow & GENERIC or nw[-1] in ow or old.lower().split()[-1] in nw:
        return None
    return "head noun changed (different object)"


def adopt(staging: Path, raw: dict, cfg: Path, dry_run: bool = False) -> dict:
    """Copy improved staged builds into OUT/<id>/ (previous files kept in OUT/<id>/v2/) and record the adopted
    phrases in ``cfg`` so future rebuilds use them. ``raw`` is phrases_raw.json. Returns per-source before/after."""
    import shutil

    phrases = flat(raw)
    rows, adopted = {}, (json.loads(cfg.read_text()).get("by_source_id", {}) if cfg.exists() else {})
    for p in sorted(staging.glob("*/pseudo_gt.json")):
        sid = p.parent.name
        new, old = json.loads(p.read_text()), json.loads((OUT / sid / "pseudo_gt.json").read_text())
        bak = OUT / sid / "v2"
        if sid in adopted and (bak / "pseudo_gt.json").exists():
            old = json.loads((bak / "pseudo_gt.json").read_text())  # compare against the pre-adoption build
        reject = consistent(raw.get(sid, {}).get("old"), phrases.get(sid))
        ok = reject is None and better(new, old)
        rows[sid] = {"phrase": phrases.get(sid), "old_phrase": raw.get(sid, {}).get("old"),
                     "before": old["quality"], "after": new["quality"], "adopted": ok, "reject_reason": reject,
                     "pending_before": old.get("pending_after", []), "pending_after": new.get("pending_after", [])}
        if dry_run:
            continue
        if not ok:
            if sid in adopted:  # undo an earlier adoption
                for f in ARTIFACTS:
                    if (bak / f).exists():
                        shutil.copy2(bak / f, OUT / sid / f)
                del adopted[sid]
            continue
        bak.mkdir(exist_ok=True)
        for f in ARTIFACTS:
            if (OUT / sid / f).exists() and not (bak / f).exists():
                shutil.copy2(OUT / sid / f, bak / f)
            shutil.copy2(p.parent / f, OUT / sid / f)
        adopted[sid] = {"phrase": phrases.get(sid), "old_phrase": rows[sid]["old_phrase"],
                        "source": "Qwen3.8-27B (task text + first frame), 2026-09-29"}
    if not dry_run:
        write_json({"_doc": "VLM-refined object phrases, adopted only where the rebuild improved quality/pending "
                            "(see docs/bench_pseudo_gt.md)", "by_source_id": adopted}, cfg)
    return rows


def run(ids: list[str], out: Path) -> dict:
    import requests

    base_url = os.environ["UBENCH_VLM_URL"].rstrip("/")
    model = os.environ.get("UBENCH_VLM_MODEL", "ubench-judge")
    session = requests.Session()
    session.trust_env = False
    res = json.loads(out.read_text()) if out.exists() else {}
    for sid in ids:
        if sid in res:
            continue
        try:
            res[sid] = ask(sid, session, base_url, model)
        except Exception as e:  # noqa: BLE001
            res[sid] = {"phrase": None, "error": f"{type(e).__name__}: {e}"}
        print(f"[phrase] {sid}: {res[sid].get('old')!r} -> {res[sid].get('phrase')!r}", flush=True)
        write_json(res, out)
    return res
