"""Object phrases for the pseudo-GT locator on dataset sources (no VLM).

Priority: the bench hand-written table (``configs/bench/pseudo_gt_objects.json``: by task sentence, then by
source-id prefix) > a rule-based noun phrase from the task sentence (object of the first manipulation
verb, articles and trailing location phrases removed). Written to ``outputs/dataset/pseudo_gt_phrases.json``
(``PSEUDO_GT_PHRASES``) keyed by source id.
"""

from __future__ import annotations

import json
import re

from manyworlds.bench.pseudo_gt.common import OBJECTS_CFG

VERBS = ("pick up", "pick", "put", "place", "move", "take", "grab", "grasp", "lift", "stack", "insert", "hang", "push",
         "pull", "open", "close", "press", "turn on", "turn off", "turn", "rotate", "flip", "fold", "unfold", "pour",
         "wipe", "sweep", "scoop", "plug", "unplug", "remove", "throw", "drop", "slide", "knock", "set", "arrange",
         "sort", "store", "transfer", "hand over", "handover", "carry", "fetch", "get", "cover", "uncover", "stir",
         "shake", "beat", "hammer", "click", "stamp", "adjust", "unscrew", "screw", "water", "clean", "organize",
         "tidy up", "tidy", "pack", "unpack", "load", "unload", "hold", "use", "switch", "dispose of", "fill")
STOP = re.compile(r"\b(on|onto|in|into|inside|to|from|at|with|and|then|off|out|over|under|towards?|next|near|"
                  r"behind|beside|up|down|using|by|so|until|while|after|before|for|as)\b")
ART = re.compile(r"^(the|a|an|some|all|two|three|both|each|one|its|their|this|that)\s+")
GENERIC = {"it", "them", "object", "objects", "item", "items", "thing", "things", "", "robot", "arm"}
ARTIC = ("drawer", "door", "cabinet", "microwave", "fridge", "oven", "lid", "laptop", "box", "curtain", "dishwasher")


LEMMA = {"picked": "pick", "picking": "pick", "moved": "move", "moving": "move", "placed": "place", "placing": "place",
         "put": "put", "putting": "put", "took": "take", "taking": "take", "pushed": "push", "pushing": "push",
         "opened": "open", "opening": "open", "closed": "close", "closing": "close", "grabbed": "grab",
         "lifted": "lift", "turned": "turn", "flipped": "flip", "folded": "fold", "poured": "pour", "wiped": "wipe"}
EXTRA_VERBS = ("lower", "raise", "tear off", "tear", "hit", "drag", "scan", "make", "prepare", "replenish", "twist",
               "plug in", "pick out", "peel", "cut", "squeeze", "spread", "point", "touch", "unstack", "empty")
ADJ_TAIL = re.compile(r"\s+(flat|upright|down|away|back|over|clean|properly|together|one by one)$")


def _np(rest: str) -> str:
    rest = rest.split(",")[0].strip()
    rest = re.sub(r"^(up|out|down|off|on|in)\s+", "", rest)
    m = STOP.search(rest)
    np_ = rest[:m.start()].strip() if m else rest
    np_ = re.sub(r"\bof\b.*$", "", np_).strip()
    for _ in range(3):
        np_ = ART.sub("", np_).strip()
    np_ = ADJ_TAIL.sub("", " ".join(np_.split()[:4])).strip()
    return np_


def rule_phrase(text: str) -> str | None:
    t = re.sub(r"[_]", " ", (text or "").lower())
    t = re.sub(r"\d{6,}", " ", t)
    t = re.sub(r"[^a-z0-9 ,\-']", " ", t).strip()
    t = " ".join(LEMMA.get(w, w) for w in t.split())
    if not t or re.fullmatch(r"task \d+", t):
        return None
    hits = []
    for v in VERBS + EXTRA_VERBS:
        for m in re.finditer(rf"\b{re.escape(v)}\b", t):
            hits.append((m.start(), -len(v), m.end()))
    hits.sort()
    cands = [_np(t[e:]) for _, _, e in hits] or [_np(t)]
    for np_ in cands:
        if np_ not in GENERIC and len(np_) >= 3 and not np_.endswith("hand") and np_ not in ("something", "anything"):
            return np_
    for k in ARTIC:
        if k in t:
            return k
    return None


def hand_phrase(cfg: dict, sid: str, task: str) -> str | None:
    if task in cfg["by_task"]:
        return cfg["by_task"][task]
    for pre, name in cfg["by_source"].items():
        if sid.startswith(pre):
            return name
    return None


def build(rows: list[dict]) -> dict[str, dict]:
    cfg = json.loads(OBJECTS_CFG.read_text())
    out = {}
    for r in rows:
        task = (r.get("task_sentence") or r.get("task") or "").strip()
        h = hand_phrase(cfg, r["source_id"], task)
        p = h or rule_phrase(task) or rule_phrase(str(r.get("task", "")).replace("_", " "))
        out[r["source_id"]] = {"phrase": p, "from": "bench_hand_table" if h else ("rule" if p else "none"), "task": task}
    return out
