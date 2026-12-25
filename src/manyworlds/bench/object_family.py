"""Edit family 6 "object" (the manipulated object itself), docs/object_family_spec.md.

mild = recolor, moderate = new surface material (both deterministic: the target is the first entry of a
candidate table that differs from the source object), strong = category swap proposed by the semantic VLM
planner (``POST /v1/plan`` with ``mode="object_swap"``) and accepted only after ``recheck_swap``.
Templates carry ``{OLD_OBJECT}`` / ``{NEW_OBJECT}`` / ``{COLOR}`` / ``{MATERIAL}`` placeholders;
``fill_request`` returns the per-source EditRequest that is actually sent to the generator.
"""

from __future__ import annotations

import colorsys
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from manyworlds.bench.schema import EditRequest, SourceRecord

FAMILY = "object"
SWAP_MODE = "object_swap"

# (name, hue in degrees); the first entry at least COLOR_MIN_HUE_DIST away from the source hue is used,
# the first entry for achromatic sources (saturation < COLOR_MIN_SAT or value < COLOR_MIN_VAL)
COLOR_CANDIDATES = (("cobalt blue", 220.0), ("bright red", 0.0), ("lemon yellow", 55.0), ("emerald green", 140.0))
COLOR_MIN_HUE_DIST = 60.0
COLOR_MIN_SAT = 0.25
COLOR_MIN_VAL = 0.2

# name -> (description in the edit text, fidelity phrase, source-name keywords that rule the entry out)
MATERIAL_CANDIDATES = {
    "brushed stainless steel": (
        "brushed stainless steel, with fine linear brushing and soft metallic reflections",
        "brushed metal",
        ("metal", "steel", "iron", "silver", "chrome", "aluminum", "aluminium", "tin", "can", "pot", "pan", "kettle", "spoon", "fork",
         "ladle", "spatula", "whisk", "knob", "fridge", "refrigerator", "microwave", "oven", "toaster",
         "dishwasher", "stove", "faucet", "coffee", "button")),
    "light oak wood": (
        "light oak wood, with visible natural wood grain and a satin finish",
        "wood",
        ("wood", "wooden", "oak", "bamboo", "cutting board", "cabinet", "drawer", "chopstick")),
    "glossy white porcelain": (
        "glossy white glazed porcelain, smooth with bright specular highlights",
        "glazed porcelain or ceramic",
        ("porcelain", "ceramic", "mug", "cup", "plate", "bowl", "saucer", "vase", "teapot")),
}

SIZE_RATIO_RANGE = (0.8, 1.25)
GRASP_TYPES = ("top_pinch", "side_wrap", "rim", "handle", "other")
BLACKLIST = ("knife", "knives", "scissor", "blade", "razor", "glass shard", "lighter", "match", "candle", "gun",
             "weapon", "sword", "axe", "saw", "needle", "syringe", "bleach", "chemical", "acid", "gasoline",
             "fire", "flame", "firework", "grenade", "soup", "liquid", "rice", "sand", "flour", "sugar", "cereal")

SWAP_SYSTEM_PROMPT = """You see frames from a robot manipulation video. Propose ONE different everyday object that \
could replace the manipulated object in the same video WITHOUT changing the robot motion. Hard constraints:
1. Similar overall size: each visible dimension within +-20% of the original.
2. Same grasp affordance and contact geometry: the gripper closes on the same part with the
   same opening; the grasped part has a similar width and shape (e.g. cylindrical body ->
   cylindrical body; thin rim -> thin rim).
3. Same physical type: rigid stays rigid; articulated stays articulated. If the manipulated thing is an
   articulated part (door, drawer, lid, knob, button, handle), the replacement must be a part with the same
   joint type, the same hinge/slide axis and the same size that is visibly a different kind of part (e.g. a
   solid wooden cabinet door -> a framed glass-panel cabinet door; a round knob -> a lever-shaped knob); answer
   "none" if no such part exists. No deformable, liquid or granular objects.
4. Physically plausible in this scene and for this task (a kitchen item on a kitchen
   counter); similar or lower mass; no change to where it rests.
5. Not a safety hazard: no knives, blades, weapons, flames, chemicals, glass with sharp
   edges, or food that would spill.
6. Visually clearly a different category from the original (not just a recolor).
If no object satisfies all constraints, set new_object to "none".
Also report how the robot grasps / contacts the ORIGINAL object in these frames (old_grasp_type).
Return JSON only:
{"old_object": str, "new_object": str, "rationale": str,
 "size_ratio_est": float, "grasp_type": "top_pinch|side_wrap|rim|handle|other",
 "old_grasp_type": "top_pinch|side_wrap|rim|handle|other"}"""

# RoboCasa tasks whose manipulated thing is a fixture part (pick-and-place tasks read the object category
# from ep_meta.json instead)
SIM_PART_NAMES = {
    "AdjustToasterOvenTemperature": "toaster oven temperature knob",
    "CloseFridge": "fridge door",
    "OpenFridge": "fridge door",
    "OpenCabinet": "cabinet door",
    "CloseCabinet": "cabinet door",
    "OpenDrawer": "drawer",
    "CloseDrawer": "drawer",
    "OpenMicrowave": "microwave door",
    "CloseMicrowave": "microwave door",
    "StartCoffeeMachine": "coffee machine start button",
    "TurnOnMicrowave": "microwave start button",
    "TurnOnStove": "stove knob",
}


# ----------------------------------------------------------------------------- object names

def sim_object_name(source: SourceRecord) -> str | None:
    """RoboCasa: task fixture part, or the ``obj`` category of the episode's ep_meta.json."""
    if source.task in SIM_PART_NAMES:
        return SIM_PART_NAMES[source.task]
    states = (source.extra or {}).get("states_file")
    if not states:
        return None
    meta = Path(states).parent / "ep_meta.json"
    if not meta.exists():
        return None
    for o in json.loads(meta.read_text()).get("object_cfgs", []):
        if o.get("name") == "obj":
            cat = (o.get("info") or {}).get("cat")
            return cat.replace("_", " ") if cat else None
    return None


def robotwin_object_name(source: SourceRecord) -> str | None:
    """RoboTwin asset entity (``001_bottle`` -> ``bottle``); articulated part links are not nameable."""
    ent = (source.extra or {}).get("object_entity")
    if not ent or re.fullmatch(r"link_\d+", ent):
        return None
    return re.sub(r"^\d+_", "", ent).replace("_", " ")


def old_object_name(source: SourceRecord) -> str | None:
    if source.gt_kind == "exact":
        return sim_object_name(source) or robotwin_object_name(source)
    located = ((source.extra or {}).get("pseudo_gt") or {}).get("object_name")
    if located:
        return located
    from manyworlds.bench.pseudo_gt.common import object_name

    return object_name({"source_id": source.source_id, "task": source.task, "task_sentence": source.task_sentence,
                        "extra": source.extra})


# ----------------------------------------------------------------------------- mild / moderate targets

def object_color_hsv(frames: np.ndarray, masks: np.ndarray, max_frames: int = 16) -> tuple[float, float, float] | None:
    """Median RGB of the object pixels over up to ``max_frames`` evenly spaced present frames, as HSV
    (hue in degrees, saturation and value in [0, 1])."""
    present = np.nonzero(masks.reshape(len(masks), -1).any(1))[0]
    if not len(present):
        return None
    sel = present[np.linspace(0, len(present) - 1, min(max_frames, len(present))).astype(int)]
    px = np.concatenate([frames[t][masks[t]] for t in sel]).astype(np.float64) / 255.0
    r, g, b = np.median(px, 0)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return 360.0 * h, s, v


def pick_color(hsv: tuple[float, float, float] | None) -> str:
    if hsv is None or hsv[1] < COLOR_MIN_SAT or hsv[2] < COLOR_MIN_VAL:
        return COLOR_CANDIDATES[0][0]
    for name, hue in COLOR_CANDIDATES:
        d = abs(hsv[0] - hue) % 360.0
        if min(d, 360.0 - d) >= COLOR_MIN_HUE_DIST:
            return name
    return COLOR_CANDIDATES[0][0]


def _has_word(name: str, kw: str) -> bool:
    return re.search(rf"\b{re.escape(kw)}s?\b", name) is not None


def pick_material(old_object: str) -> str:
    name = old_object.lower()
    for mat, (_, _, kws) in MATERIAL_CANDIDATES.items():
        if not any(_has_word(name, k) for k in kws):
            return mat
    return next(iter(MATERIAL_CANDIDATES))


# ----------------------------------------------------------------------------- strong: planner + re-check

def swap_plan_body(source: SourceRecord, old_object: str, frame_paths: list[str]) -> dict:
    """``POST /v1/plan`` body (PlanRequest) for the category-swap planner; frames: pre-contact, mid-grasp."""
    roles = ("pre_contact_frame", "mid_grasp_frame")
    return {
        "mode": SWAP_MODE,
        "embodiment_id": source.embodiment,
        "task_text": source.task_sentence or source.task,
        "user_instruction": old_object,
        "references": [{"path": p, "role": r, "media_type": "image", "description": r, "metadata": {}}
                       for p, r in zip(frame_paths, roles)],
        "metadata": {"force_semantic_vlm": True, "source_id": source.source_id, "family": FAMILY},
    }


def swap_user_text(old_object: str, task_sentence: str) -> str:
    return f'The robot manipulates: "{old_object}". Task: "{task_sentence}".'


def _word_stem(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses", "zes", "oes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _stems(s: str) -> list[str]:
    return [_word_stem(w) for w in re.sub(r"[^a-z ]", " ", s.lower()).split()]


def _stem(s: str) -> str:
    w = _stems(s)
    return w[-1] if w else ""


def is_synonym(new: str, old: str, part: bool = False) -> bool:
    """Rigid objects: same head-noun stem, or one name contains the other ("cup" -> "coffee cup").
    Articulated / fine-contact parts keep the part noun by construction ("cabinet door" -> "glass-panel
    cabinet door"), so only an identical set of word stems counts as the same category."""
    if part:
        return set(_stems(new)) == set(_stems(old))
    n, o = " ".join(_stems(new)), " ".join(_stems(old))
    return _stem(new) == _stem(old) or bool(n and o and (n in o or o in n))


def recheck_swap(plan: dict, old_object: str, part: bool = False) -> tuple[str | None, list[str]]:
    """Deterministic gate after planning (spec section 2). Returns (new_object or None, reject reasons).
    part: the manipulated thing is an articulated / fine-contact fixture part (see is_synonym)."""
    why = []
    new = str(plan.get("new_object") or "").strip()
    low = new.lower()
    if not new or low in ("none", "null", "n/a"):
        return None, ["planner_none"]
    try:
        ratio = float(plan.get("size_ratio_est"))
    except (TypeError, ValueError):
        ratio = None
    if ratio is None or not (SIZE_RATIO_RANGE[0] <= ratio <= SIZE_RATIO_RANGE[1]):
        why.append(f"size_ratio_est={plan.get('size_ratio_est')}")
    if any(is_synonym(new, o, part) for o in {old_object, str(plan.get("old_object") or old_object)}):
        why.append("synonym_of_old")
    g, g0 = str(plan.get("grasp_type") or ""), str(plan.get("old_grasp_type") or "")
    if g not in GRASP_TYPES or g0 not in GRASP_TYPES or g != g0:
        why.append(f"grasp_type {g0}->{g}")
    hit = [k for k in BLACKLIST if _has_word(low, k)]
    if hit:
        why.append(f"blacklist:{','.join(hit)}")
    return (None, why) if why else (new, [])


# ----------------------------------------------------------------------------- requests

def fill_request(template: EditRequest, old_object: str, *, color: str | None = None, material: str | None = None,
                 new_object: str | None = None) -> EditRequest:
    """Per-source request with every placeholder filled (same request_id as the template)."""
    text, q = template.text, template.fidelity_question
    if "{NEW_OBJECT}" in text + q and not new_object:
        raise ValueError(f"{template.request_id} needs new_object")
    if template.strength == "mild":
        text = text.replace("cobalt blue", "{COLOR}")
        q = q.replace("cobalt blue", "{COLOR}")
    elif template.strength == "moderate":
        desc, phrase, _ = MATERIAL_CANDIDATES[material]
        text = text.replace("brushed stainless steel, with fine linear brushing and soft metallic reflections",
                            "{MATERIAL}")
        q = q.replace("brushed metal", "{MATERIAL_Q}")
        text, q = text.replace("{MATERIAL}", desc), q.replace("{MATERIAL_Q}", phrase)
    sub = {"{OLD_OBJECT}": old_object, "{NEW_OBJECT}": new_object or "", "{COLOR}": color or ""}
    for k, v in sub.items():
        text, q = text.replace(k, v), q.replace(k, v)
    if "{" in text or "{" in q:
        raise ValueError(f"unfilled placeholder in {template.request_id}: {text!r} / {q!r}")
    return replace(template, text=text, fidelity_question=q)


def load_templates(path: str | Path) -> dict[str, EditRequest]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            r.pop("needs_planner", None)
            out[r["request_id"]] = EditRequest(**r)
    return out
