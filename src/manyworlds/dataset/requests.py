"""Edit requests for dataset production (docs/request_planning.md).

Two sources of per-unit requests, recorded as ``request_source``:
  library  fixed entries of configs/dataset/request_library.jsonl (default path); the object family uses the
           deterministic per-source fill of bench/object_family.py (mild / moderate)
  vlm      the semantic planner (``POST /v1/plan``): ``mode="scene_adapt"`` fits a library entry to the source's
           first frame (families 1-5), ``mode="object_swap"`` proposes the object/strong category swap
Every VLM output passes the deterministic ``recheck_adapt`` / ``recheck_swap``; a scene_adapt output that fails
falls back to its library entry, a rejected object swap marks the unit ``skip``.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from types import SimpleNamespace

from manyworlds.bench.models.base import hidden_arm, robot_text
from manyworlds.bench.object_family import _stems
from manyworlds.bench.paths import REPO
from manyworlds.bench.requests import REALISM_CLAUSE
from manyworlds.bench.schema import EditRequest

LIBRARY_PATH = REPO / "configs" / "dataset" / "request_library.jsonl"
OBJECT_TEMPLATES_PATH = REPO / "outputs" / "bench" / "requests_object_draft.jsonl"
SCENE_ADAPT_MODE = "scene_adapt"
SCENE_ADAPT_PROMPT_VERSION = "v3"  # part of the planner cache key: bump whenever SCENE_ADAPT_SYSTEM_PROMPT changes

LIBRARY_FAMILIES = ("scene", "lighting", "material", "clutter", "robot_appearance")
FAMILIES = LIBRARY_FAMILIES + ("object",)
VARIANTS = ("mild", "moderate", "strong")  # ids only: the three variants of a family are not an intensity order

VARIANT_DEFS = {
    ("scene", "mild"): "change only the walls / vertical backdrop behind the work area (paint, wallpaper, tiles)",
    ("scene", "moderate"): "turn the surroundings into a different room type; the work surface keeps position and shape",
    ("scene", "strong"): "move the whole setup into a different overall environment; the work surface keeps position and shape",
    ("lighting", "mild"): "a soft change of light color temperature / tint, overall brightness almost unchanged",
    ("lighting", "moderate"): "strong directional light with sharp shadows",
    ("lighting", "strong"): "a dark night-time scene lit by a single light source; robot and handled objects stay visible",
    ("material", "mild"): "change the material of one single surface: the work surface (countertop or table top)",
    ("material", "moderate"): "change the material of several surfaces (work surface plus cabinet fronts / table sides / floor)",
    ("material", "strong"): "re-texture every static surface; objects the robot handles keep their look",
    ("clutter", "mild"): "add exactly one small still item far from the robot, the manipulated object and its path",
    ("clutter", "moderate"): "add three still everyday items at the far edges of the work surface",
    ("clutter", "strong"): "add many still everyday items around the task; the task area itself stays clear",
    ("robot_appearance", "mild"): "change the robot's shell color (one solid color)",
    ("robot_appearance", "moderate"): "give the robot a paint scheme / livery (stripes, pattern, multi-tone)",
    ("robot_appearance", "strong"): "make the robot look made of a different material",
    ("object", "mild"): "recolor the manipulated object",
    ("object", "moderate"): "change the surface material of the manipulated object",
    ("object", "strong"): "replace the manipulated object by a different category of similar size and grasp",
}

SPEC_LEN = (40, 420)
QUESTION_LEN = (15, 200)
QUESTION_START = ("Is ", "Are ", "Does ", "Do ", "Has ", "Have ")


def _rx(*pats: str) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in pats]


# camera / motion / extra-agent / overlay requests are never allowed (spec text and question; the shared
# REALISM_CLAUSE itself mentions the camera and is checked separately)
FORBIDDEN = _rx(
    r"\bcamera", r"\bzoom", r"\bviewpoint", r"\bpoint of view", r"\bclose-?up\b", r"\bwide[- ]shot", r"\bpanning\b",
    r"\bpan (left|right|across|over|to)\b", r"\btilt(s|ed|ing)? (the|up|down)\b", r"\bperspective\b", r"\bframing\b",
    r"\bfield of view", r"\bmov(e|es|ed|ing) the (robot|arm|gripper)", r"\brobot (now )?moves\b",
    r"\b(change|alter|modify|adjust)\w* (the )?(robot'?s? |arm'?s? )?(motion|movement|trajectory|path|speed|timing)",
    r"\btrajector", r"\bslow[- ]motion", r"\b(speed|sped) up\b", r"\bfast[- ]forward", r"\brevers(e|ed|ing)\b",
    r"\b(extra|second|another|toy|additional|other) (robot|arm)s?\b", r"\bhumans?\b", r"\bperson\b", r"\bpeople\b",
    r"\bwatermark", r"\bsubtitle", r"\bcaption", r"\btext overlay", r"\bcartoon", r"\banime\b", r"\bcgi\b",
    r"\bsimulat", r"\brender(ed|ing)?\b", r"\b(remove|delete|erase|hide)s? the (robot|gripper|arm)",
)
# edits of the manipulated object (allowed only in the object family)
OBJECT_EDIT = _rx(
    r"\b(recolou?r|repaint|paint|replace|swap|change|resize|reshape|remove|hide|move|enlarge|shrink|turn)\w*\s+"
    r"(the\s+)?(manipulated|grasped|handled|held|target)\s+(object|item)",
    r"\bobject (that )?(the robot|it) (handles|holds|grasps|manipulates) (becomes|turns|is now|is made|looks)",
    r"\b(manipulated|grasped|handled|held) (object|item) (becomes|turns|is now|is made|is replaced|changes|looks)",
)
HAZARDS = _rx(r"\bkni(fe|ves)\b", r"\bblades?\b", r"\bscissors?\b", r"\bflames?\b", r"\bfire\b", r"\bcandles?\b",
              r"\blighters?\b", r"\bguns?\b", r"\bweapons?\b", r"\bsyringes?\b", r"\bliquid\b", r"\bspill")
ROBOT_SHAPE = _rx(
    r"\b(longer|shorter|thicker|thinner|bigger|larger|smaller|bulkier|slimmer|taller|wider|narrower)\b",
    r"\b(extra|additional|more|fewer) (joints?|links?|fingers?|arms?)\b", r"\bspikes?\b", r"\bwings?\b",
    r"\barmou?r\b", r"\btentacles?\b", r"\bhumanoid\b", r"\b(replace|swap|change)\w* (the )?(gripper|hand|end[- ]effector)\b",
    r"\bdifferent (gripper|hand|shape|size)\b", r"\b(reshape|resize|morph|deform)", r"\btransparent\b",
    r"\binvisible\b", r"\bsee-through\b", r"\bglass\b",
)

# robot target colors that existing embodiments already have (Panda / UR5 / Piper / ARX / ALOHA ...): the
# fidelity question would be true on the source video too (bench/requests.py)
ROBOT_SOURCE_COLOR = re.compile(
    r"\b(to|in|made of|of|painted|arms?|look like|looks? like|is|are)\s+(an?\s+)?"
    r"((matte|glossy|brushed|polished|dark|light|pale|deep|charcoal|satin)\s+)*"
    r"(white|black|silver|gr[ae]y|charcoal|chrome|light blue|sky blue|aluminium|aluminum|steel|titanium)\b", re.I)

FAMILY_REQUIRED: dict[str, list[list[re.Pattern]]] = {
    "scene": [_rx(r"\bwalls?\b", r"\bbackdrop", r"\bbackground", r"\bsurroundings", r"\broom\b", r"\bsetting\b",
                  r"\benvironment", r"\bbehind\b", r"\bwhole setup")],
    "lighting": [_rx(r"\blight", r"\blit\b", r"\blamp", r"\bsun", r"\bshadow", r"\bglow", r"\btint", r"\btone\b")],
    "material": [_rx(r"\bsurfaces?\b", r"\bcountertop", r"\btable top", r"\bfloor", r"\bcabinet", r"\bwalls?\b")],
    "clutter": [_rx(r"\badd", r"\bplace", r"\bput\b", r"\bfill"),
                _rx(r"\bnever touch", r"\bnot touch", r"\bnone of them touch", r"\baway from", r"\bfar from",
                    r"\bclear of", r"\bwithout touching", r"\bdoes not touch", r"\bdo not touch")],
    "robot_appearance": [_rx(r"\brobot"), _rx(r"\bshape")],
}
FAMILY_FORBIDDEN: dict[str, list[re.Pattern]] = {
    "lighting": _rx(r"\b(repaint|wallpaper|re-?texture|tiles?)\b", r"\badd(s|ing)? (a|an|one|three|many|some)\b"),
    "material": _rx(r"\badd(s|ing)? (a|an|one|three|many|some)\b"),
    "clutter": _rx(r"\b(repaint|wallpaper|re-?texture)\b"),
    "robot_appearance": _rx(r"\b(walls?|background|backdrop|floor|work surface|countertop|lighting|lamp)\b"),
}
VARIANT_REQUIRED: dict[tuple[str, str], list[list[re.Pattern]]] = {
    ("scene", "mild"): [_rx(r"\bwalls?\b", r"\bbackdrop")],
    ("scene", "moderate"): [_rx(r"\bsurroundings", r"\broom\b", r"\bshop\b", r"\bstudio", r"\boffice", r"\bkitchen",
                                r"\blibrary", r"\bclassroom", r"\bgarage", r"\bbakery")],
    ("scene", "strong"): [_rx(r"\bwhole\b", r"\bentire", r"\boutdoor", r"\benvironment")],
    ("lighting", "mild"): [_rx(r"\btint", r"\btone\b", r"\bwarmer", r"\bcooler", r"\bcolou?r cast", r"\bglow",
                               r"\bsofter", r"\bcolou?r temperature")],
    ("lighting", "moderate"): [_rx(r"\bshadow", r"\bbeam", r"\bspotlight")],
    ("lighting", "strong"): [_rx(r"\bnight", r"\bdark", r"\bdim\b"), _rx(r"\bsingle\b", r"\bonly\b", r"\bone\b")],
    ("material", "mild"): [_rx(r"\bwork surface", r"\bcountertop", r"\btable top")],
    ("material", "strong"): [_rx(r"\bevery\b", r"\ball\b"),
                             _rx(r"\bkeep(s)? their (look|appearance)", r"\bunchanged", r"\bkeep(s)? their")],
    ("clutter", "mild"): [_rx(r"\bone\b", r"\ba single\b")],
    ("clutter", "moderate"): [_rx(r"\bthree\b")],
    ("clutter", "strong"): [_rx(r"\bmany\b", r"\bcrowded", r"\bbusy\b", r"\bcluttered")],
    ("robot_appearance", "mild"): [_rx(r"\bcolou?r")],
    ("robot_appearance", "moderate"): [_rx(r"\bpaint", r"\blivery", r"\bstripe", r"\bpattern", r"\btwo-tone",
                                           r"\bfinish", r"\bcamouflage", r"\bscheme", r"\bgradient")],
    ("robot_appearance", "strong"): [_rx(r"\blook", r"\bmade of", r"\bcarved", r"\bcast\b", r"\bwrapped")],
}
VARIANT_FORBIDDEN: dict[tuple[str, str], list[re.Pattern]] = {
    ("material", "mild"): _rx(r"\bcabinets?\b", r"\bfloor", r"\bwalls?\b", r"\btable sides"),
    ("clutter", "mild"): _rx(r"\bthree\b", r"\bmany\b", r"\bseveral\b"),
    ("clutter", "moderate"): _rx(r"\bmany\b"),
}
# for a two-armed robot whose second arm never enters the frame (bench/models/base.py hidden_arm), text naming
# both / two / several arms or grippers makes the generator draw the missing arm (a ghost arm); "the other arm"
# and "<hidden side> arm" are added per source in hidden_arm_mentions
MULTI_ARM = _rx(r"\bboth\b", r"\barms\b", r"\bgrippers\b", r"\btwo\b[\w\s'-]{0,15}\b(arms?|grippers?)\b",
                r"\beach (robot )?(arm|gripper)\b", r"\bother (arm|gripper)\b", r"\bdual[- ]arm", r"\bbimanual")
_SURFACES = _rx(r"\bwork surface|\bcountertop|\btable top", r"\bcabinet", r"\btable sides", r"\bfloor", r"\bwalls?\b",
                r"\bshel(f|ves)", r"\bbacksplash")

# words of an object name that do not identify it (colors, sizes, materials, generic nouns)
_OBJ_GENERIC = set(_stems(
    "the a an of and with on in small large big little tiny red blue green yellow white black orange purple pink "
    "brown grey gray silver gold dark light object item thing top bottom left right front back side piece part one "
    "two plastic metal wooden wood glass ceramic paper rubber"))
_FIXTURE_NOUNS = set(_stems(
    "cabinet drawer fridge refrigerator microwave oven toaster door stove sink dishwasher lid knob handle curtain "
    "faucet shelf window lamp"))


def spec_of(text: str) -> str:
    return text[: -len(REALISM_CLAUSE)] if text.endswith(REALISM_CLAUSE) else text


def object_terms(old_object: str | None) -> set[str]:
    """Head noun of the object name, plus any fixture noun in it ("cabinet door" -> {door, cabinet}); other
    modifiers ("starry night box") and prepositional tails ("item on the table") are not identifying."""
    name = re.split(r"\b(?:on|in|into|from|of|with|at|near|under|inside|onto|to)\b", (old_object or "").lower())[0]
    words = [w for w in _stems(name) if len(w) >= 3 and w not in _OBJ_GENERIC]
    return ({words[-1]} | (set(words) & _FIXTURE_NOUNS)) if words else set()


def object_conflict(text: str, old_object: str | None) -> list[str]:
    """Identifying words of the manipulated object's name that occur in ``text`` (stem match)."""
    return sorted(object_terms(old_object) & set(_stems(text)))


def source_hidden_arm(source: dict) -> str | None:
    """Side of the arm that never enters the frame (None: both arms in view, single-arm robot, or no GT)."""
    h = hidden_arm(source["gt_path"]) if source.get("gt_path") else None
    return h[1] if h else None


def visible_robot_text(source: dict) -> str:
    """Robot description naming only the arm(s) in view (the generator prompt's ROBOT_DESCRIPTION)."""
    return robot_text(SimpleNamespace(robot_description=source.get("robot_description") or "",
                                      embodiment=source.get("embodiment") or "", gt_path=source.get("gt_path")))


def hidden_arm_mentions(text: str, hidden: str | None) -> list[str]:
    """Words of ``text`` that ask for more than the one visible arm when the ``hidden`` side is out of view."""
    if not hidden:
        return []
    pats = MULTI_ARM + _rx(rf"\b{hidden}(-hand)? (arm|gripper)\b")
    return [m.group(0) for p in pats if (m := p.search(text or ""))]


def check_spec(family: str, variant: str, spec: str, question: str, old_object: str | None = None,
               hidden: str | None = None) -> list[str]:
    """Deterministic checks of a family 1-5 request (spec = text without REALISM_CLAUSE). [] = pass.
    ``hidden``: side of an arm that is never in view (source_hidden_arm)."""
    why: list[str] = []
    if family not in LIBRARY_FAMILIES or variant not in VARIANTS:
        return [f"bad_cell:{family}/{variant}"]
    spec, question = (spec or "").strip(), (question or "").strip()
    if not SPEC_LEN[0] <= len(spec) <= SPEC_LEN[1]:
        why.append(f"text_len={len(spec)}")
    if not QUESTION_LEN[0] <= len(question) <= QUESTION_LEN[1]:
        why.append(f"question_len={len(question)}")
    if not question.endswith("?") or not question.startswith(QUESTION_START) or question.count("?") != 1:
        why.append("question_not_yes_no")
    if "{" in spec + question:
        why.append("placeholder")
    both = spec + " " + question
    why += [f"forbidden:{m.group(0)}" for p in FORBIDDEN if (m := p.search(both))]
    why += [f"object_edit:{m.group(0)}" for p in OBJECT_EDIT if (m := p.search(both))]
    if family == "clutter":
        why += [f"hazard:{m.group(0)}" for p in HAZARDS if (m := p.search(both))]
    if family == "robot_appearance":
        why += [f"robot_shape:{m.group(0)}" for p in ROBOT_SHAPE if (m := p.search(both))]
        if m := ROBOT_SOURCE_COLOR.search(question):
            why.append(f"robot_source_color:{m.group(0)}")
    for group in FAMILY_REQUIRED.get(family, []) + VARIANT_REQUIRED.get((family, variant), []):
        if not any(p.search(spec) for p in group):
            why.append(f"missing:{group[0].pattern}")
    why += [f"family_forbidden:{m.group(0)}" for p in FAMILY_FORBIDDEN.get(family, []) if (m := p.search(spec))]
    why += [f"variant_forbidden:{m.group(0)}" for p in VARIANT_FORBIDDEN.get((family, variant), [])
            if (m := p.search(spec))]
    if (family, variant) == ("material", "moderate") and sum(bool(p.search(spec)) for p in _SURFACES) < 2:
        why.append("material_moderate_needs_2_surfaces")
    hit = object_conflict(both, old_object)
    if hit:
        why.append(f"mentions_manipulated_object:{','.join(hit)}")
    why += [f"hidden_arm:{w}" for w in hidden_arm_mentions(both, hidden)]
    return why


def check_library_row(r: dict) -> list[str]:
    why = []
    for k in ("library_id", "family", "variant", "text", "fidelity_question"):
        if not isinstance(r.get(k), str) or not r[k]:
            why.append(f"field:{k}")
    if why:
        return why
    if not r["library_id"].startswith(f"{r['family']}_{r['variant']}_"):
        why.append("library_id_prefix")
    if not r["text"].endswith(REALISM_CLAUSE):
        why.append("missing_realism_clause")
    return why + check_spec(r["family"], r["variant"], spec_of(r["text"]), r["fidelity_question"])


def load_library(path: str | Path = LIBRARY_PATH) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def validate_library(rows: list[dict]) -> dict[str, list[str]]:
    """{library_id: reasons} for failing rows, plus duplicate ids/texts and per-cell sizes."""
    bad: dict[str, list[str]] = {}
    ids, texts = Counter(r.get("library_id") for r in rows), Counter(r.get("text") for r in rows)
    for r in rows:
        why = check_library_row(r)
        if ids[r.get("library_id")] > 1:
            why.append("duplicate_id")
        if texts[r.get("text")] > 1:
            why.append("duplicate_text")
        if why:
            bad[str(r.get("library_id"))] = why
    cells = Counter((r.get("family"), r.get("variant")) for r in rows)
    for f in LIBRARY_FAMILIES:
        for v in VARIANTS:
            if cells[(f, v)] < 1:
                bad[f"cell:{f}_{v}"] = ["empty_cell"]
    return bad


# ----------------------------------------------------------------------------- scene_adapt (VLM)

SCENE_ADAPT_SYSTEM_PROMPT = """You adapt ONE edit request for a robot manipulation video to the concrete scene \
shown in the first frame. A frozen video model will re-render the whole video following your text, while the \
robot, its motion, the manipulated object and the camera stay exactly as recorded.

You receive: the edit family, the variant and its definition, the task sentence, and a library request (text + \
yes/no fidelity question). Write a request of the SAME family and variant that fits this scene: name the \
surfaces/areas that are actually visible (e.g. "the white laminate table top", "the pegboard behind the arms"), \
and if the library target already exists in the scene (e.g. the walls are already green), pick a different \
target of the same kind. For a two-armed robot with both arms in view say "both robot arms". If the robot \
description says only one arm is in view, write about that single arm ("the robot arm") and never mention both, \
two or the other arm: the arm outside the frame must not be drawn.

Hard rules:
1. Same family and variant; change only what that family allows (scene = walls/room/environment; lighting = \
light only; material = static surfaces only; clutter = add still items only; robot_appearance = robot surface \
color/paint/material only).
2. Never edit, name or describe the manipulated object; refer to it only as "the manipulated object". Do not \
add items of the same kind as the manipulated object. Do not restyle anything the task uses (trays, boxes, \
plates, containers, shelves or fixtures the object is taken from or put into).
3. Only name surfaces you can clearly identify. In top-down or wrist views, a surface seen from above is the \
floor or table, not a wall; if the target of the variant is not visible, keep the library target and wording.
4. The new target must clearly differ from what the frame already shows (a gray scene does not become gray \
concrete); robot colors/materials must not be white, black, gray, silver, chrome, steel or titanium.
5. Never change the robot's shape, size, joints, gripper or motion; never mention the camera, viewpoint, zoom, \
framing or speed; no people, no extra robots, no text, no hazards (knives, flames, liquids).
6. Clutter items stay still and never touch the robot, the manipulated object or their path.
7. Keep "text" under 70 words, in the style of the library text, WITHOUT the realism/preservation sentences \
(they are appended automatically).
8. fidelity_question: one yes/no question, answerable from a single frame, that is TRUE after the edit and \
FALSE for the original video.
Return JSON only:
{"scene_observation": str, "text": str, "fidelity_question": str, "changed_target": bool}"""


def scene_adapt_body(source: dict, row: dict, library: dict, frame_path: str, old_object: str | None) -> dict:
    """``POST /v1/plan`` body (PlanRequest) for one scene_adapt unit."""
    fam, var = row["family"], row["variant"]
    return {
        "mode": SCENE_ADAPT_MODE,
        "embodiment_id": source.get("embodiment", ""),
        "task_text": source.get("task_sentence") or source.get("task", ""),
        "user_instruction": spec_of(library["text"]),
        "references": [{"path": frame_path, "role": "first_frame", "media_type": "image",
                        "description": "first frame of the source video", "metadata": {}}],
        "metadata": {"prompt_version": SCENE_ADAPT_PROMPT_VERSION, "source_id": source["source_id"],
                     "family": fam, "variant": var,
                     "variant_definition": VARIANT_DEFS[(fam, var)], "library_id": library["library_id"],
                     "library_fidelity_question": library["fidelity_question"],
                     "robot_description": visible_robot_text(source), "old_object": old_object,
                     "hidden_arm": source_hidden_arm(source)},
    }


def scene_adapt_user_text(req_fields: dict) -> str:
    md = req_fields.get("metadata") or {}
    summary = {"family": md.get("family"), "variant": md.get("variant"),
               "variant_definition": md.get("variant_definition"), "task_sentence": req_fields.get("task_text"),
               "robot": md.get("robot_description") or req_fields.get("embodiment_id"),
               "library_text": req_fields.get("user_instruction"),
               "library_fidelity_question": md.get("library_fidelity_question")}
    return "Adapt this edit request to the scene in the first frame:\n" + json.dumps(summary, ensure_ascii=False)


def recheck_adapt(plan: dict, family: str, variant: str, old_object: str | None,
                  hidden: str | None = None) -> tuple[dict | None, list[str]]:
    """Deterministic gate after scene_adapt. Returns ({text, fidelity_question} with REALISM_CLAUSE, None) or
    (None, reasons)."""
    spec = str(plan.get("text") or "").strip()
    q = str(plan.get("fidelity_question") or "").strip()
    if spec.endswith(REALISM_CLAUSE.strip()):
        spec = spec[: -len(REALISM_CLAUSE.strip())].strip()
    why = check_spec(family, variant, spec, q, old_object, hidden)
    return (None, why) if why else ({"text": spec + REALISM_CLAUSE, "fidelity_question": q}, [])


# ----------------------------------------------------------------------------- assignment

def _h(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


def source_order(sources: list[dict], seed: str = "v1") -> list[dict]:
    """Round-robin over domains (each in hash order), so the Latin-square rows balance within domains too."""
    by: dict[str, list[dict]] = defaultdict(list)
    for s in sorted(sources, key=lambda s: _h(f"{seed}:src:{s['source_id']}")):
        by[s.get("domain", "")].append(s)
    doms = sorted(by, key=lambda d: (-len(by[d]), d))
    out, i = [], 0
    while len(out) < len(sources):
        for d in doms:
            if i < len(by[d]):
                out.append(by[d][i])
        i += 1
    return out


def schedule(sources: list[dict], per_source: int = 6, families: tuple[str, ...] = FAMILIES,
             seed: str = "v1") -> list[tuple[str, str, str]]:
    """(source_id, family, variant) cells. Source row i takes families in the order rotated by i (so
    per_source < len(families) still covers families evenly) and variant (i + family_index + round) % 3: for a
    fixed family the variants cycle over sources; with 6 families each source gets every variant twice."""
    if not 1 <= per_source <= len(families) * len(VARIANTS):
        raise ValueError(f"per_source must be in [1, {len(families) * len(VARIANTS)}]")
    nf = len(families)
    cells = []
    for i, s in enumerate(source_order(sources, seed)):
        picked = []
        for k in range(per_source):
            r, j = divmod(k, nf)
            fi = (i + j) % nf
            picked.append((s["source_id"], families[fi], VARIANTS[(i + fi + r) % len(VARIANTS)]))
        cells += picked
    return cells


class LibraryRotation:
    """Per (family, variant) cell, entries in a fixed hash order; the k-th unit of a cell starts at entry
    k mod len, skipping entries that mention the manipulated object or, with ``hidden``, more than the visible
    arm (the cursor always advances by one)."""

    def __init__(self, library: list[dict], seed: str = "v1"):
        self.cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in sorted(library, key=lambda r: _h(f"{seed}:lib:{r['library_id']}")):
            self.cells[(r["family"], r["variant"])].append(r)
        self.cursor: Counter = Counter()

    def next(self, family: str, variant: str, old_object: str | None = None,
             hidden: str | None = None) -> tuple[dict, int]:
        entries = self.cells[(family, variant)]
        if not entries:
            raise KeyError(f"no library entries for {family}/{variant}")
        start = self.cursor[(family, variant)]
        self.cursor[(family, variant)] += 1
        for k in range(len(entries)):
            e = entries[(start + k) % len(entries)]
            if not object_conflict(e["text"] + " " + e["fidelity_question"], old_object) and \
                    not hidden_arm_mentions(spec_of(e["text"]) + " " + e["fidelity_question"], hidden):
                return e, k
        return entries[start % len(entries)], -1


def pick_vlm(units: list[dict], ratio: float, seed: str = "v1") -> set[str]:
    """unit_ids routed to scene_adapt: round(ratio * n) per library family, by hash rank."""
    out: set[str] = set()
    by: dict[str, list[str]] = defaultdict(list)
    for u in units:
        if u["family"] in LIBRARY_FAMILIES:
            by[u["family"]].append(u["unit_id"])
    for fam, ids in by.items():
        ids.sort(key=lambda x: _h(f"{seed}:vlm:{x}"))
        out.update(ids[: int(round(ratio * len(ids)))])
    return out


def unit_id(source_id: str, family: str, variant: str) -> str:
    return f"{source_id}__{family}_{variant}"


def edit_request(row: dict) -> EditRequest:
    """The EditRequest a generator (bench H3Generator / turbo_worker) receives for one requests-manifest row."""
    if row.get("skip"):
        raise ValueError(f"{row['unit_id']} is skipped: {row.get('skip_reason')}")
    return EditRequest(request_id=row["request_id"], family=row["family"], strength=row["variant"],
                       text=row["text"], fidelity_question=row["fidelity_question"],
                       reference_images=list(row.get("reference_images") or []))


# Production profile gen_v2 (new collections, docs/new_sources_plan.md): generation-side clauses from the v11 reject
# analysis, appended after the request text (the validated spec and fidelity question are unchanged).
#   start_state       goal-state leakage (p_leak) is the 3rd most frequent sole reject
#   lighting/mild     76 % of its rejects fail the edit check (change too weak); stays a tint change, made visible
#   scene/moderate|strong   struct_err / v9_warp_bg_rel rejects: keep the workspace geometry and layout
GEN_V2_START = (" The first frame shows exactly the same initial state as the first frame of the input video: the task "
                "has not started yet, and every object is in its starting place and state.")
GEN_V2_FAMILY = {
    ("lighting", "mild"): " The tint must be clearly visible over the whole image (a distinctly colored cast on the "
                          "walls, table and robot), while the overall brightness stays about the same.",
    ("scene", "moderate"): " The table or work surface, its edges, everything standing on it and the robot base keep "
                           "exactly their position, shape and size; only what lies behind and around the work area "
                           "changes, with the same room layout and depth.",
    ("scene", "strong"): " The table or work surface, its edges, everything standing on it and the robot base keep "
                         "exactly their position, shape and size; only what lies behind and around the work area "
                         "changes, with the same layout and depth.",
}
PROFILES = ("gen_v1", "gen_v2")


def apply_profile(row: dict, profile: str) -> dict:
    """Row with the profile's generation clauses appended to ``text`` (recorded in ``gen_profile`` /
    ``profile_clauses``). gen_v1 = production as in the v11 release (no change)."""
    if profile not in PROFILES:
        raise ValueError(profile)
    row = dict(row, gen_profile=profile)
    if profile == "gen_v1" or row.get("skip") or not row.get("text"):
        return row
    cells = [(p["family"], p["variant"]) for p in row["parts"]] if row.get("parts") else [(row["family"], row["variant"])]
    clauses = [GEN_V2_START] + [GEN_V2_FAMILY[c] for c in cells if c in GEN_V2_FAMILY]
    row["text"] = row["text"] + "".join(clauses)
    row["profile_clauses"] = [c.strip() for c in clauses]
    return row


def generation_extra(row: dict) -> dict:
    """Fields to merge into generation.json ``extra`` (the W1 scorer reads ``fidelity_question`` from there)."""
    plan = row.get("plan") or {}
    return {"fidelity_question": row["fidelity_question"], "family": row["family"], "variant": row["variant"],
            "request_source": row["request_source"], "library_id": row.get("library_id"),
            "gen_profile": row.get("gen_profile", "gen_v1"),
            **({"parts": row["parts"]} if row.get("parts") else {}),
            **{k: plan.get(k) for k in ("old_object", "new_object", "object_color", "object_material") if k in plan}}


def assign(sources: list[dict], library: list[dict], *, per_source: int = 6, vlm_ratio: float = 0.3,
           seed: str = "v1", families: tuple[str, ...] = FAMILIES,
           old_object_fn: Callable[[dict], str | None] = lambda s: None,
           adapt_fn: Callable[[dict, dict, dict, str | None], dict] | None = None,
           object_fn: Callable[[dict, dict, str | None], dict] | None = None,
           hidden_arm_fn: Callable[[dict], str | None] = source_hidden_arm) -> list[dict]:
    """Requests manifest rows (one per unit). ``adapt_fn(source, row, library_entry, old_object)`` returns the raw
    scene_adapt plan (raise on transport failure); ``object_fn(source, row, old_object)`` returns
    {text, fidelity_question, plan, request_source[, skip_reason]} for object-family units. Without adapt_fn the
    VLM-selected units are recorded as library rows with ``vlm.status="not_run"``. ``hidden_arm_fn(source)`` is the
    side of an arm never in view; such sources get no request naming more than the visible arm."""
    by = {s["source_id"]: s for s in sources}
    rot = LibraryRotation(library, seed)
    rows = []
    for sid, fam, var in schedule(sources, per_source, families, seed):
        rows.append({"unit_id": unit_id(sid, fam, var), "source_id": sid, "family": fam, "variant": var,
                     "request_id": f"{fam}_{var}"})
    vlm_ids = pick_vlm(rows, vlm_ratio, seed)
    old_cache: dict[str, str | None] = {}
    hid_cache: dict[str, str | None] = {}
    for row in rows:
        src = by[row["source_id"]]
        if row["source_id"] not in old_cache:
            try:
                old_cache[row["source_id"]] = old_object_fn(src)
            except Exception:  # noqa: BLE001 - a missing object name only disables the conflict check
                old_cache[row["source_id"]] = None
            hid_cache[row["source_id"]] = hidden_arm_fn(src)
        old, hidden = old_cache[row["source_id"]], hid_cache[row["source_id"]]
        row.update(request_source="library", library_id=None, reference_images=[], plan=None, vlm=None, skip=False)
        if row["family"] == "object":
            res = object_fn(src, row, old) if object_fn else {"skip_reason": "object_fn_not_set"}
            row.update(text=res.get("text"), fidelity_question=res.get("fidelity_question"),
                       plan=res.get("plan"), request_source=res.get("request_source", "library"),
                       library_id=res.get("library_id"))
            if res.get("skip_reason"):
                row.update(skip=True, skip_reason=res["skip_reason"])
            continue
        entry, skipped = rot.next(row["family"], row["variant"], old, hidden)
        row.update(library_id=entry["library_id"], text=entry["text"], fidelity_question=entry["fidelity_question"],
                   library_conflict_skips=skipped)
        if row["unit_id"] not in vlm_ids:
            continue
        info: dict[str, Any] = {"mode": SCENE_ADAPT_MODE, "library_id": entry["library_id"]}
        if adapt_fn is None:
            info["status"] = "not_run"
        else:
            try:
                plan = adapt_fn(src, row, entry, old)
            except Exception as exc:  # noqa: BLE001 - transport/parse failures fall back to the library entry
                plan, info["error"] = None, f"{type(exc).__name__}: {exc}"[:300]
            if plan is None:
                info["status"] = "fallback_error"
            else:
                ok, why = recheck_adapt(plan, row["family"], row["variant"], old, hidden)
                info.update(raw_text=plan.get("text"), raw_fidelity_question=plan.get("fidelity_question"),
                            scene_observation=plan.get("scene_observation"),
                            changed_target=plan.get("changed_target"),
                            planner_request_id=(plan.get("notes") or {}).get("planner_request_id")
                            if isinstance(plan.get("notes"), dict) else None)
                if ok:
                    info["status"] = "accepted"
                    row.update(request_source="vlm", **ok)
                else:
                    info.update(status="fallback_recheck", reasons=why)
        row["vlm"] = info
    return rows


def assignment_stats(rows: list[dict]) -> dict:
    cells = Counter((r["family"], r["variant"]) for r in rows)
    lib = Counter(r["library_id"] for r in rows if r.get("library_id") and r["family"] in LIBRARY_FAMILIES)
    per_cell_use: dict[str, list[int]] = defaultdict(list)
    for lid, n in lib.items():
        per_cell_use[lid.rsplit("_", 1)[0]].append(n)
    attempted = [r for r in rows if r.get("vlm") and r["vlm"].get("status") != "not_run"]
    status = Counter(r["vlm"]["status"] for r in rows if r.get("vlm"))
    reasons = Counter(w.split(":")[0] for r in attempted for w in r["vlm"].get("reasons", []))
    acc = status.get("accepted", 0)
    return {
        "units": len(rows), "sources": len({r["source_id"] for r in rows}),
        "skipped": sum(bool(r.get("skip")) for r in rows),
        "skip_reasons": dict(Counter(r.get("skip_reason") for r in rows if r.get("skip"))),
        "cells": {f"{f}_{v}": n for (f, v), n in sorted(cells.items())},
        "request_source": dict(Counter(r["request_source"] for r in rows if not r.get("skip"))),
        "library_use_max_minus_min_per_cell": {c: max(v) - min(v) for c, v in sorted(per_cell_use.items())},
        "scene_adapt": {"attempted": len(attempted), "status": dict(status), "reject_reasons": dict(reasons),
                        "fallback_rate": round(1 - acc / len(attempted), 3) if attempted else None},
    }


# ----------------------------------------------------------------------------- compositional edits

# one generation applies 2-3 library families at once; family = "scene+lighting", variant = "moderate+mild" (part
# order). The gate applies every part's family-specific checks, and the edit check judges each part separately.
COMBOS = (("scene", "lighting"), ("scene", "clutter"), ("material", "lighting"), ("lighting", "clutter"),
          ("material", "clutter"), ("scene", "lighting", "clutter"))


def family_parts(family: str) -> tuple[str, ...]:
    return tuple(family.split("+"))


def base_text(row: dict) -> str:
    """Request spec of a manifest row without its profile clauses and REALISM_CLAUSE."""
    t = row["text"]
    for c in reversed(row.get("profile_clauses") or []):
        if t.endswith(" " + c):
            t = t[: -len(c) - 1]
    return spec_of(t).strip()


def check_combo(parts: list[dict], old_object: str | None = None, hidden: str | None = None) -> list[str]:
    """Every part passes its own family checks (check_spec); parts are distinct library families."""
    fams = [p["family"] for p in parts]
    why = [] if 2 <= len(fams) == len(set(fams)) else [f"bad_combo:{'+'.join(fams)}"]
    for p in parts:
        why += [f"{p['family']}:{w}" for w in
                check_spec(p["family"], p["variant"], p["text"], p["fidelity_question"], old_object, hidden)]
    return why


def assign_combos(sources: list[dict], library: list[dict], *, combos: tuple[tuple[str, ...], ...] = COMBOS,
                  per_source: int | None = None, seed: str = "v1",
                  part_rows: dict[tuple[str, str], list[dict]] | None = None,
                  old_object_fn: Callable[[dict], str | None] = lambda s: None,
                  hidden_arm_fn: Callable[[dict], str | None] = source_hidden_arm) -> list[dict]:
    """Requests manifest rows of compositional units. Source row i takes the combos rotated by i. A part reuses one
    of the source's own single-family requests (``part_rows[(source_id, family)]``, e.g. its scene-adapted rows) when
    there is one, else the library rotation (variant cycling over sources and parts); a reused part failing
    check_spec falls back to the library, and a combo still failing is ``skip``."""
    per_source = per_source or len(combos)
    if not 1 <= per_source <= len(combos):
        raise ValueError(f"per_source must be in [1, {len(combos)}]")
    rot = LibraryRotation(library, seed)
    part_rows = part_rows or {}
    rows = []
    for i, src in enumerate(source_order(sources, seed)):
        sid = src["source_id"]
        try:
            old = old_object_fn(src)
        except Exception:  # noqa: BLE001 - a missing object name only disables the conflict check
            old = None
        hidden = hidden_arm_fn(src)
        for k in range(per_source):
            combo = combos[(i + k) % len(combos)]
            parts = []
            for j, fam in enumerate(combo):
                own = sorted((r for r in part_rows.get((sid, fam), []) if not r.get("skip") and r.get("text")),
                             key=lambda r: _h(f"{seed}:combo:{sid}:{'+'.join(combo)}:{r['unit_id']}"))
                p = None
                if own:
                    r = own[0]
                    p = {"family": fam, "variant": r["variant"], "text": base_text(r),
                         "fidelity_question": r["fidelity_question"], "library_id": r.get("library_id"),
                         "request_source": r.get("request_source"), "from_unit": r["unit_id"]}
                    if check_spec(fam, p["variant"], p["text"], p["fidelity_question"], old, hidden):
                        p = None
                if p is None:
                    e, _ = rot.next(fam, VARIANTS[(i + k + j) % len(VARIANTS)], old, hidden)
                    p = {"family": fam, "variant": e["variant"], "text": spec_of(e["text"]).strip(),
                         "fidelity_question": e["fidelity_question"], "library_id": e["library_id"],
                         "request_source": "library", "from_unit": None}
                parts.append(p)
            fam, var = "+".join(combo), "+".join(p["variant"] for p in parts)
            row = {"unit_id": unit_id(sid, fam, var), "source_id": sid, "family": fam, "variant": var,
                   "request_id": f"{fam}_{var}", "request_source": "combo", "library_id": None,
                   "reference_images": [], "plan": None, "vlm": None, "skip": False, "parts": parts,
                   "text": " ".join(p["text"] for p in parts) + REALISM_CLAUSE,
                   "fidelity_question": parts[0]["fidelity_question"]}
            why = check_combo(parts, old, hidden)
            if why:
                row.update(skip=True, skip_reason="combo_check", combo_reasons=why)
            rows.append(row)
    return rows
