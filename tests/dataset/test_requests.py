import importlib.util
import json
import sys
from collections import Counter

import pytest

from manyworlds.bench.paths import REPO
from manyworlds.bench.requests import REALISM_CLAUSE, build_requests
from manyworlds.dataset import requests as RQ


@pytest.fixture(scope="module")
def library():
    return RQ.load_library()


def _src(i, domain="droid"):
    return {"source_id": f"{domain}-s{i:03d}", "domain": domain, "embodiment": "panda", "task": "t",
            "task_sentence": "Pick up the mug.", "robot_description": "Franka Panda"}


def test_library_valid_and_sized(library):
    assert RQ.validate_library(library) == {}
    fams = Counter(r["family"] for r in library)
    assert set(fams) == set(RQ.LIBRARY_FAMILIES) and all(30 <= n <= 50 for n in fams.values())
    cells = Counter((r["family"], r["variant"]) for r in library)
    assert len(cells) == 15 and min(cells.values()) >= 10


def test_library_contains_frozen_bench_requests(library):
    by = {r["library_id"]: r for r in library}
    for b in build_requests():
        e = by[f"{b.request_id}_00"]
        assert (e["text"], e["fidelity_question"], e["bench_request_id"]) == (b.text, b.fidelity_question, b.request_id)


@pytest.mark.parametrize("fam,var,spec,q,tag", [
    ("lighting", "mild", "Make the lighting warmer with a soft tint and zoom in on the gripper.", "Is it warm?", "forbidden"),
    ("scene", "mild", "Repaint the walls green and move the robot to the left side of the room.", "Are the walls green?", "forbidden"),
    ("scene", "strong", "Move the whole setup outdoors; the camera viewpoint shifts slightly.", "Is it outdoors?", "forbidden"),
    ("robot_appearance", "mild", "Change the color of the robot arm to teal and make it thicker; its shape stays.", "Is the robot arm teal?", "robot_shape"),
    ("material", "mild", "Change the finish of the work surface to oak and recolor the manipulated object red.", "Is the table oak?", "object_edit"),
    ("clutter", "mild", "Add one small rubber duck on the work surface next to the mug.", "Is there a duck on the table?", "missing"),
    ("clutter", "mild", "Add one small kitchen knife on the work surface, far from the robot and its path.", "Is there a knife?", "hazard"),
    ("lighting", "strong", "Make it a dim night-time scene lit only by a single red lamp.", "is it red", "question_not_yes_no"),
    ("material", "mild", "Change the finish of the work surface and the cabinet fronts to walnut wood.", "Is the work surface walnut wood?", "variant_forbidden"),
])
def test_check_spec_rejects(fam, var, spec, q, tag):
    assert any(w.startswith(tag) for w in RQ.check_spec(fam, var, spec, q)), RQ.check_spec(fam, var, spec, q)


def test_check_spec_object_mention():
    spec = "Add one small rubber duck standing on the work surface, far from the robot and away from the mugs."
    assert RQ.check_spec("clutter", "mild", spec, "Is there a rubber duck on the work surface?") == []
    why = RQ.check_spec("clutter", "mild", spec, "Is there a rubber duck on the work surface?", old_object="red mug")
    assert why == ["mentions_manipulated_object:mug"]
    assert RQ.object_terms("cabinet door") == {"door", "cabinet"}
    assert RQ.object_terms("starry night box") == {"box"}
    assert RQ.object_terms("item on the table") == set()


def test_recheck_adapt_appends_clause():
    plan = {"text": "Repaint the wall behind the white desk in mustard yellow. Everything else stays as it is.",
            "fidelity_question": "Is the wall behind the desk mustard yellow?"}
    ok, why = RQ.recheck_adapt(plan, "scene", "mild", "mug")
    assert why == [] and ok["text"].endswith(REALISM_CLAUSE) and ok["text"].count(REALISM_CLAUSE.strip()) == 1
    ok2, _ = RQ.recheck_adapt({**plan, "text": plan["text"] + REALISM_CLAUSE}, "scene", "mild", "mug")
    assert ok2 == ok
    bad, why = RQ.recheck_adapt({**plan, "text": plan["text"] + " Zoom in slightly."}, "scene", "mild", None)
    assert bad is None and why


def test_schedule_latin_square():
    srcs = [_src(i) for i in range(18)]
    cells = RQ.schedule(srcs, 6)
    per = Counter(c[0] for c in cells)
    assert set(per.values()) == {6}
    for sid in per:
        mine = [c for c in cells if c[0] == sid]
        assert sorted(f for _, f, _ in mine) == sorted(RQ.FAMILIES)
        assert set(Counter(v for _, _, v in mine).values()) == {2}
    for fam in RQ.FAMILIES:
        assert set(Counter(v for _, f, v in cells if f == fam).values()) == {6}
    three = RQ.schedule(srcs, 3)
    assert set(Counter(f for _, f, _ in three).values()) == {9}
    assert len(set(RQ.schedule(srcs, 18))) == 18 * 18
    assert RQ.schedule(srcs, 6) == cells


def test_rotation_uniform_and_conflict_skip(library):
    rot = RQ.LibraryRotation(library)
    picks = Counter(rot.next("scene", "mild")[0]["library_id"] for _ in range(36))
    assert len(picks) == 12 and set(picks.values()) == {3}
    rot = RQ.LibraryRotation(library)
    for _ in range(12):
        e, k = rot.next("clutter", "mild", old_object="rubber duck")
        assert "duck" not in e["text"] and k >= 0


def test_pick_vlm_ratio():
    units = [{"unit_id": f"u{i}_{f}", "family": f} for i in range(20) for f in RQ.FAMILIES]
    sel = RQ.pick_vlm(units, 0.3)
    fams = Counter(u.split("_", 1)[1] for u in sel)
    assert set(fams) == set(RQ.LIBRARY_FAMILIES) and set(fams.values()) == {6}
    assert RQ.pick_vlm(units, 0.0) == set()


def test_assign_vlm_accept_fallback_and_object(library):
    srcs = [_src(i, d) for i, d in enumerate(["droid"] * 6 + ["rc"] * 4)]
    calls = []

    def adapt(src, row, entry, old):
        calls.append(row["unit_id"])
        n = len(calls)
        if n % 3 == 0:
            raise RuntimeError("timeout")
        spec = RQ.spec_of(entry["text"])
        return {"text": spec if n % 3 == 1 else spec + " Zoom in.", "fidelity_question": entry["fidelity_question"],
                "scene_observation": "a desk"}

    def obj(src, row, old):
        if row["variant"] == "strong":
            return {"skip_reason": "swap_rejected", "request_source": "vlm", "plan": {"old_object": old}}
        return {"text": "t", "fidelity_question": "Is it blue?", "plan": {"old_object": old, "object_color": "cobalt blue"},
                "request_source": "library", "library_id": f"object_{row['variant']}"}

    rows = RQ.assign(srcs, library, vlm_ratio=0.3, old_object_fn=lambda s: "mug", adapt_fn=adapt, object_fn=obj)
    assert len(rows) == 60 and len({r["unit_id"] for r in rows}) == 60
    st = Counter(r["vlm"]["status"] for r in rows if r.get("vlm"))
    assert sum(st.values()) == len(calls) == 15 and st["accepted"] == 5
    assert st["fallback_recheck"] == 5 and st["fallback_error"] == 5
    for r in rows:
        if r["family"] == "object":
            assert r["skip"] == (r["variant"] == "strong")
            continue
        assert r["text"].endswith(REALISM_CLAUSE) and r["library_id"].startswith(f"{r['family']}_{r['variant']}_")
        assert r["request_source"] == ("vlm" if (r.get("vlm") or {}).get("status") == "accepted" else "library")
        assert "mug" not in r["text"].lower()
    stats = RQ.assignment_stats(rows)
    assert stats["scene_adapt"]["fallback_rate"] == round(10 / 15, 3)
    r = next(r for r in rows if r["family"] == "object" and not r["skip"])
    req, extra = RQ.edit_request(r), RQ.generation_extra(r)
    assert req.strength == r["variant"] and extra["object_color"] == "cobalt blue"
    assert extra["fidelity_question"] == r["fidelity_question"] and extra["request_source"] == "library"
    with pytest.raises(ValueError):
        RQ.edit_request(next(r for r in rows if r["skip"]))


def test_server_scene_adapt_mode(tmp_path, monkeypatch):
    pytest.importorskip("fastapi.testclient")
    from fastapi.testclient import TestClient

    from manyworlds.production.semantic_provider import SemanticProviderConfig

    spec = importlib.util.spec_from_file_location("vsp", REPO / "scripts" / "vlm_semantic_planner_server.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vsp", mod)
    spec.loader.exec_module(mod)
    seen = {}

    def fake(provider, *, system, content):
        seen["system"], seen["content"] = system, content
        return json.dumps({"scene_observation": "desk", "changed_target": False, "fidelity_question":
                           "Are the walls behind the desk teal?", "text":
                           "Repaint the wall behind the desk in teal. Everything else stays as it is."}), {}

    monkeypatch.setattr(mod, "complete_multimodal", fake)
    img = tmp_path / "f0.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    app = mod.create_app(provider_config=SemanticProviderConfig(name="fake", kind="openai_chat", model="m",
                                                                 base_url="http://127.0.0.1:1/v1"),
                         audit_dir=str(tmp_path / "audit"))
    lib = {"library_id": "scene_mild_00", "text": "Repaint the walls." + REALISM_CLAUSE, "fidelity_question": "Green?"}
    body = RQ.scene_adapt_body({**_src(0), "video_path": "x"}, {"family": "scene", "variant": "mild"}, lib, str(img), "mug")
    out = TestClient(app).post("/v1/plan", json=body).json()
    assert seen["system"] == RQ.SCENE_ADAPT_SYSTEM_PROMPT
    assert '"variant": "mild"' in seen["content"][0]["text"] and seen["content"][-1]["type"] == "image_url"
    assert out["mode"] == "scene_adapt" and out["recheck"] == {"pass": True, "reasons": []}


def _hidden_right_gt(path):
    import numpy as np

    names = [f"{s}:j{k}" for s in ("left", "right") for k in range(3)]
    vis = np.zeros((40, 6), bool)
    vis[:, :3] = True
    np.savez(path, keypoint_names=np.array(names), keypoint_visible=vis)
    return str(path)


def test_hidden_arm_requests_name_only_visible_arm(tmp_path, library):
    gt = _hidden_right_gt(tmp_path / "gt.npz")
    src = {**_src(0, "rt"), "embodiment": "aloha", "gt_path": gt,
           "robot_description": "AgileX ALOHA dual-arm platform: two 6-DoF arms with parallel grippers on one base"}
    assert RQ.source_hidden_arm(src) == "right" and RQ.source_hidden_arm(_src(1)) is None
    desc = RQ.visible_robot_text(src)
    assert desc.endswith("only the left arm is in view, the right arm stays outside the frame for the whole video "
                         "and must not be drawn")
    # the released ghost-arm unit rt-aloha-click_bell-clean-pub42-head__robot_appearance_mild
    plan = {"text": "Change the color of both robot arms' outer shells to matte teal; their shape, joints, grippers "
                    "and motion stay exactly the same.", "fidelity_question": "Are both robot arms teal?"}
    ok, why = RQ.recheck_adapt(plan, "robot_appearance", "mild", None, hidden="right")
    assert ok is None and any(w.startswith("hidden_arm:") for w in why)
    assert RQ.recheck_adapt(plan, "robot_appearance", "mild", None)[1] == []
    single = {"text": "Change the color of the robot arm's outer shell to matte teal; its shape, joints, gripper and "
                      "motion stay exactly the same.", "fidelity_question": "Is the robot arm teal?"}
    assert RQ.recheck_adapt(single, "robot_appearance", "mild", None, hidden="right")[1] == []
    assert RQ.hidden_arm_mentions("keep the right arm still", "right") == ["right arm"]
    body = RQ.scene_adapt_body(src, {"family": "robot_appearance", "variant": "mild"},
                               library[0], "f0.png", None)
    assert body["metadata"]["hidden_arm"] == "right" and body["metadata"]["robot_description"] == desc
    assert "only one arm is in view" in RQ.SCENE_ADAPT_SYSTEM_PROMPT

    def adapt(s, row, entry, old):
        return {**plan, "scene_observation": "white table"}

    rows = RQ.assign([src] + [_src(i) for i in range(1, 6)], library, vlm_ratio=1.0, adapt_fn=adapt,
                     object_fn=lambda s, r, o: {"skip_reason": "x"})
    mine = [r for r in rows if r["source_id"] == src["source_id"] and r["family"] in RQ.LIBRARY_FAMILIES]
    assert mine and all(r["vlm"]["status"] == "fallback_recheck" and r["request_source"] == "library" for r in mine)
    assert all(not RQ.hidden_arm_mentions(RQ.spec_of(r["text"]) + " " + r["fidelity_question"], "right") for r in mine)
    other = [r for r in rows if r["source_id"] != src["source_id"] and r["unit_id"].endswith("robot_appearance_mild")]
    assert other and all(r["vlm"]["status"] == "accepted" for r in other)


def test_assign_combos_reuse_and_library(library):
    srcs = [_src(i) for i in range(12)]
    own = {r["unit_id"]: r for r in RQ.assign(srcs[:1], library, per_source=6, vlm_ratio=0.0,
                                              families=RQ.LIBRARY_FAMILIES)}
    part_rows = {}
    for r in own.values():
        part_rows.setdefault((r["source_id"], r["family"]), []).append(r)
    rows = RQ.assign_combos(srcs, library, part_rows=part_rows, hidden_arm_fn=lambda s: None)
    assert len(rows) == 12 * len(RQ.COMBOS) and len({r["unit_id"] for r in rows}) == len(rows)
    assert not any(r["skip"] for r in rows)
    assert Counter(r["family"] for r in rows) == {"+".join(c): 12 for c in RQ.COMBOS}
    for r in rows:
        assert RQ.family_parts(r["family"]) == tuple(p["family"] for p in r["parts"])
        assert r["variant"] == "+".join(p["variant"] for p in r["parts"])
        assert r["text"] == " ".join(p["text"] for p in r["parts"]) + REALISM_CLAUSE
        for p in r["parts"]:
            if p["from_unit"]:
                assert r["source_id"] == srcs[0]["source_id"] and RQ.spec_of(own[p["from_unit"]]["text"]) == p["text"]
    assert all(p["from_unit"] is None for r in rows if r["source_id"] != srcs[0]["source_id"] for p in r["parts"])
    assert RQ.check_combo(rows[0]["parts"][:1]) == ["bad_combo:" + rows[0]["parts"][0]["family"]]
    with pytest.raises(ValueError):
        RQ.assign_combos(srcs, library, per_source=len(RQ.COMBOS) + 1)


def test_combo_profile_and_extra(library):
    row = RQ.assign_combos([_src(0)], library, combos=(("scene", "lighting"),), hidden_arm_fn=lambda s: None)[0]
    v2 = RQ.apply_profile(row, "gen_v2")
    cells = [(p["family"], p["variant"]) for p in row["parts"]]
    assert v2["profile_clauses"] == [RQ.GEN_V2_START.strip()] + [RQ.GEN_V2_FAMILY[c].strip() for c in cells
                                                                   if c in RQ.GEN_V2_FAMILY]
    assert RQ.base_text(v2) == RQ.spec_of(row["text"]).strip()
    ex = RQ.generation_extra(dict(row, request_source="combo"))
    assert ex["family"] == "scene+lighting" and ex["parts"] == row["parts"]
