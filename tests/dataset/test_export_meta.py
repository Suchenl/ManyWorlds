import json

from manyworlds.release.export import load_requests, request_meta, unit_ref


def test_requests_matched_by_unit_id(tmp_path):
    p = tmp_path / "pilot.jsonl"
    rows = [{"unit_id": f"src{i}__clutter_mild", "request_id": "clutter_mild", "family": "clutter", "strength": "mild",
             "fidelity_question": f"q{i}"} for i in range(2)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    req = load_requests(p)
    assert request_meta({}, "clutter_mild", req, "src1__clutter_mild")["fidelity_question"] == "q1"
    assert request_meta({}, "clutter_mild", req)["fidelity_question"] == "q0"


def test_unit_ref_keeps_symlinked_units(tmp_path):
    real = tmp_path / "elsewhere" / "u__scene_mild"
    real.mkdir(parents=True)
    gens = tmp_path / "generations"
    (gens / "h3_sv").mkdir(parents=True)
    (gens / "h3_sv" / "u__scene_mild").symlink_to(real)
    ref = unit_ref(gens / "h3_sv" / "u__scene_mild", gens)
    assert (ref.model, ref.root, ref.unit) == ("h3_sv", "", "u__scene_mild")
