from pathlib import Path

from manyworlds.production.planner_audit import PlannerAuditStore


def test_planner_audit_is_content_addressed(tmp_path: Path):
    ref = tmp_path / "object.txt"
    ref.write_text("reference-v1")
    store = PlannerAuditStore(tmp_path / "audit")
    payload = {
        "mode": "object_rebirth",
        "references": [{"path": str(ref), "role": "object"}],
    }
    first = store.request_id(payload)
    assert store.request_id(payload) == first
    ref.write_text("reference-v2")
    assert store.request_id(payload) != first


def test_planner_audit_round_trip_cache(tmp_path: Path):
    store = PlannerAuditStore(tmp_path / "audit")
    payload = {"mode": "scene_rebirth", "references": []}
    rid, cached = store.lookup(payload)
    assert cached is None
    started = store.begin(rid, payload)
    plan = {"mode": "scene_rebirth", "confidence": 1.0}
    store.success(
        rid,
        plan=plan,
        upstream_response={"choices": []},
        started=started,
        model="test-vlm",
        upstream="http://localhost",
    )
    rid2, cached2 = store.lookup(payload)
    assert rid2 == rid
    assert cached2 == plan
