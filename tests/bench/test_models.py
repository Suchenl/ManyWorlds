"""Mock tests for UniRobo-Bench generator adapters (no GPU, no network)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from manyworlds.bench.models import ADAPTERS, BACKENDS, make_generator
from manyworlds.bench.models.base import (
    EditedFirstFrame, fit_resolution, h3_frame_count, linspace_indices, load_models_config, record_ok, wan_frame_count,
)
from manyworlds.bench.schema import EditRequest, SourceRecord

CONFIG = load_models_config()


class FakeClient:
    """Records posts and writes the requested output like a real server would."""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, dict]] = []
        self.fail = fail

    def post(self, url, body):
        self.calls.append((url, body))
        if self.fail:
            raise RuntimeError("boom")
        job = body.get("job", body)
        Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(job["out"]).write_bytes(b"fake")
        return {"elapsed_sec": 1.5, "peak_mem_gb": 40.0, "frames": job.get("num_frames"), "host": "gpu-x"}

    def healthy(self, url, timeout=5.0):
        return True


def make_source(tmp_path: Path, **kw) -> SourceRecord:
    d = tmp_path / "sources" / "robocasa_x"
    (d / "controls").mkdir(parents=True)
    for name in ("source.mp4", "robot_only.mp4", "controls/depth.mp4", "controls/edge.mp4", "controls/seg.mp4",
                 "controls/normal.mp4", "controls/depth_m.npz"):
        (d / name).write_bytes(b"x")
    base = dict(source_id="robocasa_x", domain="robocasa", tier="dense", embodiment="pandamobile", task="OpenSingleDoor",
                interaction_type="articulated", camera="agentview_left", camera_moving=False, scene_condition="randomized",
                video_path=str(d / "source.mp4"), gt_path=str(d / "gt.npz"), gt_kind="exact", fps=20.0, num_frames=124,
                width=640, height=480, robot_description="Franka Panda arm on a mobile base",
                task_sentence="open the cabinet door",
                extra={"hdf5": "/data/x.hdf5", "demo": "demo_0", "camera": "robot0_agentview_left",
                       "frame_indices": list(range(0, 248, 2))})
    base.update(kw)
    return SourceRecord(**base)


def text_request() -> EditRequest:
    return EditRequest(request_id="lighting_strong", family="lighting", strength="strong",
                       text="Relight the scene with warm late-afternoon sunlight.", fidelity_question="Is it sunset light?")


def ref_request(tmp_path: Path) -> EditRequest:
    img = tmp_path / "ref.png"
    img.write_bytes(b"png")
    return EditRequest(request_id="scene_ref", family="scene", strength="moderate", text="Put the robot in a wooden kitchen.",
                       fidelity_question="Is the kitchen wooden?", reference_images=[str(img)])


def cached_eff(tmp_path: Path, src, req) -> EditedFirstFrame:
    eff = EditedFirstFrame(CONFIG["shared"]["edited_first_frame"], CONFIG["prompts"], cache_dir=tmp_path / "eff")
    p = eff.path_for(src, req)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"png")
    return eff


def test_every_run_has_adapter_and_backend():
    for run, cfg in CONFIG["runs"].items():
        assert cfg["adapter"] in ADAPTERS, run
        assert cfg["backend"] in BACKENDS or cfg["backend"] == "h3_http", run
        gen = make_generator(run, CONFIG, client=FakeClient())
        assert gen.track == cfg["track"]


def test_helpers():
    assert fit_resolution({"short_side": 480, "multiple": 32}, 640, 480) == (480, 640)
    h, w = fit_resolution({"area": 399360, "multiple": 16}, 640, 480)
    assert h % 16 == 0 and w % 16 == 0 and abs(h * w - 399360) / 399360 < 0.05
    assert h3_frame_count(124) % 17 == 5 and h3_frame_count(124) >= 124
    assert wan_frame_count(124, 81) == 81 and wan_frame_count(50, 81) == 49
    idx = linspace_indices(124, 81)
    assert idx[0] == 0 and idx[-1] == 123 and len(idx) == 81


def test_h3_prompt_frames_and_record(tmp_path):
    src, req = make_source(tmp_path), text_request()
    client = FakeClient()
    gen = make_generator("h3_sv", CONFIG, client=client)
    rec = gen.generate(src, req, "source_video", tmp_path / "out", endpoint="http://h:1")
    assert rec.status == "ok" and rec.model == "h3_sv"
    url, job = client.calls[0]
    assert url.endswith("/v1/ref2va")
    assert job["num_frames"] % 17 == 5 and job["num_frames"] >= 124
    assert (job["height"], job["width"]) == (480, 640)
    assert req.text in job["prompt"] and "open the cabinet door" in job["prompt"] and "{" not in job["prompt"]
    assert rec.extra["peak_mem_gb"] == 40.0 and rec.seed == 42
    saved = json.loads((tmp_path / "out" / "generation.json").read_text())
    assert saved["status"] == "ok" and record_ok(tmp_path / "out" / "generation.json")


def test_h3_action_uses_fk_render(tmp_path):
    src = make_source(tmp_path)
    client = FakeClient()
    make_generator("h3_act", CONFIG, client=client).generate(src, text_request(), "action_only", tmp_path / "o", endpoint="http://h:1")
    assert client.calls[0][1]["robot_rgb_dir"].endswith("robot_only.mp4")


def test_ref_track_without_reference_is_unsupported(tmp_path, monkeypatch):
    from manyworlds.bench.models import base

    monkeypatch.setattr(base, "REFERENCES_ROOT", tmp_path / "no_refs")
    src, req = make_source(tmp_path), text_request()
    for run in ("h3_svref", "vace_svref", "cosmos_transfer_svref", "robotransfer_svref", "robotransfer_sv"):
        client = FakeClient()
        gen = make_generator(run, CONFIG, client=client)
        rec = gen.generate(src, req, gen.track, tmp_path / run)
        assert rec.status == "unsupported" and rec.output_path == "" and not client.calls, run
        assert record_ok(tmp_path / run / "generation.json")


def test_robotransfer_text_track_ignores_request_reference(tmp_path):
    client = FakeClient()
    gen = make_generator("robotransfer_sv", CONFIG, client=client)
    rec = gen.generate(make_source(tmp_path), ref_request(tmp_path), "source_video", tmp_path / "o")
    assert rec.status == "unsupported" and not client.calls


def test_vace_depth_control_and_frames(tmp_path):
    src, req = make_source(tmp_path), ref_request(tmp_path)
    client = FakeClient()
    gen = make_generator("vace_svref", CONFIG, client=client)
    rec = gen.generate(src, req, "source_video_ref", tmp_path / "v", endpoint="http://h:1")
    job = client.calls[0][1]["job"]
    assert rec.status == "ok" and len(job["frame_indices"]) == 81
    assert job["control_video"].endswith("depth.mp4") and job["reference_images"] == req.reference_images
    assert rec.inputs["controls"]["depth"]["provenance"] == "sim_gt"


def test_animate2_uses_shared_edited_first_frame(tmp_path):
    src, req = make_source(tmp_path), text_request()
    client = FakeClient()
    gen = make_generator("animate2_act", CONFIG, client=client, edited_first_frame=cached_eff(tmp_path, src, req))
    rec = gen.generate(src, req, "action_only", tmp_path / "a", endpoint="http://h:1")
    job = client.calls[0][1]["job"]
    assert rec.status == "ok" and job["driving_video"].endswith("robot_only.mp4")
    assert job["reference_image"].endswith(f"{src.source_id}__{req.request_id}.png")
    assert len(job["frame_indices"]) == src.num_frames


def test_missing_edited_first_frame_is_failed_not_substituted(tmp_path):
    src, req = make_source(tmp_path), text_request()
    eff = EditedFirstFrame(CONFIG["shared"]["edited_first_frame"], CONFIG["prompts"], cache_dir=tmp_path / "none")
    rec = make_generator("animate2_act", CONFIG, client=FakeClient(), edited_first_frame=eff).generate(
        src, req, "action_only", tmp_path / "a", endpoint="http://h:1")
    assert rec.status == "failed" and "MissingInput" in rec.extra["error"]


def test_cosmos_transfer_spec_uses_sim_controls(tmp_path):
    src, req = make_source(tmp_path), text_request()
    client = FakeClient()
    gen = make_generator("cosmos_transfer_sv", CONFIG, client=client)
    rec = gen.generate(src, req, "source_video", tmp_path / "c", endpoint="http://h:1")
    assert rec.status == "ok", rec.extra
    spec = client.calls[0][1]["job"]["spec"]
    assert spec["depth"]["control_path"].endswith("depth.mp4") and spec["seg"]["control_path"].endswith("seg.mp4")
    assert "vis" not in spec and spec["edge"]["control_weight"] == 1.0 and req.text in spec["prompt"]


def test_anchordream_domain_gate_and_job(tmp_path):
    src, req = make_source(tmp_path), text_request()
    client = FakeClient()
    gen = make_generator("anchordream_act", CONFIG, client=client)
    rec = gen.generate(src, req, "action_only", tmp_path / "ad", endpoint="http://h:1")
    assert rec.status == "ok", rec.extra
    job = client.calls[0][1]["job"]
    assert job["demo"] == "demo_0" and job["episode_frame_indices"] == src.extra["frame_indices"]
    other = make_source(tmp_path / "o", domain="robotwin", source_id="robotwin_x")
    rec2 = gen.generate(other, req, "action_only", tmp_path / "ad2")
    assert rec2.status == "unsupported"


def test_anchordream_w4_source_needs_episode_export(tmp_path):
    extra = {"frame_indices": list(range(124))}
    src = make_source(tmp_path, source_id="rc-OpenDrawer-ep000999-left", extra=extra)
    rec = make_generator("anchordream_act", CONFIG, client=FakeClient()).generate(
        src, text_request(), "action_only", tmp_path / "ad", endpoint="http://h:1")
    assert rec.status == "failed" and "anchordream_episode" in rec.extra["error"]
    ep = tmp_path / "ep.hdf5"
    ep.write_bytes(b"h5")
    src.extra["anchordream_episode"] = str(ep)
    client = FakeClient()
    rec = make_generator("anchordream_act", CONFIG, client=client).generate(
        src, text_request(), "action_only", tmp_path / "ad2", endpoint="http://h:1")
    assert rec.status == "ok" and client.calls[0][1]["job"]["hdf5"] == str(ep)


def test_robotransfer_system_run(tmp_path):
    src, req = make_source(tmp_path), text_request()
    client = FakeClient()
    gen = make_generator("robotransfer_sv_system", CONFIG, client=client, edited_first_frame=cached_eff(tmp_path, src, req))
    rec = gen.generate(src, req, "source_video", tmp_path / "rt", endpoint="http://h:1")
    job = client.calls[0][1]["job"]
    assert rec.status == "ok" and rec.prompt == "" and job["depth_m"].endswith("depth_m.npz")
    assert rec.inputs["reference_image_provenance"].startswith("edited_first_frame")


def test_server_failure_recorded(tmp_path):
    src, req = make_source(tmp_path), text_request()
    rec = make_generator("h3_sv", CONFIG, client=FakeClient(fail=True)).generate(
        src, req, "source_video", tmp_path / "f", endpoint="http://h:1")
    assert rec.status == "failed" and "boom" in rec.extra["error"]
    assert not record_ok(tmp_path / "f" / "generation.json")


@pytest.mark.parametrize("run", sorted(CONFIG["runs"]))
def test_prepare_is_deterministic(tmp_path, run):
    src = make_source(tmp_path)
    req = ref_request(tmp_path)
    eff = cached_eff(tmp_path, src, req)
    gen = make_generator(run, CONFIG, client=FakeClient(), edited_first_frame=eff)
    try:
        gen.check(src, req)
    except Exception:
        pytest.skip("unsupported for this request")
    a, _ = gen.prepare(src, req, tmp_path / "x")
    b, _ = gen.prepare(src, req, tmp_path / "x")
    assert a == b


def test_canonical_valid_box():
    from manyworlds.bench.models.canonical import valid_box

    assert valid_box("full", (480, 480), (640, 384)) == (0, 0, 480, 480)
    # Cosmos-Predict2 base: square source covered by 768x432, centre crop keeps rows 105..375
    assert valid_box("cover_crop", (480, 480), (768, 432)) == (0, 105, 480, 375)
    assert valid_box("cover_crop", (640, 360), (768, 432)) == (0, 0, 640, 360)


def test_cosmos_transfer_main_setting_has_no_vis():
    runs = CONFIG["runs"]
    assert "vis" not in runs["cosmos_transfer_sv"]["controls"]
    assert "vis" in runs["cosmos_transfer_sv_vis"]["controls"] and runs["cosmos_transfer_sv_vis"]["subset"]["n"] <= 50


def test_gen_subsets_core_is_shared_latin_square():
    from collections import Counter

    from manyworlds.bench.models.gen_subsets import GEN_SUBSETS, Subsets

    if not GEN_SUBSETS.exists():
        pytest.skip("gen_subsets.json not built")
    s = Subsets()
    core = s.data["dense_core"]["units"]
    assert len(core) == len(set(core)) == 1400
    per_source = Counter(u.split("__")[0] for u in core)
    assert set(per_source.values()) == {5}
    fams = Counter((u.split("__")[1].rsplit("_", 1)[0], u.split("__")[1].rsplit("_", 1)[1]) for u in core)
    assert max(fams.values()) - min(fams.values()) <= 1
    assert len(s.data["strength_curve"]["sources"]) == 56
    for run in CONFIG["runs"]:   # every run takes the shared core; only H3 sv/act go beyond the capped dense set
        ph = s.phases(run)
        assert "dense_core" in ph
        assert ("dense_rest" in ph) == (run in ("h3_sv", "h3_act"))
        assert ("strength_curve" in ph) == (not run.endswith("_svref") and run != "animate2_act"
                                            and not run.startswith("cosmos_predict25_"))
    p25 = s.data["p25_negative"]["units"]
    assert len(p25) == len(set(p25)) == 300 and set(p25) <= set(core)
    cells = Counter((u.split("__")[1], u.split("__")[0].rsplit("-", 1)[1]) for u in p25)
    assert set(cells.values()) == {10} and {c for _, c in cells} == {"left", "right"}
    for run in ("cosmos_predict25_action_act", "cosmos_predict25_base_act"):
        assert CONFIG["runs"][run]["subset"] == {"list": "p25_negative"}
    a = {"source_id": core[0].split("__")[0], "request_id": core[0].split("__")[1], "tier": "dense"}
    b = {"source_id": "rt-x", "request_id": "scene_mild", "tier": "broad", "domain": "robotwin",
         "source_set": "w4_articulated"}
    h3 = {r: s.rank(a, r)[0] for r in ("h3_sv", "h3_act", "h3_svref")}
    assert h3["h3_sv"] < h3["h3_act"] < s.rank(b, "h3_sv")[0] < h3["h3_svref"]
    assert s.rank(b, "animate2_act") is None and s.rank(b, "vace_svref") is None
    rc = s.data["real_core"]
    real = rc["units"]
    assert len(real) == len({u.split("__")[0] for u in real}) == rc["n"] == 381 and not rc["new_assignment_rows"]
    assert max(rc["cells"].values()) - min(rc["cells"].values()) <= 1 and len(rc["cells"]) == 15
    for st in rc["strata"].values():
        vals = [st.get(c, 0) for c in rc["cells"]]
        assert max(vals) - min(vals) <= 1
    real_runs = {"h3_sv", "vace_sv", "cosmos_transfer_sv", "robotransfer_sv_system"}
    assert {r for r in CONFIG["runs"] if "real_core" in s.phases(r)} == real_runs
    sid, rid = real[0].split("__")
    r = {"source_id": sid, "request_id": rid, "tier": "broad", "domain": "droid", "source_set": "x"}
    assert s.group(r, "h3_sv") == "real_core" and s.group(r, "h3_act") != "real_core"
    assert h3["h3_sv"] < s.rank(r, "h3_sv")[0] < h3["h3_act"]
    for run in real_runs - {"h3_sv"}:
        assert s.rank(a, run)[0] < s.rank(r, run)[0] < min(p for p, g in s.data["run_phases"][run] if p > 0.5)


def test_producer_inputs_marker_and_references(tmp_path, monkeypatch):
    from manyworlds.bench.models import base

    src = make_source(tmp_path, gt_kind="none", domain="droid", source_id="droid_y")
    d = Path(src.video_path).parent
    req = text_request()
    assert base.find_control(src, "seg") == (None, "missing")   # unmarked files of a non-sim source are ignored
    (d / "references").mkdir()
    (d / "references" / f"{req.request_id}.png").write_bytes(b"png")
    (d / base.INPUTS_MARKER).write_text(json.dumps({
        "controls": {"seg": {"path": "controls/seg.mp4", "provenance": "sam2_video"}},
        "robot_only": {"path": "robot_only.mp4", "provenance": "urdf_fk"},
        "references": {req.request_id: {"paths": [f"references/{req.request_id}.png"], "provenance": "w9"}}}))
    assert base.find_control(src, "seg") == (str(d / "controls/seg.mp4"), "sam2_video")
    assert base.find_robot_only(src) == str(d / "robot_only.mp4")
    assert base.with_references(src, req).reference_images == [str(d / "references" / f"{req.request_id}.png")]
    monkeypatch.setattr(base, "REFERENCES_ROOT", tmp_path / "refs")
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "scene_ref.png").write_bytes(b"png")
    (tmp_path / "refs" / "scene_ref.json").write_text(json.dumps({"paths": ["scene_ref.png"], "provenance": "w9"}))
    other = EditRequest(request_id="scene_ref", family="scene", strength="mild", text="t", fidelity_question="q")
    assert base.find_references(src, other) == [str(tmp_path / "refs" / "scene_ref.png")]
    (d / base.INPUTS_MARKER).write_text(json.dumps({
        "controls": {"seg": {"path": "controls/seg.mp4", "provenance": "estimated:sam2"}},
        "robot_only": {"path": "robot_only.mp4", "provenance": "fk_render_approx:droid_joint_state"}}))
    assert base.find_control(src, "seg")[1] == "estimated:sam2"
    with pytest.raises(base.Unsupported):
        base.find_robot_only(src)
