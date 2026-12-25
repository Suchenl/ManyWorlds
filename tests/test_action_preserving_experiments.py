import json
from pathlib import Path

from manyworlds.experiments.analysis import analyze_score_records
from manyworlds.experiments.backends import render_prompt
from manyworlds.experiments.manifest import load_manifest


def test_manifest_expands_two_routes(tmp_path: Path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("{MOTION_AUTHORITY}\n{TARGET_PROMPT}\n")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "experiment_id": "x",
                "prompt_template": str(prompt),
                "generation": {"seeds": [7, 42]},
                "backbones": [
                    {
                        "name": "h3",
                        "backend": "h3_http",
                        "endpoint": "http://localhost:18080",
                    }
                ],
                "cases": [
                    {
                        "case_id": "c1",
                        "source_action_id": "a1",
                        "source_video": "/tmp/source.mp4",
                        "visual_action": "/tmp/va",
                        "target_id": "t1",
                        "target_family": "scene_background",
                        "target_prompt": "bright lab",
                    }
                ],
            }
        )
    )
    manifest = load_manifest(manifest_path)
    assert manifest.experiment_id == "x"
    assert manifest.generation.seeds == (7, 42)


def test_route_prompts_keep_same_target_semantics():
    template = "{MOTION_AUTHORITY}\nTARGET={TARGET_PROMPT}"
    direct = render_prompt(template, route="direct", target_prompt="bright lab")
    va = render_prompt(template, route="visual_action", target_prompt="bright lab")
    assert "TARGET=bright lab" in direct
    assert "TARGET=bright lab" in va
    assert "original full-scene" in direct
    assert "kinematics-rendered" in va


def test_paired_analysis_is_visual_action_minus_direct():
    records = []
    for seed, d, v in [(7, 0.7, 0.9), (42, 0.8, 0.9)]:
        for route, score in [("direct", d), ("visual_action", v)]:
            records.append(
                {
                    "backbone": "h3",
                    "case_id": "c1",
                    "source_action_id": "a1",
                    "target_id": "t1",
                    "target_family": "scene_background",
                    "route": route,
                    "seed": seed,
                    "action_consistency": score,
                    "target_fidelity": 0.8,
                    "validity": 0.9,
                    "accepted": route == "visual_action",
                }
            )
    report = analyze_score_records(records)
    paired = report["by_backbone"]["h3"]["paired"]
    assert paired["n_pairs"] == 2
    assert abs(paired["delta_visual_action_minus_direct/action_consistency"] - 0.15) < 1e-9
    assert paired["discordant_visual_action_only"] == 2
