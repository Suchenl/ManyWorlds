#!/usr/bin/env python
"""Resident VLM planner canary (Todo 00 section 5).

Checks /health, a repeated identical request (second must be a cache hit),
scene / object+aperture / appearance image plans, and that every response
parses into SemanticPlan through HTTPVLMPlannerClient.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

from manyworlds.production.planner import HTTPVLMPlannerClient
from manyworlds.production.types import ProductionMode, ProductionRequest, ReferenceAsset, ReferenceRole


def _request(mode: str, role: str, image: str, **kw) -> ProductionRequest:
    return ProductionRequest(
        mode=ProductionMode(mode),
        source_action="robocasa_OpenSingleDoor_demo_0",
        embodiment_id="franka-panda-robocasa",
        visual_action="<visual_action>",
        camera={"id": "robot0_agentview_left"},
        references=[ReferenceAsset(path=image, role=ReferenceRole(role), media_type="image", description=f"target {role}")],
        task_text="open the cabinet door",
        action_text="reach, grasp handle, pull door open",
        **kw,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--planner-url", required=True)
    p.add_argument("--scene-image", required=True)
    p.add_argument("--object-image", required=True)
    p.add_argument("--appearance-image", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(args.planner_url.rstrip("/") + "/health", timeout=30) as r:
        health = json.loads(r.read().decode())
    client = HTTPVLMPlannerClient(args.planner_url)

    cases = {
        "scene": _request("scene_rebirth", "scene", args.scene_image, scene_spec={"description": "target kitchen"}),
        "object_aperture": _request(
            "object_rebirth", "object", args.object_image, measured_aperture_m=[0.08] * 20 + [0.045] * 20
        ),
        "appearance": _request("appearance_transfer", "appearance", args.appearance_image),
    }
    report: dict = {"health": health, "cases": {}}
    for name, req in cases.items():
        rec = {}
        for attempt in ("first", "repeat") if name == "scene" else ("first",):
            t0 = time.time()
            try:
                plan = client.plan(req)
                rec[attempt] = {"ok": True, "elapsed_sec": round(time.time() - t0, 2), "plan": asdict(plan)}
            except Exception as exc:
                rec[attempt] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["cases"][name] = rec
        print(json.dumps({name: {k: v["ok"] for k, v in rec.items()}}), flush=True)
    if "repeat" in report["cases"]["scene"] and report["cases"]["scene"]["repeat"].get("ok"):
        notes = report["cases"]["scene"]["repeat"]["plan"].get("notes") or {}
        report["repeat_cache_hit"] = notes.get("planner_cache_hit")
    (out / "planner_canary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
