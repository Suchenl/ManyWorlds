#!/usr/bin/env python
"""Resident semantic VLM service for ManyWorlds.

This service is separate from H3. One resident multimodal model exposes two
strictly separated logical roles: semantic planning and semantic verification.
Neither role may invent executable robot actions or override deterministic
geometry/action-fidelity checks.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from manyworlds.production.planner_audit import PlannerAuditStore
from manyworlds.production.semantic_provider import (
    SemanticProviderConfig,
    complete_multimodal,
)


class PlanRequest(BaseModel):
    mode: str
    embodiment_id: str
    task_text: str = ""
    action_text: str = ""
    user_instruction: str = ""
    scene_spec: dict[str, Any] = Field(default_factory=dict)
    references: list[dict[str, Any]] = Field(default_factory=list)
    measured_aperture_m: list[float] | None = None
    target_camera: Any | None = None
    transform_spec: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerifyRequest(BaseModel):
    mode: str
    semantic_plan: dict[str, Any] = Field(default_factory=dict)
    references: list[dict[str, Any]] = Field(default_factory=list)
    visual_action_frames: list[str] = Field(default_factory=list)
    candidate_frames: list[str] = Field(default_factory=list)
    deterministic_summary: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _data_uri(path: str) -> str:
    p = Path(path)
    data = p.read_bytes()
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _system_prompt() -> str:
    return """You are the semantic planner inside ManyWorlds.
You DO NOT generate robot actions. The executable source action, robot calibration,
and deterministic resolver/compiler are authoritative for metric geometry. Parse
unstructured scene/object/appearance references into auditable semantic constraints.

Return exactly one JSON object with keys:
mode, task_summary, action_summary, scene_description, object_description,
object_width_m, object_width_source, object_size_class, grasp_axis,
grasp_affordance, gripper_directive, target_aperture_m,
camera_instruction, appearance_instruction, preserve, allowed_deviations,
forbidden, planner_provenance, confidence, notes.

gripper_directive must be one of:
preserve, contact_adapt, fixed_aperture, auto_compatible_object.

Rules:
1. Never change the requested production mode.
2. Arm/wrist/body trajectory from the executable source action is preserved unless
   mode=trajectory_derived, where only transform_spec may change it.
3. Scene references define scene appearance/layout only.
4. Object references define object identity/appearance; it exists from frame 0.
5. Appearance references change surface color/material/texture only, never topology,
   link dimensions, kinematics, collision geometry, camera, or action.
6. In camera_transfer/multiview_set the target Visual Action defines target camera;
   anchor video supplies scene/object identity and appearance only.
7. measured_aperture_m is metric robot ground truth when supplied.
8. A reference image without trusted metric scale does NOT justify an exact
   object_width_m. Return object_width_m=null; populate object_size_class,
   grasp_axis, grasp_affordance, and uncertainty instead. Only trusted reference
   metadata with physical dimensions may supply exact metric object width.
9. contact_adapt may affect only contact-sensitive gripper aperture, never arm/wrist.
10. target_aperture_m MUST be null. The deterministic resolver owns every numeric
   aperture/hand-joint target, even when trusted metric metadata is available.
11. Forbid extra robots, spawning, teleportation, gross interpenetration, and copying
   camera/robot geometry from the wrong reference.
"""


def _content(req: PlanRequest) -> list[dict[str, Any]]:
    # Keep the VLM on the problem it is good at: semantic interpretation.
    # Numeric robot geometry, camera matrices, and transform parameters stay in
    # the deterministic resolver and are intentionally not serialized here.
    summary = {
        "mode": req.mode,
        "embodiment_id": req.embodiment_id,
        "task_text": req.task_text,
        "action_text": req.action_text,
        "user_instruction": req.user_instruction,
        "scene_spec": req.scene_spec,
        "has_trusted_metric_aperture": req.measured_aperture_m is not None,
        "target_camera_is_explicit": req.target_camera is not None,
        "trajectory_transform_is_explicit": bool(req.transform_spec),
        "semantic_hints": dict(req.metadata.get("semantic_hints") or {}),
        "references": [
            {k: v for k, v in x.items() if k != "path"} for x in req.references
        ],
    }
    out: list[dict[str, Any]] = [
        {"type": "text", "text": "Plan this production request:\n" + json.dumps(summary, ensure_ascii=False)}
    ]
    for ref in req.references:
        if ref.get("media_type", "image") != "image":
            continue
        path = str(ref.get("path", ""))
        if not path:
            continue
        out.append({
            "type": "text",
            "text": (
                f"Reference role={ref.get('role')} description={ref.get('description', '')} "
                f"metadata={json.dumps(ref.get('metadata') or {}, ensure_ascii=False)}"
            ),
        })
        out.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})
    return out


def _object_swap_content(req: PlanRequest) -> list[dict[str, Any]]:
    """mode=object_swap (bench edit family "object", strong): user_instruction = old object name."""
    from manyworlds.bench.object_family import swap_user_text

    out: list[dict[str, Any]] = [
        {"type": "text", "text": swap_user_text(req.user_instruction, req.task_text)}
    ]
    for ref in req.references:
        if ref.get("path"):
            out.append({"type": "text", "text": f"Frame: {ref.get('role')}"})
            out.append({"type": "image_url", "image_url": {"url": _data_uri(str(ref["path"]))}})
    return out


def _scene_adapt_content(req: PlanRequest) -> list[dict[str, Any]]:
    """mode=scene_adapt (dataset requests): user_instruction = library request text, metadata = family/variant."""
    from manyworlds.dataset.requests import scene_adapt_user_text

    out: list[dict[str, Any]] = [{"type": "text", "text": scene_adapt_user_text(req.model_dump())}]
    for ref in req.references:
        if ref.get("path"):
            out.append({"type": "text", "text": f"Frame: {ref.get('role')}"})
            out.append({"type": "image_url", "image_url": {"url": _data_uri(str(ref["path"]))}})
    return out


def _verify_system_prompt() -> str:
    return """You are the semantic verifier inside ManyWorlds.
You judge only semantic interaction validity and mode/reference fidelity.
Deterministic robot geometry and action-fidelity measurements are authoritative.

Return exactly one JSON object with keys:
interaction_score, reference_score, visual_quality_score, semantic_pass,
failure_tags, evidence, notes.

All scores are numbers in [0,1]. failure_tags and evidence are JSON arrays.

Rules:
1. Treat the supplied SemanticPlan as frozen intent; do not rewrite it.
2. Do not infer millimeter dimensions, joint angles, or camera calibration from pixels.
3. Never override a deterministic hard failure.
4. Check object permanence, contact-before-motion, grasp/release ordering,
   duplicated robot parts, obvious interpenetration, scene/object/appearance
   identity, and mode-specific reference fidelity.
5. The compiled Visual Action frames are robot-motion/camera context, not a
   photorealism target. Candidate frames are the stochastic output being judged.
6. Be conservative: uncertain evidence lowers the relevant score and is recorded.
"""


def _verify_content(req: VerifyRequest) -> list[dict[str, Any]]:
    summary = {
        "mode": req.mode,
        "semantic_plan": req.semantic_plan,
        "deterministic_summary": req.deterministic_summary,
        "metadata": req.metadata,
        "references": [
            {k: v for k, v in x.items() if k != "path"} for x in req.references
        ],
    }
    out: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": "Verify this generated candidate against the frozen plan:\n"
            + json.dumps(summary, ensure_ascii=False),
        }
    ]
    for ref in req.references:
        if ref.get("media_type", "image") != "image":
            continue
        path = str(ref.get("path", ""))
        if not path:
            continue
        out.append({
            "type": "text",
            "text": (
                f"REFERENCE role={ref.get('role')} description={ref.get('description', '')}"
            ),
        })
        out.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})
    for i, path in enumerate(req.visual_action_frames):
        out.append({"type": "text", "text": f"COMPILED_VISUAL_ACTION_FRAME {i}"})
        out.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})
    for i, path in enumerate(req.candidate_frames):
        out.append({"type": "text", "text": f"GENERATED_CANDIDATE_FRAME {i}"})
        out.append({"type": "image_url", "image_url": {"url": _data_uri(path)}})
    return out


def _extract_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def create_app(
    *,
    provider_config: SemanticProviderConfig,
    audit_dir: str,
    verifier_provider_config: SemanticProviderConfig | None = None,
) -> FastAPI:
    planner_provider = provider_config
    verifier_provider = verifier_provider_config or provider_config
    app = FastAPI(title="ManyWorlds resident semantic VLM")
    audit = PlannerAuditStore(audit_dir)
    verifier_audit = PlannerAuditStore(Path(audit_dir).parent / "semantic_verifier")

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "planner_provider": planner_provider.name,
            "planner_provider_kind": planner_provider.kind,
            "planner_model": planner_provider.model,
            "verifier_provider": verifier_provider.name,
            "verifier_provider_kind": verifier_provider.kind,
            "verifier_model": verifier_provider.model,
            "planner_audit_dir": str(audit.root),
            "verifier_audit_dir": str(verifier_audit.root),
            "roles": ["plan", "verify"],
        }

    @app.post("/v1/plan")
    def plan(req: PlanRequest):
        request_payload = {
            "provider": planner_provider.name,
            "role": "plan",
            **req.model_dump(),
        }
        request_id, cached = audit.lookup(request_payload)
        if cached is not None:
            cached.setdefault("notes", {})["planner_cache_hit"] = True
            cached["notes"]["planner_request_id"] = request_id
            return cached

        started = audit.begin(request_id, request_payload)
        swap = req.mode == "object_swap"
        try:
            if req.mode == "scene_adapt":
                from manyworlds.dataset.requests import SCENE_ADAPT_SYSTEM_PROMPT

                text, result = complete_multimodal(
                    planner_provider,
                    system=SCENE_ADAPT_SYSTEM_PROMPT,
                    content=_scene_adapt_content(req),
                )
                text = re.sub(r"^.*</think>", "", text, flags=re.S)
            elif swap:
                from manyworlds.bench.object_family import SWAP_SYSTEM_PROMPT

                text, result = complete_multimodal(
                    planner_provider,
                    system=SWAP_SYSTEM_PROMPT,
                    content=_object_swap_content(req),
                )
                text = re.sub(r"^.*</think>", "", text, flags=re.S)
            else:
                text, result = complete_multimodal(
                    planner_provider,
                    system=_system_prompt(),
                    content=_content(req),
                )
            out = _extract_json(text)
        except Exception as exc:
            audit.failure(request_id, error=exc, started=started)
            raise HTTPException(
                status_code=502,
                detail=f"planner backend failed ({planner_provider.name}): {exc}",
            )

        out["mode"] = req.mode
        if req.mode == "scene_adapt":
            from manyworlds.dataset.requests import recheck_adapt

            md = req.metadata
            _, why = recheck_adapt(out, str(md.get("family")), str(md.get("variant")), md.get("old_object"),
                                   md.get("hidden_arm"))
            out["recheck"] = {"pass": not why, "reasons": why}
        out.setdefault(
            "planner_provenance",
            f"resident_vlm:{planner_provider.name}:{planner_provider.model}",
        )
        raw_notes = out.get("notes") or {}
        # VLMs sometimes return notes as free text or a list instead of an object.
        notes = dict(raw_notes) if isinstance(raw_notes, dict) else {"model_notes": raw_notes}
        notes.update(
            {
                "planner_request_id": request_id,
                "planner_cache_hit": False,
                "planner_provider": planner_provider.name,
                "planner_model": planner_provider.model,
            }
        )
        out["notes"] = notes
        audit.success(
            request_id,
            plan=out,
            upstream_response=result,
            started=started,
            model=planner_provider.model,
            upstream=planner_provider.resolved_base_url(),
        )
        return out

    @app.post("/v1/verify")
    def verify(req: VerifyRequest):
        request_payload = {
            "provider": verifier_provider.name,
            "role": "verify",
            **req.model_dump(),
        }
        request_id, cached = verifier_audit.lookup(request_payload)
        if cached is not None:
            raw_notes = cached.get("notes") or {}
            notes = dict(raw_notes) if isinstance(raw_notes, dict) else {"model_notes": raw_notes}
            notes.update(
                {
                    "verifier_cache_hit": True,
                    "verifier_request_id": request_id,
                }
            )
            cached["notes"] = notes
            return cached

        started = verifier_audit.begin(request_id, request_payload)
        try:
            text, result = complete_multimodal(
                verifier_provider,
                system=_verify_system_prompt(),
                content=_verify_content(req),
            )
            out = _extract_json(text)
        except Exception as exc:
            verifier_audit.failure(request_id, error=exc, started=started)
            raise HTTPException(
                status_code=502,
                detail=f"verifier backend failed ({verifier_provider.name}): {exc}",
            )

        for key in ("interaction_score", "reference_score", "visual_quality_score"):
            value = float(out.get(key, 0.0))
            out[key] = max(0.0, min(1.0, value))
        out["semantic_pass"] = bool(out.get("semantic_pass", False))
        out["failure_tags"] = list(out.get("failure_tags") or [])
        out["evidence"] = list(out.get("evidence") or [])
        if req.deterministic_summary.get("hard_fail"):
            out["semantic_pass"] = False
            if "deterministic_hard_fail" not in out["failure_tags"]:
                out["failure_tags"].append("deterministic_hard_fail")

        raw_notes = out.get("notes") or {}
        notes = dict(raw_notes) if isinstance(raw_notes, dict) else {"model_notes": raw_notes}
        notes.update(
            {
                "verifier_request_id": request_id,
                "verifier_cache_hit": False,
                "verifier_provider": verifier_provider.name,
                "verifier_model": verifier_provider.model,
            }
        )
        out["notes"] = notes
        verifier_audit.success(
            request_id,
            plan=out,
            upstream_response=result,
            started=started,
            model=verifier_provider.model,
            upstream=verifier_provider.resolved_base_url(),
        )
        return out

    return app
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8110)
    p.add_argument(
        "--provider-config",
        default="configs/semantic_models/minimax_m3_local.json",
        help="Backward-compatible default for both semantic roles",
    )
    p.add_argument(
        "--planner-provider-config",
        default="",
        help="Optional provider config for /v1/plan",
    )
    p.add_argument(
        "--verifier-provider-config",
        default="",
        help="Optional independent provider config for /v1/verify",
    )
    p.add_argument("--audit-dir", default="runs/semantic_planner")
    args = p.parse_args()

    planner_provider = SemanticProviderConfig.from_json(
        args.planner_provider_config or args.provider_config
    )
    verifier_provider = SemanticProviderConfig.from_json(
        args.verifier_provider_config or args.provider_config
    )
    import uvicorn

    uvicorn.run(
        create_app(
            provider_config=planner_provider,
            verifier_provider_config=verifier_provider,
            audit_dir=args.audit_dir,
        ),
        host=args.host,
        port=args.port,
        log_level="info",
        timeout_keep_alive=3600,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
