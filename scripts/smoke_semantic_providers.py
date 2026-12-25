#!/usr/bin/env python
"""Multimodal smoke for every UniRobo semantic provider config.

Examples:
  python scripts/smoke_semantic_providers.py --list
  python scripts/smoke_semantic_providers.py --provider minimax_m3_local
  python scripts/smoke_semantic_providers.py --configured
  python scripts/smoke_semantic_providers.py --all

The probe sends a tiny red image and requires a textual response. It is a
transport/capability smoke, not a model-quality benchmark.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path

from manyworlds.production.semantic_provider import (
    SemanticProviderConfig,
    complete_multimodal,
)

CONFIG_ROOT = Path("configs/semantic_models")

# 8x8 red PNG, generated once so the smoke has no Pillow dependency.
RED_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAADED76LAAAAFElEQVR4nGP8z4AdMOAQ"
    "G0Y1AABfAQEP0PKuAAAAAElFTkSuQmCC"
)


def _configs() -> dict[str, SemanticProviderConfig]:
    return {
        p.stem: SemanticProviderConfig.from_json(p)
        for p in sorted(CONFIG_ROOT.glob("*.json"))
    }


def _configured(cfg: SemanticProviderConfig) -> tuple[bool, str]:
    if cfg.base_url_env and not os.getenv(cfg.base_url_env) and not cfg.base_url:
        return False, f"missing {cfg.base_url_env}"
    if cfg.api_key_env and not cfg.api_key_optional and not os.getenv(cfg.api_key_env):
        return False, f"missing {cfg.api_key_env}"
    return True, "configured"


def _probe(cfg: SemanticProviderConfig) -> dict[str, object]:
    ok, reason = _configured(cfg)
    if not ok:
        return {"provider": cfg.name, "status": "skipped", "reason": reason}
    data_uri = "data:image/png;base64," + RED_PNG_B64
    system = (
        "You are a multimodal transport smoke test. Inspect the image. "
        "Reply with one short JSON object only."
    )
    content = [
        {
            "type": "text",
            "text": (
                'What is the dominant image color? Return exactly a JSON object '
                'with key "dominant_color".'
            ),
        },
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]
    try:
        text, _ = complete_multimodal(cfg, system=system, content=content)
    except Exception as exc:
        return {
            "provider": cfg.name,
            "model": cfg.model,
            "kind": cfg.kind,
            "status": "failed",
            "error": repr(exc),
        }
    lower = text.lower()
    return {
        "provider": cfg.name,
        "model": cfg.model,
        "kind": cfg.kind,
        "status": "pass" if "red" in lower else "response_without_red",
        "response": text[:500],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", action="append", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--configured", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    configs = _configs()
    if args.list:
        for name, cfg in configs.items():
            ok, reason = _configured(cfg)
            print(json.dumps({
                "provider": name,
                "kind": cfg.kind,
                "model": cfg.model,
                "configured": ok,
                "reason": reason,
            }, ensure_ascii=False))
        return 0

    if args.provider:
        missing = sorted(set(args.provider) - set(configs))
        if missing:
            p.error("unknown provider(s): " + ", ".join(missing))
        names = args.provider
    elif args.all or args.configured:
        names = list(configs)
    else:
        p.error("choose --provider, --configured, --all, or --list")

    failed = False
    for name in names:
        cfg = configs[name]
        ok, _ = _configured(cfg)
        if args.configured and not ok:
            continue
        result = _probe(cfg)
        print(json.dumps(result, ensure_ascii=False))
        if result["status"] in {"failed", "response_without_red"}:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
