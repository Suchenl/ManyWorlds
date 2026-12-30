"""UniRobo-Bench generator adapters: one Generator per (model, track) run in configs/bench/models_v1.json."""
from __future__ import annotations

import importlib
from typing import Any

from .base import EditedFirstFrame, Generator, HttpClient, MissingInput, Unsupported, load_models_config

ADAPTERS = {
    "h3": "manyworlds.bench.models.h3:H3Generator",
    "wan_vace": "manyworlds.bench.models.wan:VaceGenerator",
    "wan_animate2": "manyworlds.bench.models.wan:Animate2Generator",
    "cosmos_transfer": "manyworlds.bench.models.cosmos:CosmosTransferGenerator",
    "robotransfer": "manyworlds.bench.models.robotransfer:RoboTransferGenerator",
    "anchordream": "manyworlds.bench.models.cosmos:AnchorDreamGenerator",
    "cosmos_predict2_base": "manyworlds.bench.models.cosmos:CosmosPredict2BaseGenerator",
    "cosmos_predict25": "manyworlds.bench.models.cosmos:CosmosPredict25Generator",
}

# GPU-side backends served by manyworlds.bench.models.server (module:Class).
BACKENDS = {
    "wan_vace": "manyworlds.bench.models.wan:WanVaceBackend",
    "wan_animate2": "manyworlds.bench.models.wan:WanAnimate2Backend",
    "qwen_image_edit": "manyworlds.bench.models.image_edit:QwenImageEditBackend",
    "cosmos_transfer": "manyworlds.bench.models.cosmos:CosmosTransferBackend",
    "robotransfer": "manyworlds.bench.models.robotransfer:RoboTransferBackend",
    "anchordream": "manyworlds.bench.models.cosmos:AnchorDreamBackend",
    "cosmos_predict2_base": "manyworlds.bench.models.cosmos:CosmosPredict2BaseBackend",
    "cosmos_predict25": "manyworlds.bench.models.cosmos:CosmosPredict25Backend",
}


def load_symbol(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def make_generator(run: str, config: dict[str, Any] | None = None, **kwargs: Any) -> Generator:
    config = config or load_models_config()
    cfg = config["runs"][run]
    cls = load_symbol(ADAPTERS[cfg["adapter"]])
    return cls(run, cfg, config["prompts"], config_version=config.get("version", "models_v1"), **kwargs)


__all__ = ["ADAPTERS", "BACKENDS", "EditedFirstFrame", "Generator", "HttpClient", "MissingInput", "Unsupported",
           "load_models_config", "load_symbol", "make_generator"]
