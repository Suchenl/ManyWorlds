"""Experiment harness for the action-preserving augmentation paper."""

from .manifest import (
    ExperimentManifest,
    ExperimentCase,
    BackboneConfig,
    GenerationConfig,
    load_manifest,
    validate_manifest,
)
from .analysis import analyze_score_records, load_score_records

__all__ = [
    "ExperimentManifest",
    "ExperimentCase",
    "BackboneConfig",
    "GenerationConfig",
    "load_manifest",
    "validate_manifest",
    "analyze_score_records",
    "load_score_records",
]
