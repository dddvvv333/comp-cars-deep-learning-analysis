"""Configuration package for the CompCars project.

Exports project-wide defaults and stage-aware YAML configuration loaders.
"""

from __future__ import annotations

from . import defaults
from .loader import (
    CLUSTERING_ONLY_KEYS,
    DEPRECATED_CONFIG_KEYS,
    TRAINING_ONLY_KEYS,
    ConfigError,
    load_clustering_config,
    load_training_config,
    load_yaml_config,
    merge_stage_configs,
)
from .schemas import ClusteringConfig, TrainingConfig, apply_config_overrides

__all__ = [
    "CLUSTERING_ONLY_KEYS",
    "DEPRECATED_CONFIG_KEYS",
    "TRAINING_ONLY_KEYS",
    "ClusteringConfig",
    "ConfigError",
    "TrainingConfig",
    "apply_config_overrides",
    "defaults",
    "load_clustering_config",
    "load_training_config",
    "load_yaml_config",
    "merge_stage_configs",
]

__version__ = "3.2.0"
__author__ = "Diego Vega"
