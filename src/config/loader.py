"""Stage-aware YAML configuration loaders and validators.

Enforces clean separation between Stage 1 (GPU training and embedding
extraction) and Stage 2 (CPU dimensionality reduction and clustering) YAML files
while rejecting deprecated configuration keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import yaml

__all__ = [
    "CLUSTERING_ONLY_KEYS",
    "DEPRECATED_CONFIG_KEYS",
    "TRAINING_ONLY_KEYS",
    "ConfigError",
    "load_clustering_config",
    "load_training_config",
    "load_yaml_config",
    "merge_stage_configs",
]

DEPRECATED_CONFIG_KEYS: Final[frozenset[str]] = frozenset({"save_all_clusters"})

CLUSTERING_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "reducer_trials",
        "reducer_methods",
        "clustering_trials",
        "clustering_methods",
        "n_jobs",
        "use_incremental",
        "reducer_batch_size",
        "generate_visualizations",
        "n_clusters_to_visualize",
        "max_classes_per_cluster_viz",
        "optuna_n_jobs",
        "optuna_storage",
    }
)

TRAINING_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "model_type",
        "model_name",
        "weights",
        "objective",
        "sampling_strategy",
        "batch_size",
        "p_classes",
        "k_samples",
        "num_workers",
        "pin_memory",
        "device",
        "finetune_epochs",
        "finetune_criterion",
        "finetune_optimizer_type",
        "finetune_backbone_lr",
        "finetune_head_lr",
        "finetune_optimizer_weight_decay",
        "use_scheduler",
        "scheduler_type",
        "warmup_epochs",
        "use_early_stopping",
        "patience",
        "gradient_clip_value",
        "use_amp",
        "amp_dtype",
        "compile_model",
        "clip_finetuning_phases",
    }
)


class ConfigError(Exception):
    """Raised when a configuration file is missing, malformed, or invalid."""


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and reject deprecated keys.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        ConfigError: If the file does not exist, does not parse to a mapping,
            or contains deprecated keys.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as file_handle:
        raw_config = yaml.safe_load(file_handle)

    if not isinstance(raw_config, dict):
        raise ConfigError(
            f"Configuration file must contain a YAML mapping: {config_path}"
        )

    deprecated_present = sorted(set(raw_config) & DEPRECATED_CONFIG_KEYS)
    if deprecated_present:
        raise ConfigError(
            f"Deprecated config key(s) in {config_path}: {deprecated_present}. "
            "Remove them from the YAML file."
        )

    return raw_config


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a Stage 1 (GPU training & extraction) configuration.

    Args:
        path: Path to a training YAML file under ``configs/training/``.

    Returns:
        Validated training configuration dictionary.

    Raises:
        ConfigError: If clustering-only or deprecated keys are present.
    """
    config = load_yaml_config(path)
    misplaced = sorted(set(config) & CLUSTERING_ONLY_KEYS)
    if misplaced:
        raise ConfigError(
            f"Clustering key(s) {misplaced} are not allowed in training config "
            f"'{path}'. Place them in configs/clustering.yaml instead."
        )
    return config


def load_clustering_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a Stage 2 (CPU reduction & clustering) configuration.

    Args:
        path: Path to a clustering YAML file (e.g. ``configs/clustering.yaml``).

    Returns:
        Validated clustering configuration dictionary.

    Raises:
        ConfigError: If training-only or deprecated keys are present.
    """
    config = load_yaml_config(path)
    misplaced = sorted(set(config) & TRAINING_ONLY_KEYS)
    if misplaced:
        raise ConfigError(
            f"Training key(s) {misplaced} are not allowed in clustering config "
            f"'{path}'. Place them in configs/training/*.yaml instead."
        )
    return config


def merge_stage_configs(
    training_config: dict[str, Any],
    clustering_config: dict[str, Any],
) -> dict[str, Any]:
    """Merge Stage 1 metadata with Stage 2 clustering settings.

    Strips deprecated keys that may still exist in legacy Stage 1
    ``config.json`` files while preserving Stage 1 fields needed by downstream
    extraction scripts to join training and clustering records.

    Args:
        training_config: Stage 1 configuration dictionary.
        clustering_config: Stage 2 clustering configuration dictionary.

    Returns:
        Combined dictionary where clustering settings take precedence.
    """
    cleaned_training = {
        key: value
        for key, value in training_config.items()
        if key not in DEPRECATED_CONFIG_KEYS
    }
    return cleaned_training | clustering_config
