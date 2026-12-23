"""Offline unit tests for ``src.config``."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.config as config_pkg
from src.config import (
    CLUSTERING_ONLY_KEYS,
    DEPRECATED_CONFIG_KEYS,
    TRAINING_ONLY_KEYS,
    ConfigError,
    defaults,
    load_clustering_config,
    load_training_config,
    load_yaml_config,
    merge_stage_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfigLoaders:
    """Verify stage-aware YAML loading and validation."""

    @pytest.mark.unit
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """Missing YAML files raise ``ConfigError``."""
        with pytest.raises(ConfigError, match="not found"):
            load_yaml_config(tmp_path / "missing.yaml")

    @pytest.mark.unit
    def test_non_mapping_yaml_raises(self, tmp_path: Path) -> None:
        """Non-dict YAML payloads raise ``ConfigError``."""
        bad = tmp_path / "list.yaml"
        bad.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            load_yaml_config(bad)

    @pytest.mark.unit
    def test_deprecated_key_rejected(self, tmp_path: Path) -> None:
        """Deprecated keys such as ``save_all_clusters`` raise ``ConfigError``."""
        bad = tmp_path / "deprecated.yaml"
        bad.write_text("save_all_clusters: false\nseed: 3\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="Deprecated"):
            load_yaml_config(bad)

    @pytest.mark.unit
    def test_training_config_rejects_clustering_keys(self, tmp_path: Path) -> None:
        """Stage 1 training configs must not embed Stage 2 clustering keys."""
        bad = tmp_path / "mixed_train.yaml"
        bad.write_text("model_name: resnet50\nreducer_trials: 50\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="Clustering key"):
            load_training_config(bad)

    @pytest.mark.unit
    def test_clustering_config_rejects_training_keys(self, tmp_path: Path) -> None:
        """Stage 2 clustering configs must not embed Stage 1 training keys."""
        bad = tmp_path / "mixed_cluster.yaml"
        bad.write_text("reducer_trials: 50\nbatch_size: 64\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="Training key"):
            load_clustering_config(bad)

    @pytest.mark.unit
    def test_merge_stage_configs_strips_deprecated_keys(self) -> None:
        """Merging strips deprecated keys and lets clustering override."""
        merged = merge_stage_configs(
            {
                "model_name": "resnet50",
                "seed": 3,
                "save_all_clusters": True,
                "reducer_trials": 5,
            },
            {"reducer_trials": 50, "clustering_methods": ["dbscan"]},
        )
        assert "save_all_clusters" not in merged
        assert merged["model_name"] == "resnet50"
        assert merged["reducer_trials"] == 50
        assert merged["clustering_methods"] == ["dbscan"]


class TestRepositoryConfigs:
    """Validate every checked-in YAML configuration file."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "yaml_path",
        sorted((REPO_ROOT / "configs" / "training").glob("*.yaml")),
        ids=lambda p: p.name,
    )
    def test_training_yaml_files_valid(self, yaml_path: Path) -> None:
        """All ``configs/training/*.yaml`` pass Stage 1 validation."""
        cfg = load_training_config(yaml_path)
        assert "model_name" in cfg
        assert "objective" in cfg
        assert not (set(cfg) & CLUSTERING_ONLY_KEYS)
        assert not (set(cfg) & DEPRECATED_CONFIG_KEYS)

    @pytest.mark.unit
    def test_clustering_yaml_valid(self) -> None:
        """``configs/clustering.yaml`` passes Stage 2 validation."""
        cfg = load_clustering_config(REPO_ROOT / "configs" / "clustering.yaml")
        assert "reducer_methods" in cfg
        assert "clustering_methods" in cfg
        assert not (set(cfg) & TRAINING_ONLY_KEYS)
        assert not (set(cfg) & DEPRECATED_CONFIG_KEYS)


class TestConfigExports:
    """Verify clean ``src.config`` module boundary."""

    @pytest.mark.unit
    def test_package_exports_and_boundary(self) -> None:
        """Exports config utilities and excludes misplaced transform symbols."""
        assert hasattr(defaults, "DEFAULT_CLUSTERING_METHODS")
        assert hasattr(defaults, "DEFAULT_REDUCER_METHODS")
        for symbol in (
            "ConfigError",
            "defaults",
            "load_clustering_config",
            "load_training_config",
            "load_yaml_config",
            "merge_stage_configs",
        ):
            assert hasattr(config_pkg, symbol)
        assert not hasattr(config_pkg, "TransformConfig")
        assert not hasattr(config_pkg, "create_standard_transform")
