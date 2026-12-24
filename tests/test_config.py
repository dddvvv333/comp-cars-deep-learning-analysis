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
        assert "model_name" in cfg or (
            "cnn_model_name" in cfg and "transformer_model_name" in cfg
        )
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
            "ClusteringConfig",
            "ConfigError",
            "TrainingConfig",
            "apply_config_overrides",
            "defaults",
            "load_clustering_config",
            "load_training_config",
            "load_yaml_config",
            "merge_stage_configs",
        ):
            assert hasattr(config_pkg, symbol)
        assert not hasattr(config_pkg, "TransformConfig")
        assert not hasattr(config_pkg, "create_standard_transform")


class TestConfigSchemasAndOverrides:
    """Validate typed schemas and ``--override`` parsing."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "yaml_path",
        sorted((REPO_ROOT / "configs" / "training").glob("*.yaml")),
        ids=lambda p: p.name,
    )
    def test_training_schema_accepts_repo_yamls(self, yaml_path: Path) -> None:
        """All checked-in training YAMLs pass ``TrainingConfig`` validation."""
        raw = load_training_config(yaml_path)
        schema = config_pkg.TrainingConfig.from_dict(raw)
        if "model_name" in raw:
            assert schema.to_dict()["model_name"] == raw["model_name"]
        else:
            assert schema.cnn_model_name == raw["cnn_model_name"]
            assert schema.transformer_model_name == raw["transformer_model_name"]

    @pytest.mark.unit
    def test_clustering_schema_accepts_repo_yaml(self) -> None:
        """``configs/clustering.yaml`` passes ``ClusteringConfig`` validation."""
        raw = load_clustering_config(REPO_ROOT / "configs" / "clustering.yaml")
        schema = config_pkg.ClusteringConfig.from_dict(raw)
        assert schema.to_dict()["reducer_methods"] == raw["reducer_methods"]

    @pytest.mark.unit
    def test_schema_validation_errors_and_overrides(self) -> None:
        """Rejects invalid overrides and invalid schema field values."""
        updated = config_pkg.apply_config_overrides(
            {"batch_size": 16}, ["batch_size=32", "compile_model=true"]
        )
        assert updated == {"batch_size": 32, "compile_model": True}

        with pytest.raises(config_pkg.ConfigError, match="key=value"):
            config_pkg.apply_config_overrides({}, ["missing_equals"])
        with pytest.raises(config_pkg.ConfigError, match="empty"):
            config_pkg.apply_config_overrides({}, ["=123"])

        with pytest.raises(config_pkg.ConfigError, match="1.0"):
            config_pkg.TrainingConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.1)
        with pytest.raises(config_pkg.ConfigError, match="batch_size"):
            config_pkg.TrainingConfig(batch_size=0)
        with pytest.raises(config_pkg.ConfigError, match="amp_dtype"):
            config_pkg.TrainingConfig(amp_dtype="fp8")
        with pytest.raises(config_pkg.ConfigError, match="reducer_methods"):
            config_pkg.ClusteringConfig(reducer_methods=["invalid"])
        with pytest.raises(config_pkg.ConfigError, match="clustering_methods"):
            config_pkg.ClusteringConfig(clustering_methods=["kmeans"])
        with pytest.raises(config_pkg.ConfigError, match="optuna_n_jobs"):
            config_pkg.ClusteringConfig(optuna_n_jobs=0)

    @pytest.mark.unit
    def test_schema_model_validate_and_json_schema(self) -> None:
        """Exposes Pydantic-like model_validate and JSON Schema Draft 2020-12."""
        t_cfg = config_pkg.TrainingConfig.model_validate({"batch_size": 16})
        assert t_cfg.batch_size == 16
        t_schema = config_pkg.TrainingConfig.to_json_schema()
        assert t_schema["title"] == "TrainingConfig"
        assert t_schema["type"] == "object"
        assert t_schema["properties"]["batch_size"]["minimum"] == 1
        assert "objective" in t_schema["properties"]

        c_cfg = config_pkg.ClusteringConfig.model_validate({"reducer_trials": 5})
        assert c_cfg.reducer_trials == 5
        c_schema = config_pkg.ClusteringConfig.to_json_schema()
        assert c_schema["title"] == "ClusteringConfig"
        assert c_schema["properties"]["reducer_methods"]["items"]["type"] == "string"
        assert c_schema["properties"]["optuna_n_jobs"]["minimum"] == 1

        # v3.2.0 fields (#9 and #10)
        assert t_cfg.split_strategy == "stratified"
        assert t_cfg.dynamic_train_pairing is True
        assert t_cfg.extract_test_embeddings is True
        assert t_schema["properties"]["split_strategy"]["enum"] == [
            "global",
            "stratified",
        ]
        assert c_cfg.evaluate_test is True
        assert "evaluate_test" in c_schema["properties"]
        with pytest.raises(config_pkg.ConfigError, match="split_strategy"):
            config_pkg.TrainingConfig(split_strategy="random")

        # v4.0 Phase 1 validation
        with pytest.raises(config_pkg.ConfigError, match="fusion_type"):
            config_pkg.TrainingConfig(fusion_type="invalid")
        with pytest.raises(config_pkg.ConfigError, match="fusion_dim"):
            config_pkg.TrainingConfig(fusion_dim=0)
        with pytest.raises(config_pkg.ConfigError, match="pooling"):
            config_pkg.TrainingConfig(pooling="max")
        with pytest.raises(config_pkg.ConfigError, match="lora_backend"):
            config_pkg.TrainingConfig(lora_backend="qlora")
        with pytest.raises(config_pkg.ConfigError, match="lora_r"):
            config_pkg.TrainingConfig(lora_r=0)
        with pytest.raises(config_pkg.ConfigError, match="multimodal_loss"):
            config_pkg.TrainingConfig(multimodal_loss="infonce")
        with pytest.raises(config_pkg.ConfigError, match="embedding_mode"):
            config_pkg.TrainingConfig(embedding_mode="invalid")
        with pytest.raises(config_pkg.ConfigError, match="grad_accum_steps"):
            config_pkg.TrainingConfig(grad_accum_steps=0)
        with pytest.raises(config_pkg.ConfigError, match="auxiliary_metric_weight"):
            config_pkg.TrainingConfig(auxiliary_metric_weight=-0.5)
