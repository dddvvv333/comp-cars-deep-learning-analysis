"""Offline tests for declarative YAML Optuna HPO (Stage 1 & Stage 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest
import yaml

from scripts.pipeline import hpo as hpo_cli
from src.clustering.clustering_analyzer import ClusteringAnalyzer
from src.clustering.dimensionality_reducer import DimensionalityReducer
from src.config.schemas import ClusteringConfig, TrainingConfig
from src.hpo import (
    HPOConfigError,
    apply_dotted_params,
    load_hpo_config,
    sample_search_space,
    validate_search_space,
)
from src.hpo.stage1_hpo import (
    Stage1HPOEngine,
    _build_pruner,
    extract_stage1_objective,
)
from src.hpo.stage2_hpo import run_stage2_hpo

REPO_ROOT = Path(__file__).resolve().parents[1]
HPO_DIR = REPO_ROOT / "configs" / "hpo"


@pytest.mark.unit
@pytest.mark.parametrize(
    "yaml_path", sorted(HPO_DIR.glob("*.yaml")), ids=lambda p: p.name
)
def test_all_checked_in_hpo_configs_validate(yaml_path: Path) -> None:
    """Every YAML under configs/hpo/ passes HPO and stage config schema checks."""
    cfg = load_hpo_config(yaml_path)
    if cfg["stage"] == "stage1":
        TrainingConfig.from_dict(cfg["base_config"])
    else:
        ClusteringConfig.from_dict(cfg["base_config"])


@pytest.mark.unit
def test_search_space_sampling_conditionals_and_dotted_injection() -> None:
    """Supports int/float/logfloat/categorical, when guards, and dotted nesting."""
    space = {
        "finetune_criterion.type": {"type": "categorical", "choices": ["arcface"]},
        "finetune_criterion.margin": {
            "type": "float",
            "low": 0.2,
            "high": 0.6,
            "when": {"finetune_criterion.type": ["arcface", "triplet"]},
        },
        "finetune_criterion.temperature": {
            "type": "logfloat",
            "low": 0.03,
            "high": 0.1,
            "when": {"finetune_criterion.type": "ntxent"},
        },
        "finetune_backbone_lr": {"type": "logfloat", "low": 1e-5, "high": 1e-3},
        "finetune_epochs": {"type": "int", "low": 2, "high": 6, "step": 2},
    }
    validate_search_space(space)

    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    sampled = sample_search_space(
        trial, space, bounds_override={"finetune_epochs": (4, 4)}
    )
    assert sampled["finetune_criterion.type"] == "arcface"
    assert "finetune_criterion.margin" in sampled
    assert "finetune_criterion.temperature" not in sampled
    assert sampled["finetune_epochs"] == 4

    merged = apply_dotted_params({"finetune_criterion": "arcface"}, sampled)
    assert merged["finetune_criterion"]["type"] == "arcface"
    assert (
        merged["finetune_criterion"]["margin"]
        == sampled["finetune_criterion.margin"]
    )


@pytest.mark.unit
def test_search_space_and_hpo_config_validation_errors(tmp_path: Path) -> None:
    """Rejects malformed search spaces, missing files, and bad pruners/metrics."""
    with pytest.raises(HPOConfigError, match="not found"):
        load_hpo_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(HPOConfigError, match="mapping"):
        load_hpo_config(bad_yaml)

    with pytest.raises(HPOConfigError, match="invalid type"):
        validate_search_space({"x": {"type": "gaussian"}})
    with pytest.raises(HPOConfigError, match="choices"):
        validate_search_space({"x": {"type": "categorical", "choices": []}})
    with pytest.raises(HPOConfigError, match="low"):
        validate_search_space({"x": {"type": "int", "low": 10, "high": 2}})
    with pytest.raises(HPOConfigError, match="requires 'low'"):
        validate_search_space({"x": {"type": "float", "low": 1.0}})
    with pytest.raises(HPOConfigError, match="when"):
        validate_search_space(
            {"x": {"type": "int", "low": 1, "high": 2, "when": "bad"}}
        )

    assert isinstance(_build_pruner(None), optuna.pruners.NopPruner)
    assert isinstance(_build_pruner("median"), optuna.pruners.MedianPruner)
    assert isinstance(
        _build_pruner({"type": "hyperband"}), optuna.pruners.HyperbandPruner
    )
    with pytest.raises(HPOConfigError, match="Unsupported pruner"):
        _build_pruner("bad")

    composite = extract_stage1_objective(
        {"val_recall@1": 40, "val_recall@5": 80}, "composite_recall"
    )
    assert composite == 60.0
    assert extract_stage1_objective({"recall@1": 55.0}, "val_recall@1") == 55.0
    with pytest.raises(HPOConfigError, match="Unsupported objective_metric"):
        extract_stage1_objective({}, "bad")
    with pytest.raises(HPOConfigError, match="not found"):
        extract_stage1_objective({}, "val_recall@1")


@pytest.mark.unit
def test_stage1_hpo_engine_runs_prunes_logs_mlflow_and_exports_best_config(
    tmp_path: Path,
    synthetic_dataset_df: pd.DataFrame,
) -> None:
    """Runs 2 Stage 1 trials, logs to SQLite MLflow, exports best_config.yaml."""
    call_counter = {"n": 0}

    class _FakePipe:
        def __init__(
            self, cfg: dict[str, Any], df: pd.DataFrame, experiment_name: str
        ) -> None:
            self.cfg = cfg
            self.model = None

        def create_dataset(self) -> None:
            pass

        def create_model(self) -> None:
            pass

        def run_finetuning(self, epoch_callback: Any = None) -> dict[str, Any]:
            call_counter["n"] += 1
            loss_type = self.cfg.get("finetune_criterion", {}).get("type")
            score = 0.7 if loss_type == "ntxent" else 0.9
            if epoch_callback is not None:
                epoch_callback(0, {"val_recall@1": score * 100.0, "val_recall@5": 95.0})
            return {"train_loss": [0.2]}

    hpo_cfg = {
        "study_name": "unit_s1_study",
        "stage": "stage1",
        "direction": "maximize",
        "objective_metric": "composite_recall",
        "n_trials": 2,
        "pruner": "none",
        "base_config": {
            "model_name": "resnet50",
            "objective": "metric_learning",
            "seed": 333,
        },
        "search_space": {
            "finetune_criterion.type": {
                "type": "categorical",
                "choices": ["ntxent", "multisimilarity"],
            },
            "finetune_backbone_lr": {"type": "logfloat", "low": 1e-5, "high": 1e-3},
        },
    }
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    out_dir = tmp_path / "hpo_out"
    engine = Stage1HPOEngine(
        hpo_cfg,
        synthetic_dataset_df,
        output_dir=out_dir,
        pipeline_factory=_FakePipe,  # type: ignore[arg-type]
    )
    summary = engine.run(mlflow_tracking_uri=db_uri)
    assert call_counter["n"] == 2
    assert summary["n_trials_complete"] == 2
    best_yaml = out_dir / "best_config.yaml"
    assert best_yaml.exists()
    assert (out_dir / "hpo_trials.csv").exists()
    assert (out_dir / "hpo_summary.json").exists()

    loaded_best = yaml.safe_load(best_yaml.read_text(encoding="utf-8"))
    TrainingConfig.from_dict(loaded_best)


@pytest.mark.unit
def test_stage2_externalized_yaml_search_spaces_and_runner(tmp_path: Path) -> None:
    """Reducer, analyzer, and run_stage2_hpo honor YAML search spaces."""
    rng = np.random.default_rng(333)
    emb = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.3, size=(12, 8)),
            rng.normal(loc=4.0, scale=0.3, size=(12, 8)),
        ]
    ).astype(np.float32)
    labels = np.array([0] * 12 + [1] * 12, dtype=np.int64)

    reducer = DimensionalityReducer(
        emb,
        labels,
        seed=333,
        optimizer_trials=2,
        available_methods=["pca"],
        search_spaces={"pca": {"n_components": {"type": "int", "low": 2, "high": 50}}},
    )
    red = reducer.reduce("pca")
    assert red.shape[0] == 24
    assert 2 <= reducer.best_params["pca"]["n_components"] <= 7

    clusterer = ClusteringAnalyzer(
        red,
        labels,
        seed=333,
        optimizer_trials=2,
        available_methods=["agglomerative"],
        search_spaces={
            "agglomerative": {
                "linkage": {"type": "categorical", "choices": ["ward"]},
                "distance_threshold": {"type": "float", "low": 1.0, "high": 10.0},
            }
        },
    )
    clu = clusterer.cluster("agglomerative")
    assert clu.shape == (24,)

    # Full run_stage2_hpo writing best_clustering_config.yaml
    exp_dir = tmp_path / "stage1_exp"
    exp_dir.mkdir()
    np.save(exp_dir / "finetuned_embeddings.npy", emb)
    np.save(exp_dir / "labels.npy", labels)
    hpo_yaml = tmp_path / "s2_hpo.yaml"
    hpo_yaml.write_text(
        yaml.safe_dump(
            {
                "study_name": "unit_s2",
                "stage": "stage2",
                "direction": "maximize",
                "objective_metric": "composite_clustering_score",
                "n_trials": 2,
                "base_config": {
                    "seed": 333,
                    "reducer_trials": 2,
                    "reducer_methods": ["pca"],
                    "clustering_trials": 2,
                    "clustering_methods": ["agglomerative"],
                    "generate_visualizations": False,
                    "evaluate_test": False,
                },
                "search_space": {
                    "pca": {"n_components": {"type": "int", "low": 2, "high": 4}},
                    "agglomerative": {
                        "linkage": {"type": "categorical", "choices": ["ward"]},
                        "distance_threshold": {
                            "type": "float",
                            "low": 1.0,
                            "high": 10.0,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "s2_out"
    run_stage2_hpo(hpo_yaml, exp_dir, output_dir=out_dir, mode="finetuned")
    assert (out_dir / "best_clustering_config.yaml").exists()

    # CLI parser smoke check
    args = hpo_cli.build_parser().parse_args(
        [
            "--stage",
            "stage2",
            "--hpo-config",
            str(hpo_yaml),
            "--output-dir",
            str(out_dir),
            "--experiment-dir",
            str(exp_dir),
        ]
    )
    assert args.stage == "stage2"


@pytest.mark.unit
def test_hpo_additional_edge_cases(
    tmp_path: Path,
    synthetic_dataset_df: pd.DataFrame,
) -> None:
    """Cover remaining search_space, stage1_hpo, and stage2_hpo branches."""
    # when guard reading from base_config + float step + low == high clamping
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    space = {
        "lr": {"type": "float", "low": 0.1, "high": 0.5, "step": 0.1},
        "fixed_f": {"type": "float", "low": 0.2, "high": 0.2},
        "fixed_log": {"type": "logfloat", "low": 1e-3, "high": 1e-3},
        "cond_ok": {"type": "categorical", "choices": [1], "when": {"a.b": "yes"}},
        "cond_skip": {"type": "categorical", "choices": [2], "when": {"a.c": "no"}},
    }
    sampled = sample_search_space(trial, space, base_config={"a": {"b": "yes"}})
    assert sampled["fixed_f"] == pytest.approx(0.2)
    assert sampled["fixed_log"] == pytest.approx(1e-3)
    assert sampled["cond_ok"] == 1
    assert "cond_skip" not in sampled

    # Invalid search_space entries and load_hpo_config missing keys
    with pytest.raises(HPOConfigError, match="mapping"):
        validate_search_space("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(HPOConfigError, match="Invalid parameter name"):
        validate_search_space({"": {"type": "int", "low": 1, "high": 2}})
    with pytest.raises(HPOConfigError, match="must be a mapping"):
        validate_search_space({"x": "bad"})

    def _write_yaml(name: str, payload: dict[str, Any]) -> Path:
        p = tmp_path / name
        p.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return p

    base_valid = {
        "study_name": "s",
        "stage": "stage1",
        "direction": "maximize",
        "objective_metric": "val_recall@1",
        "n_trials": 1,
        "base_config": {},
        "search_space": {},
    }
    with pytest.raises(HPOConfigError, match="missing required"):
        load_hpo_config(_write_yaml("m.yaml", {"study_name": "s"}))
    with pytest.raises(HPOConfigError, match="stage"):
        load_hpo_config(_write_yaml("st.yaml", {**base_valid, "stage": "stage9"}))
    with pytest.raises(HPOConfigError, match="direction"):
        load_hpo_config(_write_yaml("d.yaml", {**base_valid, "direction": "up"}))
    with pytest.raises(HPOConfigError, match="n_trials"):
        load_hpo_config(_write_yaml("nt.yaml", {**base_valid, "n_trials": 0}))
    with pytest.raises(HPOConfigError, match="base_config"):
        load_hpo_config(_write_yaml("bc.yaml", {**base_valid, "base_config": []}))
    with pytest.raises(HPOConfigError, match="Stage 2 search_space"):
        load_hpo_config(
            _write_yaml(
                "s2b.yaml",
                {**base_valid, "stage": "stage2", "search_space": []},
            )
        )

    # Stage1HPOEngine validation errors
    with pytest.raises(HPOConfigError, match="stage='stage1'"):
        Stage1HPOEngine(
            {**base_valid, "stage": "stage2"},
            synthetic_dataset_df,
            output_dir=tmp_path / "e1",
        )
    with pytest.raises(HPOConfigError, match="Unsupported objective_metric"):
        Stage1HPOEngine(
            {**base_valid, "objective_metric": "bad"},
            synthetic_dataset_df,
            output_dir=tmp_path / "e2",
        )

    # run_stage2_hpo rejects stage1 YAML + forwards overrides
    s1_yaml = _write_yaml("s1_for_s2.yaml", base_valid)
    with pytest.raises(HPOConfigError, match="stage='stage2'"):
        run_stage2_hpo(s1_yaml, tmp_path, output_dir=tmp_path / "o2")

    rng = np.random.default_rng(7)
    emb = np.vstack([rng.normal(0, 0.2, (10, 6)), rng.normal(4, 0.2, (10, 6))]).astype(
        np.float32
    )
    labels = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    exp_dir = tmp_path / "s1_override"
    exp_dir.mkdir()
    np.save(exp_dir / "finetuned_embeddings.npy", emb)
    np.save(exp_dir / "labels.npy", labels)
    s2_yaml = _write_yaml(
        "s2_ov.yaml",
        {
            "study_name": "s2_ov",
            "stage": "stage2",
            "direction": "maximize",
            "objective_metric": "composite_clustering_score",
            "n_trials": 2,
            "mlflow_experiment_name": "s2_ov_exp",
            "base_config": {
                "seed": 333,
                "reducer_methods": ["pca"],
                "clustering_methods": ["agglomerative"],
                "generate_visualizations": False,
                "evaluate_test": False,
            },
            "search_space": {
                "pca": {"n_components": {"type": "int", "low": 2, "high": 3}},
                "agglomerative": {
                    "linkage": {"type": "categorical", "choices": ["ward"]},
                    "distance_threshold": {"type": "float", "low": 1.0, "high": 10.0},
                },
            },
        },
    )
    out_ov = tmp_path / "s2_ov_out"
    run_stage2_hpo(
        s2_yaml,
        exp_dir,
        output_dir=out_ov,
        n_trials=2,
        storage=f"sqlite:///{tmp_path / 'optuna_s2.db'}",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow_s2.db'}",
        mode="finetuned",
    )
    assert (out_ov / "best_clustering_config.yaml").exists()
