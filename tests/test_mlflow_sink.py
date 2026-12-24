"""Tests for the pluggable MLflow tracking sink inside MetricLogger."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import pytest

from src.utils.logging import MetricLogger, _flatten_mlflow_params, log_metrics


@pytest.mark.unit
def test_flatten_mlflow_params_handles_nested_and_lists() -> None:
    """Nested dicts flatten with dots, lists JSON-encode, values truncate."""
    flat = _flatten_mlflow_params(
        {
            "optimizer": {"lr": 1e-4, "name": "AdamW"},
            "views": ["front", "rear"],
            "long_val": "x" * 600,
        }
    )
    assert flat["optimizer.lr"] == "0.0001"
    assert flat["optimizer.name"] == "AdamW"
    assert flat["views"] == '["front", "rear"]'
    assert len(flat["long_val"]) == 500


@pytest.mark.unit
def test_metric_logger_mlflow_noop_when_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without MLFLOW_TRACKING_URI, MLflow is never started."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricLogger(metrics_path) as mlog:
        mlog.log_hyperparams({"lr": 1e-3})
        mlog.log_metrics({"val_recall@1": 75.0}, epoch=1, phase="train")
        assert mlog.log_artifact(metrics_path) is False
        mlog.log_summary({"best": 75.0})
    assert metrics_path.exists()
    assert not (tmp_path / "mlruns").exists()


@pytest.mark.unit
def test_metric_logger_mlflow_logs_params_metrics_nested_and_artifacts(
    tmp_path: Path,
) -> None:
    """Logs params, sanitized metrics, nested runs, and artifacts to local SQLite."""
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    artifact_file = tmp_path / "results.json"
    artifact_file.write_text('{"ok": true}', encoding="utf-8")

    with MetricLogger(
        tmp_path / "parent_metrics.jsonl",
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="unit_test_exp",
        mlflow_run_name="parent_run",
        mlflow_tags={"stage": "unit"},
    ) as parent_logger:
        parent_logger.log_hyperparams({"model": {"name": "dinov2-small"}})
        parent_logger.log_metrics({"val_recall@1": 50.0}, epoch=1, phase="train")
        log_metrics({"val_recall@1": 62.5}, epoch=2, phase="train")
        parent_logger.log_summary({"final_score": 62.5})
        assert parent_logger.log_artifact(artifact_file) is True
        assert parent_logger.log_artifact(tmp_path / "missing.json") is False

        with MetricLogger(
            tmp_path / "child_metrics.jsonl",
            mlflow_tracking_uri=tracking_uri,
            mlflow_experiment_name="unit_test_exp",
            mlflow_run_name="trial_0",
            mlflow_nested=True,
        ) as child_logger:
            child_logger.log_hyperparams({"lr": 1e-4})
            child_logger.log_metrics({"loss": 0.5, "label": "skip"}, epoch=1)

    mlflow.set_tracking_uri(tracking_uri)
    exp: Any = mlflow.get_experiment_by_name("unit_test_exp")
    assert exp is not None
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 2

    parent_row = runs[runs["tags.mlflow.runName"] == "parent_run"].iloc[0]
    assert parent_row["params.model.name"] == "dinov2-small"
    assert parent_row["metrics.train/val_recall_at_1"] == pytest.approx(62.5)
    assert parent_row["metrics.final_score"] == pytest.approx(62.5)
    assert parent_row["tags.stage"] == "unit"
