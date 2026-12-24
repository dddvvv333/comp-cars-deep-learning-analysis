"""Stage 2 (CPU) HPO runner with YAML search spaces and best-config export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config.schemas import ClusteringConfig
from src.pipeline.embeddings_pipeline import EmbeddingsPipeline
from src.utils.logging import get_logger

from .search_space import HPOConfigError, load_hpo_config

__all__ = ["run_stage2_hpo"]

logger = get_logger(__name__)


def run_stage2_hpo(
    hpo_config_path: str | Path,
    experiment_dir: str | Path,
    *,
    output_dir: str | Path,
    df: pd.DataFrame | None = None,
    n_trials: int | None = None,
    storage: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mode: str = "full",
) -> dict[str, Any]:
    """Run Stage 2 CPU clustering optimization from a declarative HPO YAML.

    Args:
        hpo_config_path: Path to Stage 2 HPO YAML (e.g.,
            ``configs/hpo/stage2_clustering.yaml``).
        experiment_dir: Stage 1 output directory containing embeddings.
        output_dir: Destination directory for Stage 2 results and
            ``best_clustering_config.yaml``.
        df: Optional dataset DataFrame for legacy dirs lacking ``labels.npy``.
        n_trials: Optional override applied to both ``reducer_trials`` and
            ``clustering_trials``.
        storage: Optional Optuna storage URL override.
        mlflow_tracking_uri: Optional MLflow tracking URI override.
        mode: Pipeline mode (``"full"``, ``"baseline"``, or ``"finetuned"``).

    Returns:
        Stage 2 pipeline results dictionary.

    Raises:
        HPOConfigError: If the YAML file is not a ``stage2`` HPO config.
    """
    hpo_cfg = load_hpo_config(hpo_config_path)
    if hpo_cfg.get("stage") != "stage2":
        raise HPOConfigError(
            f"run_stage2_hpo requires stage='stage2', got {hpo_cfg.get('stage')!r}."
        )

    stage2_cfg: dict[str, Any] = dict(hpo_cfg["base_config"])
    stage2_cfg["search_spaces"] = dict(hpo_cfg["search_space"])
    if n_trials is not None:
        stage2_cfg["reducer_trials"] = int(n_trials)
        stage2_cfg["clustering_trials"] = int(n_trials)
    if storage is not None:
        stage2_cfg["optuna_storage"] = storage
    elif hpo_cfg.get("storage"):
        stage2_cfg["optuna_storage"] = hpo_cfg["storage"]
    if mlflow_tracking_uri is not None:
        stage2_cfg["mlflow_tracking_uri"] = mlflow_tracking_uri
    elif hpo_cfg.get("mlflow_tracking_uri"):
        stage2_cfg["mlflow_tracking_uri"] = hpo_cfg["mlflow_tracking_uri"]
    if hpo_cfg.get("mlflow_experiment_name"):
        stage2_cfg["mlflow_experiment_name"] = hpo_cfg["mlflow_experiment_name"]

    validated = ClusteringConfig.from_dict(stage2_cfg).to_dict()
    pipeline = EmbeddingsPipeline(
        validated, df=df, experiment_name=str(hpo_cfg["study_name"])
    )
    results = pipeline.run_experiment_dir(
        experiment_dir, output_dir=output_dir, mode=mode
    )

    best_path = Path(output_dir) / "best_clustering_config.yaml"
    if not best_path.exists():
        best_payload: dict[str, Any] = {
            "study_name": str(hpo_cfg["study_name"]),
            "mode": mode,
        }
        for key in ("baseline_analysis", "finetuned_analysis"):
            phase = results.get(key)
            if isinstance(phase, dict):
                best_payload[key] = {
                    "best_reduction_method": phase["reduction"]["best_method"],
                    "best_reduction_params": phase["reduction"]["best_params"],
                    "best_clustering_method": phase["clustering"]["best_method"],
                    "best_clustering_params": phase["clustering"]["best_params"],
                }
        best_path.write_text(
            yaml.safe_dump(best_payload, sort_keys=False), encoding="utf-8"
        )
    logger.info("Stage 2 HPO exported best params to: %s", best_path)
    return results
