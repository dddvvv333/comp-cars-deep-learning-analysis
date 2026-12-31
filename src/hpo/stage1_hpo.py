"""Stage 1 (GPU) Optuna HPO engine driven by declarative YAML configs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import optuna
import pandas as pd
import yaml

from src.config.defaults import DEFAULT_MLFLOW_EXPERIMENT_NAME, DEFAULT_SEED
from src.config.schemas import TrainingConfig
from src.pipeline.fine_tuning_pipeline import FineTuningPipeline
from src.utils.json_utils import safe_json_dump
from src.utils.logging import MetricLogger, get_logger, log_context
from src.utils.reproducibility import seed_everything

from .search_space import (
    HPOConfigError,
    apply_dotted_params,
    load_hpo_config,
    sample_search_space,
)

__all__ = [
    "Stage1HPOEngine",
    "extract_stage1_objective",
    "run_stage1_hpo",
]

logger = get_logger(__name__)

_VALID_OBJECTIVES: frozenset[str] = frozenset(
    {
        "val_recall@1",
        "val_recall@5",
        "val_loss",
        "train_loss",
        "val_accuracy",
        "composite_recall",
    }
)


def extract_stage1_objective(
    metrics: Mapping[str, Any],
    objective_metric: str,
) -> float:
    """Compute a scalar HPO objective value from per-epoch or eval metrics.

    Args:
        metrics: Metrics mapping (e.g., epoch metrics or evaluation dict).
        objective_metric: One of ``"val_recall@1"``, ``"val_recall@5"``,
            ``"val_loss"``, ``"val_accuracy"``, or ``"composite_recall"``.

    Returns:
        Scalar float objective value.

    Raises:
        HPOConfigError: If ``objective_metric`` is unknown or unavailable.
    """
    if objective_metric not in _VALID_OBJECTIVES:
        raise HPOConfigError(
            f"Unsupported objective_metric '{objective_metric}'. "
            f"Expected one of {sorted(_VALID_OBJECTIVES)}."
        )
    if objective_metric == "composite_recall":
        r1 = float(metrics.get("val_recall@1", metrics.get("recall@1", 0.0)))
        r5 = float(metrics.get("val_recall@5", metrics.get("recall@5", r1)))
        return 0.5 * r1 + 0.5 * r5
    if objective_metric in metrics and metrics[objective_metric] is not None:
        return float(metrics[objective_metric])
    alt = objective_metric.removeprefix("val_")
    if alt in metrics and metrics[alt] is not None:
        return float(metrics[alt])
    raise HPOConfigError(
        f"Metric '{objective_metric}' not found in trial metrics: "
        f"{sorted(metrics.keys())}"
    )


def _build_pruner(
    pruner_cfg: str | Mapping[str, Any] | None,
) -> optuna.pruners.BasePruner:
    """Construct an Optuna pruner from a YAML spec."""
    if pruner_cfg is None or pruner_cfg == "none":
        return optuna.pruners.NopPruner()
    if isinstance(pruner_cfg, str):
        name = pruner_cfg.lower()
        params: dict[str, Any] = {}
    else:
        name = str(pruner_cfg.get("type", "median")).lower()
        params = {k: v for k, v in pruner_cfg.items() if k != "type"}

    if name == "median":
        return optuna.pruners.MedianPruner(**params)
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner(**params)
    if name == "none":
        return optuna.pruners.NopPruner()
    raise HPOConfigError(
        f"Unsupported pruner '{name}'. Expected 'median', 'hyperband', or 'none'."
    )


class Stage1HPOEngine:
    """Runs declarative YAML-driven Optuna HPO over Stage 1 training pipelines."""

    def __init__(
        self,
        hpo_config: Mapping[str, Any],
        df: pd.DataFrame,
        *,
        output_dir: str | Path,
        pipeline_factory: Callable[..., FineTuningPipeline] | None = None,
    ) -> None:
        """Initialize the Stage 1 HPO engine.

        Args:
            hpo_config: Validated HPO YAML configuration dict.
            df: Training/validation dataset DataFrame.
            output_dir: Directory for study outputs (``best_config.yaml``,
                ``hpo_trials.csv``, ``hpo_summary.json``).
            pipeline_factory: Optional custom factory returning a
                :class:`FineTuningPipeline` (useful for tests).
        """
        if hpo_config.get("stage") != "stage1":
            raise HPOConfigError(
                f"Stage1HPOEngine requires stage='stage1', got "
                f"{hpo_config.get('stage')!r}."
            )
        objective_metric = str(hpo_config["objective_metric"])
        if objective_metric not in _VALID_OBJECTIVES:
            raise HPOConfigError(
                f"Unsupported objective_metric '{objective_metric}'. "
                f"Expected one of {sorted(_VALID_OBJECTIVES)}."
            )

        self.hpo_config = dict(hpo_config)
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline_factory = pipeline_factory or FineTuningPipeline

    def run(
        self,
        *,
        n_trials: int | None = None,
        storage: str | None = None,
        mlflow_tracking_uri: str | None = None,
        device: str | None = None,
    ) -> dict[str, Any]:
        """Execute the Optuna study and export ``best_config.yaml``."""
        study_name = str(self.hpo_config["study_name"])
        direction = str(self.hpo_config["direction"])
        objective_metric = str(self.hpo_config["objective_metric"])
        base_config: dict[str, Any] = dict(self.hpo_config["base_config"])
        if device is not None:
            base_config["device"] = device
        search_space: dict[str, Any] = dict(self.hpo_config["search_space"])
        seed = int(base_config.get("seed", self.hpo_config.get("seed", DEFAULT_SEED)))
        trials_count = int(n_trials or self.hpo_config["n_trials"])
        resolved_storage = storage or self.hpo_config.get("storage")
        resolved_mlflow_uri = mlflow_tracking_uri or self.hpo_config.get(
            "mlflow_tracking_uri"
        )
        mlflow_exp = str(
            self.hpo_config.get(
                "mlflow_experiment_name",
                base_config.get(
                    "mlflow_experiment_name", DEFAULT_MLFLOW_EXPERIMENT_NAME
                ),
            )
        )
        pruner = _build_pruner(self.hpo_config.get("pruner"))
        sampler = optuna.samplers.TPESampler(seed=seed)

        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            sampler=sampler,
            pruner=pruner,
            storage=resolved_storage,
            load_if_exists=bool(resolved_storage),
        )

        with (
            log_context(stage="hpo_stage1", study=study_name),
            MetricLogger(
                self.output_dir / "hpo_metrics.jsonl",
                logger=logger,
                mlflow_tracking_uri=resolved_mlflow_uri,
                mlflow_experiment_name=mlflow_exp,
                mlflow_run_name=study_name,
                mlflow_tags={"hpo_stage": "stage1", "objective": objective_metric},
            ) as parent_logger,
        ):
            parent_logger.log_hyperparams(
                {
                    "study_name": study_name,
                    "direction": direction,
                    "objective_metric": objective_metric,
                    "n_trials": trials_count,
                    "search_space_keys": sorted(search_space.keys()),
                }
            )

            def _objective(trial: optuna.Trial) -> float:
                seed_everything(seed + trial.number)
                sampled = sample_search_space(
                    trial, search_space, base_config=base_config
                )
                trial_cfg = apply_dotted_params(base_config, sampled)
                validated = TrainingConfig.from_dict(trial_cfg).to_dict()
                trial_exp_name = f"{study_name}_trial_{trial.number}"

                with MetricLogger(
                    self.output_dir / "trials" / f"trial_{trial.number}.jsonl",
                    logger=logger,
                    mlflow_tracking_uri=resolved_mlflow_uri,
                    mlflow_experiment_name=mlflow_exp,
                    mlflow_run_name=trial_exp_name,
                    mlflow_nested=bool(resolved_mlflow_uri),
                    mlflow_tags={"trial_number": str(trial.number)},
                ) as trial_logger:
                    trial_logger.log_hyperparams(sampled)
                    pipe = self._pipeline_factory(
                        validated, self.df, experiment_name=trial_exp_name
                    )
                    pipe.create_dataset()
                    pipe.create_model()

                    best_seen: float | None = None

                    def _on_epoch(epoch: int, metrics: dict[str, float]) -> None:
                        nonlocal best_seen
                        value = extract_stage1_objective(metrics, objective_metric)
                        if best_seen is None or (
                            value > best_seen
                            if direction == "maximize"
                            else value < best_seen
                        ):
                            best_seen = value
                        trial_logger.log_metrics(
                            metrics, epoch=epoch + 1, phase="trial"
                        )
                        trial.report(value, step=epoch)
                        if trial.should_prune():
                            raise optuna.TrialPruned()

                    pipe.run_finetuning(epoch_callback=_on_epoch)

                    if best_seen is None:
                        eval_metrics = pipe.model.evaluate()
                        best_seen = extract_stage1_objective(
                            eval_metrics, objective_metric
                        )
                    trial_logger.log_summary({objective_metric: float(best_seen)})
                    return float(best_seen)

            study.optimize(
                _objective,
                n_trials=trials_count,
                show_progress_bar=False,
            )

            trials_df = study.trials_dataframe()
            trials_csv = self.output_dir / "hpo_trials.csv"
            trials_df.to_csv(trials_csv, index=False)

            completed = [
                t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
            ]
            summary: dict[str, Any] = {
                "study_name": study_name,
                "stage": "stage1",
                "direction": direction,
                "objective_metric": objective_metric,
                "n_trials_total": len(study.trials),
                "n_trials_complete": len(completed),
                "n_trials_pruned": sum(
                    1
                    for t in study.trials
                    if t.state == optuna.trial.TrialState.PRUNED
                ),
            }

            if completed:
                best_params = dict(study.best_params)
                best_cfg_raw = apply_dotted_params(base_config, best_params)
                best_cfg = TrainingConfig.from_dict(best_cfg_raw).to_dict()
                best_config_path = self.output_dir / "best_config.yaml"
                best_config_path.write_text(
                    yaml.safe_dump(best_cfg, sort_keys=False),
                    encoding="utf-8",
                )
                summary["best_value"] = float(study.best_value)
                summary["best_trial_number"] = int(study.best_trial.number)
                summary["best_params"] = best_params
                summary["best_config_path"] = str(best_config_path)
                parent_logger.log_summary(
                    {
                        "best_value": float(study.best_value),
                        "best_trial_number": int(study.best_trial.number),
                    }
                )
                parent_logger.log_artifact(best_config_path)

            summary_path = self.output_dir / "hpo_summary.json"
            safe_json_dump(summary, summary_path)
            parent_logger.log_artifact(trials_csv)
            parent_logger.log_artifact(summary_path)
            return summary


def run_stage1_hpo(
    hpo_config_path: str | Path,
    df: pd.DataFrame,
    *,
    output_dir: str | Path,
    n_trials: int | None = None,
    storage: str | None = None,
    mlflow_tracking_uri: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Convenience helper loading a Stage 1 HPO YAML and executing the study."""
    cfg = load_hpo_config(hpo_config_path)
    engine = Stage1HPOEngine(cfg, df, output_dir=output_dir)
    return engine.run(
        n_trials=n_trials,
        storage=storage,
        mlflow_tracking_uri=mlflow_tracking_uri,
        device=device,
    )
