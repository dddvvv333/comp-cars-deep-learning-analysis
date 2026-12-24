"""CLI entrypoint for declarative YAML Optuna HPO (Stage 1 & Stage 2)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import pandas as pd

from src.utils.logging import (
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``compcars-hpo``."""
    parser = argparse.ArgumentParser(
        description=(
            "Run declarative YAML-driven Optuna hyperparameter exploration "
            "for Stage 1 (deep learning / metric learning) or Stage 2 "
            "(dimensionality reduction / clustering)."
        ),
    )
    add_logging_arguments(parser)
    parser.add_argument(
        "--stage",
        choices=("stage1", "stage2"),
        required=True,
        help="Pipeline stage to optimize ('stage1' or 'stage2').",
    )
    parser.add_argument(
        "--hpo-config",
        required=True,
        help="Path to declarative HPO YAML file under configs/hpo/.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for best_config.yaml, trials CSV, and summary.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to dataset CSV (required for stage1; optional legacy stage2).",
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Stage 1 experiment directory containing embeddings (stage2 only).",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "baseline", "finetuned"),
        default="full",
        help="Stage 2 analysis mode (default: full).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override number of Optuna trials specified in YAML.",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="Optional Optuna RDB storage URL (e.g., sqlite:///study.db).",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="Optional MLflow tracking URI (logs study + nested trials).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional Stage 1 device override (e.g., 'cuda' or 'cpu').",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``compcars-hpo`` for Stage 1 or Stage 2."""
    args = build_parser().parse_args(argv)
    configure_logging_from_args(args)

    df: pd.DataFrame | None = None
    if args.dataset is not None:
        df = pd.read_csv(args.dataset)

    if args.stage == "stage1":
        if df is None:
            raise SystemExit("--dataset is required when --stage stage1.")
        from src.hpo.stage1_hpo import run_stage1_hpo

        summary = run_stage1_hpo(
            args.hpo_config,
            df,
            output_dir=args.output_dir,
            n_trials=args.n_trials,
            storage=args.storage,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            device=args.device,
        )
        logger.info(
            "Stage 1 HPO complete",
            extra={
                "best_value": summary.get("best_value"),
                "best_config": summary.get("best_config_path"),
            },
        )
        return 0

    if not args.experiment_dir:
        raise SystemExit("--experiment-dir is required when --stage stage2.")
    from src.hpo.stage2_hpo import run_stage2_hpo

    run_stage2_hpo(
        args.hpo_config,
        args.experiment_dir,
        output_dir=args.output_dir,
        df=df,
        n_trials=args.n_trials,
        storage=args.storage,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        mode=args.mode,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
