"""Stage 1 (GPU) CLI for model fine-tuning and embedding extraction.

Runs training and extracts baseline/fine-tuned embeddings plus self-contained
validation split metadata (``labels.npy``, ``split_metadata.json``) into a plain
experiment directory for downstream Stage 2 CPU clustering analysis.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

import pandas as pd

from scripts.common import resolve_repo_path
from src.config.loader import load_training_config
from src.config.schemas import TrainingConfig, apply_config_overrides
from src.pipeline.fine_tuning_pipeline import create_finetuning_pipeline
from src.utils.gcs import stage_dataset_to_local
from src.utils.logging import (
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 1 training."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 1 (GPU): Fine-tune a vision or CLIP model and export "
            "embeddings + split metadata to a plain experiment directory."
        )
    )
    parser.add_argument(
        "-c",
        "--config",
        default="configs/training/clip.yaml",
        help="Path to a Stage 1 training YAML configuration file.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        default="dataset.csv",
        help="Path to the master dataset CSV file.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Exact output directory for experiment artifacts.",
    )
    parser.add_argument(
        "--save-dir",
        default="results",
        help="Parent directory when --output-dir is omitted.",
    )
    parser.add_argument(
        "-n",
        "--experiment-name",
        default=None,
        help="Optional experiment name override.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
        help="Optional compute device override.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Optional root directory for resolving relative or relocated image "
            "paths (env: COMPCARS_DATA_ROOT)."
        ),
    )
    parser.add_argument(
        "--stage-local-dir",
        default=None,
        help=(
            "Optional local scratch directory to stage the dataset into before "
            "training (env: COMPCARS_STAGE_LOCAL_DIR)."
        ),
    )
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Checkpoint path to resume training from, or 'auto' to load "
            "latest_checkpoint.pth from the checkpoint directory if present."
        ),
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Override a YAML config value (repeatable, e.g. --override batch_size=32)."
        ),
    )
    add_logging_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Stage 1 fine-tuning and embedding extraction.

    Args:
        argv: Optional sequence of CLI arguments.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = build_parser().parse_args(argv)
    configure_logging_from_args(args)

    try:
        config_path = resolve_repo_path(args.config)
        dataset_path = resolve_repo_path(args.dataset)
        save_dir = resolve_repo_path(args.save_dir)
        output_dir = (
            resolve_repo_path(args.output_dir) if args.output_dir is not None else None
        )

        logger.info("Loading Stage 1 training config: %s", config_path)
        config = load_training_config(config_path)
        config = apply_config_overrides(config, args.override)
        if args.device is not None:
            config["device"] = args.device
        data_root = (
            str(resolve_repo_path(args.data_root))
            if args.data_root is not None
            else os.environ.get("COMPCARS_DATA_ROOT")
        )
        stage_local_dir = args.stage_local_dir or os.environ.get(
            "COMPCARS_STAGE_LOCAL_DIR"
        )
        if stage_local_dir and data_root:
            staged_path = stage_dataset_to_local(
                data_root, resolve_repo_path(stage_local_dir)
            )
            data_root = str(staged_path)
        if data_root is not None:
            config["data_root"] = data_root
        if args.resume is not None:
            config["resume_from"] = (
                "auto" if args.resume == "auto" else str(resolve_repo_path(args.resume))
            )
        config = TrainingConfig.from_dict(config).to_dict()

        logger.info("Loading dataset: %s", dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {dataset_path}")
        dataset_df = pd.read_csv(dataset_path)

        pipeline = create_finetuning_pipeline(
            config=config,
            df=dataset_df,
            experiment_name=args.experiment_name,
        )
        results = pipeline.run_full_pipeline(save_dir=save_dir, output_dir=output_dir)
        logger.info(
            "Stage 1 completed successfully. Artifacts saved to: %s",
            results.get("saved_to"),
        )
        return 0

    except Exception as exc:
        logger.error("Stage 1 failed (%s): %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
