"""Stage 2 (CPU) CLI for dimensionality reduction and clustering exploration.

Supports analyzing a single Stage 1 experiment directory (``--experiment-dir``)
or batch-processing a ``results/models/`` directory tree. Uses precomputed
``labels.npy`` and ``split_metadata.json`` when present and falls back to
``dataset.csv`` only for legacy Stage 1 directories.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.common import resolve_repo_path
from src.config.loader import load_clustering_config
from src.config.schemas import ClusteringConfig, apply_config_overrides
from src.pipeline.embeddings_pipeline import create_embeddings_pipeline
from src.utils.logging import (
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)

DEFAULT_MODELS: tuple[str, ...] = (
    "resnet50",
    "resnet101",
    "vitb32",
    "vitb16",
    "clip",
)


class EmbeddingsAnalysisRunner:
    """Orchestrates Stage 2 CPU clustering across a results directory tree."""

    def __init__(
        self,
        clustering_config_path: str | Path = "configs/clustering.yaml",
        dataset_path: str | Path | None = "dataset.csv",
        results_base_dir: str | Path = "results/models",
        force: bool = False,
    ) -> None:
        """Initialize the batch runner.

        Args:
            clustering_config_path: Path to the Stage 2 clustering YAML config.
            dataset_path: Optional path to ``dataset.csv`` for legacy directories
                lacking ``labels.npy``.
            results_base_dir: Root directory containing model results.
            force: Recompute analyses even when outputs already exist.
        """
        self.clustering_config_path = resolve_repo_path(clustering_config_path)
        self.dataset_path = (
            resolve_repo_path(dataset_path) if dataset_path is not None else None
        )
        self.results_base_dir = resolve_repo_path(results_base_dir)
        self.force = force

        self.clustering_config = load_clustering_config(self.clustering_config_path)
        self._dataset_df: pd.DataFrame | None = None
        self._dataset_loaded = False

        self.successful_analyses: list[str] = []
        self.failed_analyses: list[tuple[str, str]] = []
        self.comparisons_made: list[dict[str, str]] = []
        self.skipped_analyses: list[str] = []

    def _get_dataset_df(self) -> pd.DataFrame | None:
        """Load ``dataset.csv`` lazily if available on disk."""
        if not self._dataset_loaded:
            self._dataset_loaded = True
            if self.dataset_path is not None and self.dataset_path.exists():
                logger.info(
                    "Loading legacy dataset fallback from: %s", self.dataset_path
                )
                self._dataset_df = pd.read_csv(self.dataset_path)
        return self._dataset_df

    def _embeddings_dir_exists(self, embeddings_dir: Path) -> bool:
        """Check whether a complete Stage 2 output directory already exists."""
        if self.force or not embeddings_dir.exists():
            return False
        required_files = ("results.json", "config.json", "labels.npy")
        return all((embeddings_dir / filename).exists() for filename in required_files)

    def _run_one(
        self,
        finetuning_dir: Path,
        embeddings_dir: Path,
        experiment_name: str,
        *,
        mode: str,
        baseline_results_dir: Path | None = None,
    ) -> dict[str, Any] | None:
        """Run Stage 2 analysis for a single experiment directory."""
        if self._embeddings_dir_exists(embeddings_dir):
            logger.info("[SKIP] Already exists: %s", experiment_name)
            self.skipped_analyses.append(experiment_name)
            return None

        logger.info("-> Running %s analysis: %s", mode.upper(), experiment_name)
        try:
            pipeline = create_embeddings_pipeline(
                config=self.clustering_config.copy(),
                df=self._get_dataset_df(),
                experiment_name=experiment_name,
            )
            results = pipeline.run_experiment_dir(
                finetuning_dir,
                output_dir=embeddings_dir,
                mode=mode,
                baseline_results_dir=baseline_results_dir,
            )
            if "comparison" in results and baseline_results_dir is not None:
                self.comparisons_made.append(
                    {
                        "experiment": experiment_name,
                        "baseline": str(baseline_results_dir),
                    }
                )
            self.successful_analyses.append(experiment_name)
            return results
        except Exception as exc:
            self.failed_analyses.append((experiment_name, str(exc)))
            logger.error("Error in %s (%s): %s", mode.upper(), experiment_name, exc)
            return None

    def process_vision_model(self, model_name: str) -> None:
        """Process classification and metric-learning runs for a vision model."""
        model_dir = self.results_base_dir / model_name
        if not model_dir.exists():
            return

        logger.info("Checking model: %s", model_name)

        class_dir = model_dir / "classification" / "finetuning"
        if class_dir.exists():
            for view_dir in sorted(class_dir.iterdir()):
                if not view_dir.is_dir():
                    continue
                embeddings_dir = (
                    model_dir / "classification" / "embeddings" / view_dir.name
                )
                self._run_one(
                    view_dir,
                    embeddings_dir,
                    f"{model_name}_class_{view_dir.name}",
                    mode="full",
                )

        ml_dir = model_dir / "metric learning"
        if ml_dir.exists():
            for loss_dir in sorted(ml_dir.iterdir()):
                if not loss_dir.is_dir():
                    continue
                ft_dir = loss_dir / "finetuning"
                if not ft_dir.exists():
                    continue
                for view_dir in sorted(ft_dir.iterdir()):
                    if not view_dir.is_dir():
                        continue
                    embeddings_dir = loss_dir / "embeddings" / view_dir.name
                    base_res_dir = (
                        model_dir / "classification" / "embeddings" / view_dir.name
                    )
                    self._run_one(
                        view_dir,
                        embeddings_dir,
                        f"{model_name}_{loss_dir.name}_{view_dir.name}",
                        mode="finetuned",
                        baseline_results_dir=base_res_dir,
                    )

    def process_clip(self) -> None:
        """Process CLIP main runs and all present ablation studies."""
        clip_dir = self.results_base_dir / "clip"
        if not clip_dir.exists():
            return

        logger.info("Checking model: CLIP")

        ft_dir = clip_dir / "finetuning"
        if ft_dir.exists():
            for view_dir in sorted(ft_dir.iterdir()):
                if not view_dir.is_dir():
                    continue
                embeddings_dir = clip_dir / "embeddings" / view_dir.name
                self._run_one(
                    view_dir,
                    embeddings_dir,
                    f"clip_{view_dir.name}",
                    mode="full",
                )

        min_images_dir = clip_dir / "min_images_study"
        if min_images_dir.exists():
            self._process_clip_min_images_study(min_images_dir)

        layers_study_dir = clip_dir / "layers_study"
        if layers_study_dir.exists():
            self._process_clip_layers_study(layers_study_dir, clip_dir)

        phase_order_dir = clip_dir / "phase_order_study"
        if phase_order_dir.exists():
            self._process_clip_phase_order_study(phase_order_dir)

    def _process_clip_layers_study(
        self,
        layers_study_dir: Path,
        clip_base_dir: Path,
    ) -> None:
        """Process CLIP layers study using finetuned-only analysis."""
        ft_dir = layers_study_dir / "finetuning"
        if not ft_dir.exists():
            return

        for modality_dir in sorted(ft_dir.iterdir()):
            if not modality_dir.is_dir():
                continue
            modality = modality_dir.name
            baseline_dir = clip_base_dir / "embeddings" / modality
            resolved_baseline = (
                baseline_dir if (baseline_dir / "results.json").exists() else None
            )
            for layer_dir in sorted(modality_dir.iterdir()):
                if not layer_dir.is_dir():
                    continue
                embeddings_dir = (
                    layers_study_dir / "embeddings" / modality / layer_dir.name
                )
                self._run_one(
                    layer_dir,
                    embeddings_dir,
                    f"clip_layers_{modality}_{layer_dir.name}",
                    mode="finetuned",
                    baseline_results_dir=resolved_baseline,
                )

    def _process_clip_min_images_study(self, min_images_dir: Path) -> None:
        """Process all CLIP min-images study scenarios with full analysis."""
        ft_base_dir = min_images_dir / "finetuning"
        if not ft_base_dir.exists():
            return

        for n_imgs_dir in sorted(ft_base_dir.iterdir()):
            if not n_imgs_dir.is_dir():
                continue
            for view_dir in sorted(n_imgs_dir.iterdir()):
                if not view_dir.is_dir():
                    continue
                embeddings_dir = (
                    min_images_dir / "embeddings" / n_imgs_dir.name / view_dir.name
                )
                self._run_one(
                    view_dir,
                    embeddings_dir,
                    f"clip_min_imgs_{n_imgs_dir.name}_{view_dir.name}",
                    mode="full",
                )

    def _process_clip_phase_order_study(self, phase_order_dir: Path) -> None:
        """Process CLIP phase-order study variants with full analysis."""
        ft_dir_base = phase_order_dir / "finetuning"
        if not ft_dir_base.exists():
            return

        for order_dir in sorted(ft_dir_base.iterdir()):
            if not order_dir.is_dir():
                continue
            embeddings_dir = phase_order_dir / "embeddings" / order_dir.name
            self._run_one(
                order_dir,
                embeddings_dir,
                f"clip_phase_order_{order_dir.name}",
                mode="full",
            )

    def run_all(self, models: Sequence[str] | None = None) -> dict[str, int]:
        """Run Stage 2 analysis for the selected models in ``results_base_dir``."""
        target_models = list(models) if models is not None else list(DEFAULT_MODELS)
        for model_name in target_models:
            if model_name == "clip":
                self.process_clip()
            else:
                self.process_vision_model(model_name)

        return {
            "successful": len(self.successful_analyses),
            "failed": len(self.failed_analyses),
            "skipped": len(self.skipped_analyses),
        }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 2 clustering."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2 (CPU): Run dimensionality reduction and clustering on "
            "Stage 1 embedding directories."
        )
    )
    parser.add_argument(
        "-c",
        "--config",
        default="configs/clustering.yaml",
        help="Path to the Stage 2 clustering YAML configuration file.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        default="dataset.csv",
        help=(
            "Optional path to dataset.csv (used only if a legacy Stage 1 "
            "directory lacks labels.npy)."
        ),
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Single Stage 1 experiment directory to analyze.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Output directory for single-experiment mode.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "baseline", "finetuned"),
        default="full",
        help="Analysis mode for --experiment-dir (default: full).",
    )
    parser.add_argument(
        "--baseline-dir",
        default=None,
        help="Optional baseline results directory for comparison in finetuned mode.",
    )
    parser.add_argument(
        "--results-dir",
        default="results/models",
        help="Root results directory for batch mode.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model folder names to process in batch mode.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute batch outputs even when results already exist.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Override a YAML config value (repeatable, e.g. --override seed=9).",
    )
    add_logging_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Stage 2 clustering in single-experiment or batch mode.

    Args:
        argv: Optional sequence of CLI arguments.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = build_parser().parse_args(argv)
    configure_logging_from_args(args)

    try:
        config_path = resolve_repo_path(args.config)
        dataset_path = resolve_repo_path(args.dataset) if args.dataset else None

        if args.experiment_dir is not None:
            clustering_config = apply_config_overrides(
                load_clustering_config(config_path), args.override
            )
            clustering_config = ClusteringConfig.from_dict(clustering_config).to_dict()
            dataset_df = (
                pd.read_csv(dataset_path)
                if dataset_path is not None and dataset_path.exists()
                else None
            )
            experiment_dir = resolve_repo_path(args.experiment_dir)
            output_dir = (
                resolve_repo_path(args.output_dir)
                if args.output_dir is not None
                else None
            )
            baseline_dir = (
                resolve_repo_path(args.baseline_dir)
                if args.baseline_dir is not None
                else None
            )
            pipeline = create_embeddings_pipeline(
                config=clustering_config,
                df=dataset_df,
                experiment_name=experiment_dir.name,
            )
            results = pipeline.run_experiment_dir(
                experiment_dir,
                output_dir=output_dir,
                mode=args.mode,
                baseline_results_dir=baseline_dir,
            )
            logger.info("Stage 2 completed. Saved to: %s", results.get("saved_to"))
            return 0

        runner = EmbeddingsAnalysisRunner(
            clustering_config_path=config_path,
            dataset_path=dataset_path,
            results_base_dir=args.results_dir,
            force=args.force,
        )
        summary = runner.run_all(models=args.models)
        logger.info("Final summary: %s", summary)
        return 0 if summary["failed"] == 0 else 1

    except Exception as exc:
        logger.error("Stage 2 failed (%s): %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
