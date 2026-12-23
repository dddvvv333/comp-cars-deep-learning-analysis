"""Embeddings analysis pipeline.

Handles loading embeddings, dimensionality reduction, clustering, visualization,
comparison, and archiving of analysis results.
"""

from __future__ import annotations

import json
import logging
import tempfile
import warnings
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.car_dataset import create_car_dataset
from src.utils.cluster_visualizer import ClusterVisualizer
from src.utils.clustering_analyzer import ClusteringAnalyzer
from src.utils.dimensionality_reducer import DimensionalityReducer
from src.utils.io_utils import archive_directory_to_zip
from src.utils.json_utils import safe_json_dump

warnings.filterwarnings("ignore")
logging.getLogger(__name__).addHandler(logging.NullHandler())

PROJECT_ROOT = Path(__file__).resolve().parents[2]

__all__ = [
    "EmbeddingsPipeline",
    "EmbeddingsPipelineError",
    "create_embeddings_pipeline",
]


class EmbeddingsPipelineError(Exception):
    """Custom exception for embeddings pipeline errors."""


class EmbeddingsPipeline:
    """Pipeline for analyzing embeddings from vision and CLIP models.

    Attributes:
        config: Pipeline configuration dictionary.
        df: DataFrame with dataset records.
        experiment_name: Experiment identifier string.
        dataset_dict: Dictionary containing dataset and DataLoaders.
        baseline_embeddings: Loaded baseline embedding tensor.
        baseline_labels: Ground-truth labels tensor aligned with validation split.
        finetuned_embeddings: Loaded fine-tuned embedding tensor.
        results: Dictionary storing analysis outputs.
    """

    def __init__(
        self,
        config: dict[str, Any],
        df: pd.DataFrame,
        experiment_name: str | None = None,
    ) -> None:
        """Initialize the embeddings analysis pipeline.

        Args:
            config: Pipeline configuration dictionary.
            df: DataFrame with dataset records.
            experiment_name: Optional experiment name.
        """
        self.config = config
        self.df = df
        self.experiment_name = (
            experiment_name or f"embeddings_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        self.dataset_dict: dict[str, Any] | None = None
        self.baseline_embeddings: torch.Tensor | None = None
        self.baseline_labels: torch.Tensor | None = None
        self.finetuned_embeddings: torch.Tensor | None = None
        self.baseline_info: dict[str, Any] | None = None
        self.finetuned_info: dict[str, Any] | None = None
        self.baseline_visualizer: ClusterVisualizer | None = None
        self.finetuned_visualizer: ClusterVisualizer | None = None

        self.results: dict[str, Any] = {
            "config": config.copy(),
            "experiment_name": self.experiment_name,
            "start_time": datetime.now().isoformat(),
        }
        logging.info(f"Initialized EmbeddingsPipeline: {self.experiment_name}")

    def create_dataset_for_labels(self) -> None:
        """Create the dataset split and extract aligned validation labels."""
        logging.info("Creating dataset to obtain labels...")
        self.dataset_dict = create_car_dataset(
            df=self.df,
            views=self.config.get("views", ["front"]),
            min_images=self.config.get("min_images", 5),
            train_ratio=self.config.get("train_ratio", 0.7),
            val_ratio=self.config.get("val_ratio", 0.2),
            test_ratio=self.config.get("test_ratio", 0.1),
            batch_size=self.config.get("batch_size", 32),
            num_workers=self.config.get("num_workers", 4),
            seed=self.config.get("seed", 3),
            sampling_strategy="standard",
            model_type="vision",
            description_include="",
        )

        dataset = self.dataset_dict["dataset"]
        dataset.set_split("val")

        labels = []
        for sample_tuple in dataset.val_samples:
            class_key = sample_tuple[0]
            label_str = dataset._format_class_key(class_key)
            labels.append(dataset.label_encoder.transform([label_str])[0])

        self.baseline_labels = torch.tensor(labels)
        self.results["dataset_info"] = {
            "num_training_classes": dataset.get_num_classes_for_training(),
            "num_total_classes": dataset.get_total_num_classes(),
            "val_samples": len(dataset.val_samples),
            "views": dataset.views,
            "num_regular_classes": len(dataset.regular_classes),
            "num_oneshot_classes": len(dataset.oneshot_classes),
        }
        logging.info(f"Dataset created - val samples: {len(dataset.val_samples)}")

    def load_embeddings_from_files(
        self,
        baseline_embeddings_path: str | Path,
        finetuned_embeddings_path: str | Path | None = None,
    ) -> None:
        """Load baseline and optional fine-tuned embeddings from ``.pt`` files.

        Args:
            baseline_embeddings_path: Path to baseline embeddings tensor file.
            finetuned_embeddings_path: Optional path to fine-tuned embeddings file.

        Raises:
            EmbeddingsPipelineError: If files are missing or shapes mismatch.
        """
        baseline_path = Path(baseline_embeddings_path)
        if not baseline_path.exists():
            raise EmbeddingsPipelineError(
                f"Baseline embeddings file not found: {baseline_path}"
            )

        self.baseline_embeddings = torch.load(baseline_path, map_location="cpu")
        self.baseline_info = {
            "path": str(baseline_path),
            "shape": list(self.baseline_embeddings.shape),
            "device": str(self.baseline_embeddings.device),
        }

        if finetuned_embeddings_path is not None:
            finetuned_path = Path(finetuned_embeddings_path)
            if not finetuned_path.exists():
                raise EmbeddingsPipelineError(
                    f"Fine-tuned embeddings file not found: {finetuned_path}"
                )

            self.finetuned_embeddings = torch.load(finetuned_path, map_location="cpu")
            self.finetuned_info = {
                "path": str(finetuned_path),
                "shape": list(self.finetuned_embeddings.shape),
                "device": str(self.finetuned_embeddings.device),
            }

            if self.baseline_embeddings.shape != self.finetuned_embeddings.shape:
                raise EmbeddingsPipelineError(
                    "Embedding shapes do not match: "
                    f"baseline {self.baseline_embeddings.shape} vs "
                    f"finetuned {self.finetuned_embeddings.shape}"
                )

        self.results["embeddings_info"] = {
            "baseline": self.baseline_info,
            "finetuned": self.finetuned_info if finetuned_embeddings_path else None,
        }

    def load_embeddings_from_zip(self, zip_path: str | Path) -> None:
        """Load embeddings and optional config from a ZIP archive.

        Args:
            zip_path: Path to the ZIP archive.

        Raises:
            EmbeddingsPipelineError: If the archive or baseline file is missing.
        """
        zip_path = Path(zip_path)
        if not zip_path.exists():
            raise EmbeddingsPipelineError(f"ZIP file not found: {zip_path}")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(temp_path)

            baseline_files = list(temp_path.rglob("baseline_embeddings.pt"))
            finetuned_files = list(temp_path.rglob("finetuned_embeddings.pt"))

            if not baseline_files:
                raise EmbeddingsPipelineError(
                    "baseline_embeddings.pt not found in the ZIP"
                )

            finetuned_path = finetuned_files[0] if finetuned_files else None
            self.load_embeddings_from_files(baseline_files[0], finetuned_path)

            config_files = list(temp_path.rglob("config.json"))
            if config_files:
                with open(config_files[0], encoding="utf-8") as f:
                    self.results["original_config"] = json.load(f)

    def analyze_baseline_embeddings(self) -> dict[str, Any]:
        """Analyze loaded baseline embeddings.

        Returns:
            Dictionary with baseline analysis results.

        Raises:
            EmbeddingsPipelineError: If embeddings or labels are not loaded.
        """
        if self.baseline_embeddings is None:
            raise EmbeddingsPipelineError(
                "Baseline embeddings not loaded. "
                "Run load_embeddings_from_files() first."
            )
        if self.baseline_labels is None:
            raise EmbeddingsPipelineError(
                "Labels not available. Run create_dataset_for_labels() first."
            )

        baseline_results = self._analyze_embeddings(
            embeddings=self.baseline_embeddings,
            labels=self.baseline_labels,
            phase="baseline",
        )
        self.results["baseline_analysis"] = baseline_results
        return baseline_results

    def analyze_finetuned_embeddings(self) -> dict[str, Any]:
        """Analyze loaded fine-tuned embeddings.

        Returns:
            Dictionary with fine-tuned analysis results.

        Raises:
            EmbeddingsPipelineError: If embeddings or labels are not loaded.
        """
        if self.finetuned_embeddings is None:
            raise EmbeddingsPipelineError(
                "Fine-tuned embeddings not loaded. "
                "Load them with load_embeddings_from_files()."
            )
        if self.baseline_labels is None:
            raise EmbeddingsPipelineError(
                "Labels not available. Run create_dataset_for_labels() first."
            )

        finetuned_results = self._analyze_embeddings(
            embeddings=self.finetuned_embeddings,
            labels=self.baseline_labels,
            phase="finetuned",
        )
        self.results["finetuned_analysis"] = finetuned_results
        return finetuned_results

    def _analyze_embeddings(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        phase: str,
    ) -> dict[str, Any]:
        """Run dimensionality reduction, clustering, and visualization.

        Args:
            embeddings: Embeddings tensor to analyze.
            labels: Ground-truth labels tensor.
            phase: ``'baseline'`` or ``'finetuned'``.

        Returns:
            Analysis results dictionary.

        Raises:
            ValueError: If clustering produces no results.
        """
        results: dict[str, Any] = {}

        reducer = DimensionalityReducer(
            embeddings=embeddings,
            labels=labels,
            seed=self.config.get("seed", 3),
            optimizer_trials=self.config.get("reducer_trials", 50),
            available_methods=self.config.get("reducer_methods", ["pca", "umap"]),
            n_jobs=self.config.get("n_jobs", -1),
            use_incremental=self.config.get("use_incremental", True),
        )
        reduction_scores = reducer.reduce_all()
        best_method, best_embeddings = reducer.get_best_result()
        results["reduction"] = {
            "scores": reduction_scores,
            "best_method": best_method,
            "best_embeddings_shape": list(best_embeddings.shape),
        }

        clustering = ClusteringAnalyzer(
            embeddings=best_embeddings,
            true_labels=labels,
            seed=self.config.get("seed", 3),
            optimizer_trials=self.config.get("clustering_trials", 50),
            available_methods=self.config.get(
                "clustering_methods", ["dbscan", "hdbscan"]
            ),
            n_jobs=self.config.get("n_jobs", -1),
        )
        clustering_results = clustering.cluster_all()
        if not clustering_results:
            raise ValueError(f"Could not generate clustering results for {phase}")

        comparison_df = clustering.compare_methods()
        best_clustering_method, best_cluster_labels = clustering.get_best_result()
        results["clustering"] = {
            "results": clustering_results,
            "comparison_df": comparison_df.to_dict("records"),
            "best_method": best_clustering_method,
        }

        if (
            self.config.get("generate_visualizations", True)
            and self.dataset_dict is not None
        ):
            dataset = self.dataset_dict["dataset"]
            visualizer = ClusterVisualizer(
                embeddings=best_embeddings,
                cluster_labels=best_cluster_labels,
                true_labels=labels,
                val_samples=dataset.val_samples,
                label_encoder=dataset.label_encoder,
                seed=self.config.get("seed", 3),
            )
            if phase == "baseline":
                self.baseline_visualizer = visualizer
            elif phase == "finetuned":
                self.finetuned_visualizer = visualizer

            visualizer.print_cluster_statistics()
            summary_df = clustering.get_cluster_summary(best_clustering_method)

            n_to_vis = int(self.config.get("n_clusters_to_visualize", 3))
            max_classes_per_cluster = int(
                self.config.get("max_classes_per_cluster_viz", 8)
            )
            try:
                visualizer.visualize_best_available_clusters(
                    n_to_vis, max_classes_per_cluster
                )
            except Exception as exc:
                logging.error(f"Error in adaptive cluster visualization: {exc}")

            try:
                overlap_df = visualizer.get_class_cluster_overlap()
                overlap_records = (
                    overlap_df.to_dict("records") if not overlap_df.empty else []
                )
            except Exception as exc:
                logging.warning(f"Could not generate class overlap: {exc}")
                overlap_records = []

            results["visualization"] = {
                "cluster_summary": summary_df.to_dict("records"),
                "cluster_analysis": visualizer.cluster_analysis,
                "class_cluster_overlap": overlap_records,
            }

        logging.info(
            f"Analysis {phase} - Best reduction: {best_method}, "
            f"Best clustering: {best_clustering_method}"
        )
        return results

    def _build_comparison_summary(
        self,
        baseline_analysis: dict[str, Any],
        finetuned_analysis: dict[str, Any],
        include_extended_metrics: bool = False,
    ) -> dict[str, Any]:
        """Build a comparison payload between baseline and fine-tuned analyses.

        Args:
            baseline_analysis: Baseline analysis dictionary.
            finetuned_analysis: Fine-tuned analysis dictionary.
            include_extended_metrics: Whether to include silhouette and NMI deltas.

        Returns:
            Comparison summary dictionary.
        """
        baseline_clustering = baseline_analysis["clustering"]["comparison_df"]
        finetuned_clustering = finetuned_analysis["clustering"]["comparison_df"]

        comparison: dict[str, Any] = {
            "reduction_methods": {
                "baseline_best": baseline_analysis["reduction"]["best_method"],
                "finetuned_best": finetuned_analysis["reduction"]["best_method"],
            },
            "clustering_methods": {
                "baseline_best": baseline_analysis["clustering"]["best_method"],
                "finetuned_best": finetuned_analysis["clustering"]["best_method"],
            },
            "clustering_metrics_comparison": self._compare_clustering_metrics(
                baseline_clustering, finetuned_clustering
            ),
        }

        if baseline_clustering and finetuned_clustering:
            baseline_best = max(
                baseline_clustering,
                key=lambda x: x.get("adjusted_rand_score", 0),
            )
            finetuned_best = max(
                finetuned_clustering,
                key=lambda x: x.get("adjusted_rand_score", 0),
            )
            improvement: dict[str, Any] = {
                "baseline_ari": baseline_best.get("adjusted_rand_score", 0),
                "finetuned_ari": finetuned_best.get("adjusted_rand_score", 0),
                "ari_improvement": finetuned_best.get("adjusted_rand_score", 0)
                - baseline_best.get("adjusted_rand_score", 0),
            }
            if include_extended_metrics:
                improvement.update(
                    {
                        "baseline_silhouette": baseline_best.get("silhouette_score", 0),
                        "finetuned_silhouette": finetuned_best.get(
                            "silhouette_score", 0
                        ),
                        "silhouette_improvement": finetuned_best.get(
                            "silhouette_score", 0
                        )
                        - baseline_best.get("silhouette_score", 0),
                        "baseline_nmi": baseline_best.get("normalized_mutual_info", 0),
                        "finetuned_nmi": finetuned_best.get(
                            "normalized_mutual_info", 0
                        ),
                        "nmi_improvement": finetuned_best.get(
                            "normalized_mutual_info", 0
                        )
                        - baseline_best.get("normalized_mutual_info", 0),
                    }
                )
            comparison["performance_improvement"] = improvement

        return comparison

    def compare_results(self) -> dict[str, Any]:
        """Compare baseline and fine-tuned analyses stored on this pipeline.

        Returns:
            Comparison results dictionary.

        Raises:
            EmbeddingsPipelineError: If either analysis has not been run yet.
        """
        if (
            "baseline_analysis" not in self.results
            or "finetuned_analysis" not in self.results
        ):
            raise EmbeddingsPipelineError(
                "Both analyses (baseline and finetuned) must be completed first."
            )

        comparison = self._build_comparison_summary(
            self.results["baseline_analysis"],
            self.results["finetuned_analysis"],
            include_extended_metrics=False,
        )
        self.results["comparison"] = comparison
        return comparison

    def _compare_clustering_metrics(
        self,
        baseline_results: list[dict[str, Any]],
        finetuned_results: list[dict[str, Any]],
    ) -> dict[str, dict[str, float]]:
        """Compare summary statistics for key clustering metrics.

        Args:
            baseline_results: List of baseline method metric dicts.
            finetuned_results: List of fine-tuned method metric dicts.

        Returns:
            Dictionary mapping metric name to aggregate comparison stats.
        """
        if not baseline_results or not finetuned_results:
            return {}

        metrics = [
            "adjusted_rand_score",
            "silhouette_score",
            "calinski_harabasz_score",
        ]
        comparison: dict[str, dict[str, float]] = {}

        for metric in metrics:
            baseline_values = [float(r.get(metric, 0)) for r in baseline_results]
            finetuned_values = [float(r.get(metric, 0)) for r in finetuned_results]
            comparison[metric] = {
                "baseline_max": max(baseline_values),
                "baseline_mean": float(np.mean(baseline_values)),
                "finetuned_max": max(finetuned_values),
                "finetuned_mean": float(np.mean(finetuned_values)),
                "improvement_max": max(finetuned_values) - max(baseline_values),
                "improvement_mean": float(
                    np.mean(finetuned_values) - np.mean(baseline_values)
                ),
            }

        return comparison

    def _save_phase_visualizations(
        self,
        visualizer: ClusterVisualizer | None,
        experiment_dir: Path,
        phase: str,
    ) -> None:
        """Persist saved cluster visualizations for a given phase.

        Args:
            visualizer: Phase ``ClusterVisualizer`` instance or ``None``.
            experiment_dir: Temporary experiment directory.
            phase: ``'baseline'`` or ``'finetuned'``.
        """
        if visualizer is None:
            return
        try:
            visualizations_dir = experiment_dir / "visualizations" / phase
            saved_files = visualizer.save_visualizations(
                visualizations_dir,
                n_pure_clusters=5,
                n_mixed_clusters=5,
                n_images_per_cluster=6,
            )
            logging.info(f"{phase.capitalize()} visualizations saved: {saved_files}")
        except Exception as exc:
            logging.warning(f"Could not save {phase} visualizations: {exc}")

    def save_results(self, save_dir: str | Path = "results") -> Path:
        """Save all pipeline outputs and compress them into a ZIP archive.

        Args:
            save_dir: Output base directory.

        Returns:
            Path to the created ZIP archive.
        """
        save_dir = Path(save_dir)
        experiment_dir = save_dir / self.experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)

        safe_json_dump(self.config, experiment_dir / "config.json")
        self.results["end_time"] = datetime.now().isoformat()
        safe_json_dump(self.results.copy(), experiment_dir / "results.json")

        if self.baseline_embeddings is not None:
            np.save(
                experiment_dir / "baseline_embeddings.npy",
                self.baseline_embeddings.numpy(),
            )
        if self.finetuned_embeddings is not None:
            np.save(
                experiment_dir / "finetuned_embeddings.npy",
                self.finetuned_embeddings.numpy(),
            )
        if self.baseline_labels is not None:
            np.save(experiment_dir / "labels.npy", self.baseline_labels.numpy())

        if (
            "comparison" in self.results
            and "performance_improvement" in self.results["comparison"]
        ):
            pd.DataFrame(
                [self.results["comparison"]["performance_improvement"]]
            ).to_csv(experiment_dir / "performance_comparison.csv", index=False)

        self._save_phase_visualizations(
            self.baseline_visualizer, experiment_dir, "baseline"
        )
        self._save_phase_visualizations(
            self.finetuned_visualizer, experiment_dir, "finetuned"
        )

        zip_path = archive_directory_to_zip(
            experiment_dir,
            save_dir / f"{self.experiment_name}.zip",
            cleanup=True,
        )
        logging.info(f"Results saved to ZIP: {zip_path}")
        return zip_path

    def run_baseline_analysis_from_zip(self, zip_path: str | Path) -> dict[str, Any]:
        """Run baseline analysis using embeddings loaded from a ZIP archive.

        Args:
            zip_path: Path to the input ZIP archive.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.create_dataset_for_labels()
            self.load_embeddings_from_zip(zip_path)
            self.analyze_baseline_embeddings()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(f"Error in baseline analysis: {exc}") from exc

    def run_finetuned_analysis_from_zip(self, zip_path: str | Path) -> dict[str, Any]:
        """Run fine-tuned analysis using embeddings loaded from a ZIP archive.

        Args:
            zip_path: Path to the input ZIP archive.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If fine-tuned embeddings are missing or fail.
        """
        try:
            if self.baseline_labels is None:
                self.create_dataset_for_labels()
            self.load_embeddings_from_zip(zip_path)
            if self.finetuned_embeddings is None:
                raise EmbeddingsPipelineError(
                    "No fine-tuned embeddings found in the ZIP"
                )
            self.analyze_finetuned_embeddings()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(
                f"Error in fine-tuned analysis: {exc}"
            ) from exc

    def run_comparative_analysis_from_zip(self, zip_path: str | Path) -> dict[str, Any]:
        """Run comparative baseline vs fine-tuned analysis from a ZIP archive.

        Args:
            zip_path: Path to the input ZIP archive.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If fine-tuned embeddings are missing or fail.
        """
        try:
            self.create_dataset_for_labels()
            self.load_embeddings_from_zip(zip_path)
            if self.finetuned_embeddings is None:
                raise EmbeddingsPipelineError(
                    "Fine-tuned embeddings are required for comparative analysis"
                )
            self.analyze_baseline_embeddings()
            self.analyze_finetuned_embeddings()
            self.compare_results()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(
                f"Error in comparative analysis: {exc}"
            ) from exc

    def run_full_analysis_from_zip(self, zip_path: str | Path) -> dict[str, Any]:
        """Run the full comparative analysis from a ZIP archive.

        Args:
            zip_path: Path to the input ZIP archive.

        Returns:
            Pipeline results dictionary.
        """
        return self.run_comparative_analysis_from_zip(zip_path)

    def run_baseline_analysis_from_files(
        self, baseline_embeddings_path: str | Path
    ) -> dict[str, Any]:
        """Run baseline analysis from a ``.pt`` embeddings file.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.create_dataset_for_labels()
            self.load_embeddings_from_files(baseline_embeddings_path, None)
            self.analyze_baseline_embeddings()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(f"Error in baseline analysis: {exc}") from exc

    def run_finetuned_analysis_from_files(
        self, finetuned_embeddings_path: str | Path
    ) -> dict[str, Any]:
        """Run fine-tuned analysis from a ``.pt`` embeddings file.

        Args:
            finetuned_embeddings_path: Path to fine-tuned embeddings.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If sibling baseline embeddings are missing or fail.
        """
        try:
            if self.baseline_labels is None:
                self.create_dataset_for_labels()
            baseline_path = (
                Path(finetuned_embeddings_path).parent / "baseline_embeddings.pt"
            )
            if not baseline_path.exists():
                raise EmbeddingsPipelineError(
                    f"Baseline embeddings not found at {baseline_path}"
                )
            self.load_embeddings_from_files(baseline_path, finetuned_embeddings_path)
            self.analyze_finetuned_embeddings()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(
                f"Error in fine-tuned analysis: {exc}"
            ) from exc

    def run_comparative_analysis_from_files(
        self,
        baseline_embeddings_path: str | Path,
        finetuned_embeddings_path: str | Path,
    ) -> dict[str, Any]:
        """Run comparative analysis from separate baseline and fine-tuned files.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.
            finetuned_embeddings_path: Path to fine-tuned embeddings.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.create_dataset_for_labels()
            self.load_embeddings_from_files(
                baseline_embeddings_path, finetuned_embeddings_path
            )
            self.analyze_baseline_embeddings()
            self.analyze_finetuned_embeddings()
            self.compare_results()
            zip_result_path = self.save_results()
            self.results["saved_to"] = str(zip_result_path)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(
                f"Error in comparative analysis: {exc}"
            ) from exc

    def run_full_analysis_from_files(
        self,
        baseline_embeddings_path: str | Path,
        finetuned_embeddings_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run baseline or comparative analysis from embedding files.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.
            finetuned_embeddings_path: Optional path to fine-tuned embeddings.

        Returns:
            Pipeline results dictionary.
        """
        if finetuned_embeddings_path is None:
            return self.run_baseline_analysis_from_files(baseline_embeddings_path)
        return self.run_comparative_analysis_from_files(
            baseline_embeddings_path, finetuned_embeddings_path
        )

    def load_results_from_zip(self, zip_path: str | Path) -> dict[str, Any]:
        """Load saved ``results.json`` from a results ZIP archive.

        Args:
            zip_path: Path to the ZIP archive.

        Returns:
            Loaded results dictionary.

        Raises:
            EmbeddingsPipelineError: If archive or ``results.json`` is missing.
        """
        zip_path = Path(zip_path)
        if not zip_path.exists():
            raise EmbeddingsPipelineError(f"ZIP file not found: {zip_path}")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(temp_path)

            results_files = list(temp_path.rglob("results.json"))
            if not results_files:
                raise EmbeddingsPipelineError("results.json not found in the ZIP")

            with open(results_files[0], encoding="utf-8") as f:
                loaded_results: dict[str, Any] = json.load(f)
            return loaded_results

    def compare_saved_results(
        self,
        baseline_zip_path: str | Path,
        finetuned_zip_path: str | Path,
        save_comparison: bool = True,
    ) -> dict[str, Any]:
        """Compare saved analyses from two separate results ZIP archives.

        Args:
            baseline_zip_path: Path to baseline results ZIP.
            finetuned_zip_path: Path to fine-tuned results ZIP.
            save_comparison: Whether to persist comparison JSON and CSV files.

        Returns:
            Comparison summary dictionary.

        Raises:
            EmbeddingsPipelineError: If required analyses are missing or load fails.
        """
        try:
            baseline_results = self.load_results_from_zip(baseline_zip_path)
            finetuned_results = self.load_results_from_zip(finetuned_zip_path)

            if "baseline_analysis" not in baseline_results:
                raise EmbeddingsPipelineError(
                    "The baseline ZIP does not contain a baseline analysis"
                )
            if "finetuned_analysis" not in finetuned_results:
                raise EmbeddingsPipelineError(
                    "The fine-tuned ZIP does not contain a fine-tuned analysis"
                )

            comparison = self._build_comparison_summary(
                baseline_results["baseline_analysis"],
                finetuned_results["finetuned_analysis"],
                include_extended_metrics=True,
            )
            comparison["baseline_zip"] = str(baseline_zip_path)
            comparison["finetuned_zip"] = str(finetuned_zip_path)
            comparison["comparison_timestamp"] = datetime.now().isoformat()

            if save_comparison:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                comparison_name = f"comparison_{timestamp}"
                save_dir = PROJECT_ROOT / "results"
                save_dir.mkdir(parents=True, exist_ok=True)
                safe_json_dump(comparison, save_dir / f"{comparison_name}.json")
                if "performance_improvement" in comparison:
                    pd.DataFrame([comparison["performance_improvement"]]).to_csv(
                        save_dir / f"{comparison_name}.csv", index=False
                    )

            return comparison

        except Exception as exc:
            raise EmbeddingsPipelineError(f"Error comparing results: {exc}") from exc

    def __str__(self) -> str:
        """Return a readable string representation of the pipeline.

        Returns:
            Formatted summary string.
        """
        return f"EmbeddingsPipeline(experiment={self.experiment_name})"

    def __repr__(self) -> str:
        """Return a detailed string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return (
            f"EmbeddingsPipeline("
            f"experiment={self.experiment_name}, "
            f"dataset={'yes' if self.dataset_dict else 'no'}, "
            f"baseline={'yes' if self.baseline_embeddings is not None else 'no'}, "
            f"finetuned={'yes' if self.finetuned_embeddings is not None else 'no'})"
        )


def create_embeddings_pipeline(
    config: dict[str, Any],
    df: pd.DataFrame,
    experiment_name: str | None = None,
) -> EmbeddingsPipeline:
    """Create an ``EmbeddingsPipeline`` with the given configuration.

    Args:
        config: Pipeline configuration dictionary.
        df: DataFrame with dataset records.
        experiment_name: Optional experiment name.

    Returns:
        Configured ``EmbeddingsPipeline`` instance.
    """
    return EmbeddingsPipeline(config, df, experiment_name)
