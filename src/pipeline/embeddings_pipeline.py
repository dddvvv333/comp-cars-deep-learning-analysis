"""Stage 2 (CPU) embeddings analysis pipeline.

Loads extracted embeddings and split metadata from plain Stage 1 directories
(or standalone ``.npy``/``.pt`` files), runs dimensionality reduction,
clustering optimization, visualization, baseline comparison, and persists plain
output directories. Falls back to reconstructing validation labels from
``dataset.csv`` only when legacy Stage 1 directories lack ``labels.npy``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.clustering import (
    ClusteringAnalyzer,
    ClusterVisualizer,
    DimensionalityReducer,
)
from src.config.defaults import (
    DEFAULT_CLUSTERING_METHODS,
    DEFAULT_CLUSTERING_TRIALS,
    DEFAULT_EVALUATE_RETRIEVAL,
    DEFAULT_EVALUATE_TEST,
    DEFAULT_GENERATE_VISUALIZATIONS,
    DEFAULT_HPO_MODE,
    DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ,
    DEFAULT_MIN_IMAGES,
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_N_CLUSTERS_TO_VISUALIZE,
    DEFAULT_N_JOBS,
    DEFAULT_REDUCER_BATCH_SIZE,
    DEFAULT_REDUCER_METHODS,
    DEFAULT_REDUCER_TRIALS,
    DEFAULT_RETRIEVAL_ALPHA_QE,
    DEFAULT_RETRIEVAL_RERANK,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_USE_INCREMENTAL,
    DEFAULT_VAL_RATIO,
    DEFAULT_VIEWS,
)
from src.config.loader import merge_stage_configs
from src.data.car_dataset import CarDataset
from src.utils.io_utils import load_embedding_array, to_numpy
from src.utils.json_utils import safe_json_dump
from src.utils.logging import (
    MetricLogger,
    experiment_log_files,
    get_logger,
    log_context,
    log_metrics,
)
from src.utils.reproducibility import collect_run_metadata, seed_everything

logger = get_logger(__name__)

__all__ = [
    "EmbeddingsPipeline",
    "EmbeddingsPipelineError",
    "create_embeddings_pipeline",
]


class EmbeddingsPipelineError(Exception):
    """Custom exception for Stage 2 embeddings analysis pipeline errors."""


class EmbeddingsPipeline:
    """CPU pipeline for analyzing embeddings extracted in Stage 1.

    Attributes:
        config: Pipeline configuration dictionary.
        df: Optional dataset DataFrame used only for legacy label recovery.
        experiment_name: Experiment identifier string.
        baseline_embeddings: Loaded baseline embedding array.
        baseline_labels: Ground-truth validation labels array.
        finetuned_embeddings: Loaded fine-tuned embedding array.
        class_names: Ordered class names corresponding to integer labels.
        val_samples: Serialized or dataset validation sample metadata.
        results: Dictionary storing analysis outputs.
    """

    def __init__(
        self,
        config: dict[str, Any],
        df: pd.DataFrame | None = None,
        experiment_name: str | None = None,
    ) -> None:
        """Initialize the embeddings analysis pipeline.

        Args:
            config: Stage 2 clustering configuration (optionally merged with
                Stage 1 metadata).
            df: Optional dataset DataFrame required only when legacy Stage 1
                directories do not contain ``labels.npy``.
            experiment_name: Optional experiment name.
        """
        self.config = config
        self.df = df
        self.experiment_name = (
            experiment_name or f"embeddings_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        self.dataset_dict: dict[str, Any] | None = None
        self.baseline_embeddings: np.ndarray | None = None
        self.baseline_labels: np.ndarray | None = None
        self.finetuned_embeddings: np.ndarray | None = None
        self.baseline_test_embeddings: np.ndarray | None = None
        self.finetuned_test_embeddings: np.ndarray | None = None
        self.test_labels: np.ndarray | None = None
        self.test_class_names: list[str] | None = None
        self.test_samples: list[Any] | None = None
        self.class_names: list[str] | None = None
        self.val_samples: list[Any] | None = None
        self.baseline_info: dict[str, Any] | None = None
        self.finetuned_info: dict[str, Any] | None = None
        self.baseline_visualizer: ClusterVisualizer | None = None
        self.finetuned_visualizer: ClusterVisualizer | None = None
        self._phase_reduced_embeddings: dict[str, dict[str, np.ndarray]] = {}
        self._phase_cluster_labels: dict[str, dict[str, np.ndarray]] = {}
        self._phase_test_reduced: dict[str, np.ndarray] = {}
        self._phase_test_cluster_labels: dict[str, np.ndarray] = {}

        self.results: dict[str, Any] = {
            "config": config.copy(),
            "experiment_name": self.experiment_name,
            "start_time": datetime.now().isoformat(),
        }
        logger.info(f"Initialized EmbeddingsPipeline: {self.experiment_name}")

    def load_split_metadata_from_dir(self, directory: str | Path) -> bool:
        """Load precomputed validation labels and metadata from a directory.

        Args:
            directory: Stage 1 experiment directory.

        Returns:
            ``True`` if ``labels.npy`` was found and loaded; ``False`` otherwise.
        """
        exp_dir = Path(directory)
        labels_path = exp_dir / "labels.npy"
        if not labels_path.exists():
            return False

        self.baseline_labels = np.asarray(np.load(labels_path), dtype=np.int64)
        metadata_path = exp_dir / "split_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, encoding="utf-8") as file_handle:
                metadata: dict[str, Any] = json.load(file_handle)
            raw_class_names = metadata.get("class_names")
            if isinstance(raw_class_names, list):
                self.class_names = [str(name) for name in raw_class_names]
            raw_samples = metadata.get("samples")
            if isinstance(raw_samples, list):
                self.val_samples = raw_samples
            self.results["dataset_info"] = {
                "split": metadata.get("split", "val"),
                "val_samples": int(len(self.baseline_labels)),
                "num_classes": (
                    len(self.class_names) if self.class_names is not None else None
                ),
                "source": "split_metadata.json",
            }
        else:
            self.results["dataset_info"] = {
                "val_samples": int(len(self.baseline_labels)),
                "source": "labels.npy",
            }

        test_labels_path = exp_dir / "test_labels.npy"
        if test_labels_path.exists():
            self.test_labels = np.asarray(np.load(test_labels_path), dtype=np.int64)
            self.results["dataset_info"]["test_samples"] = int(len(self.test_labels))
            test_meta_path = exp_dir / "test_split_metadata.json"
            if test_meta_path.exists():
                with open(test_meta_path, encoding="utf-8") as file_handle:
                    test_meta: dict[str, Any] = json.load(file_handle)
                raw_test_names = test_meta.get("class_names")
                if isinstance(raw_test_names, list):
                    self.test_class_names = [str(n) for n in raw_test_names]
                raw_test_samples = test_meta.get("samples")
                if isinstance(raw_test_samples, list):
                    self.test_samples = raw_test_samples

        logger.info(
            f"Loaded split metadata from {exp_dir} "
            f"({len(self.baseline_labels)} samples)"
        )
        return True

    def create_dataset_for_labels(self) -> None:
        """Reconstruct validation labels from ``self.df`` for legacy runs.

        Instantiates ``CarDataset`` directly with ``transform=None`` so no
        PyTorch DataLoaders or torchvision transforms are built.

        Raises:
            EmbeddingsPipelineError: If ``self.df`` was not supplied.
        """
        if self.df is None:
            raise EmbeddingsPipelineError(
                "No labels.npy found and no dataset DataFrame was provided for "
                "legacy label reconstruction."
            )

        logger.info("Reconstructing validation labels from dataset DataFrame...")
        dataset = CarDataset(
            df=self.df,
            views=self.config.get("views", DEFAULT_VIEWS),
            class_granularity=self.config.get("class_granularity", "model+year"),
            min_images=self.config.get("min_images", DEFAULT_MIN_IMAGES),
            train_ratio=self.config.get("train_ratio", DEFAULT_TRAIN_RATIO),
            val_ratio=self.config.get("val_ratio", DEFAULT_VAL_RATIO),
            test_ratio=self.config.get("test_ratio", DEFAULT_TEST_RATIO),
            seed=self.config.get("seed", DEFAULT_SEED),
            transform=None,
            model_type="vision",
            description_include="",
            include_oneshot_in_test=False,
        )
        dataset.set_split("val")
        split_meta = dataset.get_split_metadata("val")

        self.dataset_dict = {"dataset": dataset}
        self.baseline_labels = split_meta["labels"]
        self.class_names = split_meta["class_names"]
        self.val_samples = split_meta["samples"]
        self.results["dataset_info"] = {
            "num_training_classes": dataset.get_num_classes_for_training(),
            "num_total_classes": dataset.get_total_num_classes(),
            "val_samples": len(dataset.val_samples),
            "views": dataset.views,
            "num_regular_classes": len(dataset.regular_classes),
            "num_oneshot_classes": len(dataset.oneshot_classes),
            "source": "legacy_car_dataset",
        }
        logger.info(f"Labels reconstructed - val samples: {len(dataset.val_samples)}")

    def load_embeddings_from_files(
        self,
        baseline_embeddings_path: str | Path | None = None,
        finetuned_embeddings_path: str | Path | None = None,
        labels_path: str | Path | None = None,
    ) -> None:
        """Load baseline and/or fine-tuned embeddings from ``.npy`` or ``.pt`` files.

        Args:
            baseline_embeddings_path: Optional path to baseline embeddings.
            finetuned_embeddings_path: Optional path to fine-tuned embeddings.
            labels_path: Optional path to a ``labels.npy`` file.

        Raises:
            EmbeddingsPipelineError: If neither file is provided, a file is
                missing, or embedding shapes do not match.
        """
        if baseline_embeddings_path is None and finetuned_embeddings_path is None:
            raise EmbeddingsPipelineError(
                "At least one of baseline_embeddings_path or "
                "finetuned_embeddings_path must be provided."
            )

        new_baseline = self.baseline_embeddings
        new_finetuned = self.finetuned_embeddings
        new_baseline_info = self.baseline_info
        new_finetuned_info = self.finetuned_info
        new_labels = self.baseline_labels

        if baseline_embeddings_path is not None:
            baseline_path = Path(baseline_embeddings_path)
            if not baseline_path.exists():
                raise EmbeddingsPipelineError(
                    f"Baseline embeddings file not found: {baseline_path}"
                )
            new_baseline = load_embedding_array(baseline_path, np.float32)
            new_baseline_info = {
                "path": str(baseline_path),
                "shape": list(new_baseline.shape),
                "dtype": str(new_baseline.dtype),
            }

        if finetuned_embeddings_path is not None:
            finetuned_path = Path(finetuned_embeddings_path)
            if not finetuned_path.exists():
                raise EmbeddingsPipelineError(
                    f"Fine-tuned embeddings file not found: {finetuned_path}"
                )
            new_finetuned = load_embedding_array(finetuned_path, np.float32)
            new_finetuned_info = {
                "path": str(finetuned_path),
                "shape": list(new_finetuned.shape),
                "dtype": str(new_finetuned.dtype),
            }

        if (
            new_baseline is not None
            and new_finetuned is not None
            and new_baseline.shape != new_finetuned.shape
        ):
            raise EmbeddingsPipelineError(
                "Embedding shapes do not match: "
                f"baseline {new_baseline.shape} vs "
                f"finetuned {new_finetuned.shape}"
            )

        if labels_path is not None:
            resolved_labels = Path(labels_path)
            if not resolved_labels.exists():
                raise EmbeddingsPipelineError(
                    f"Labels file not found: {resolved_labels}"
                )
            new_labels = np.asarray(np.load(resolved_labels), dtype=np.int64)

        self.baseline_embeddings = new_baseline
        self.finetuned_embeddings = new_finetuned
        self.baseline_info = new_baseline_info
        self.finetuned_info = new_finetuned_info
        self.baseline_labels = new_labels

        self.results["embeddings_info"] = {
            "baseline": self.baseline_info,
            "finetuned": self.finetuned_info,
        }

    @staticmethod
    def _resolve_embedding_file(directory: Path, stem: str) -> Path | None:
        """Resolve an embedding file preferring ``.npy`` over ``.pt``."""
        for suffix in (".npy", ".pt"):
            candidate = directory / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
        return None

    def load_from_experiment_dir(
        self,
        experiment_dir: str | Path,
        *,
        load_baseline: bool = True,
        load_finetuned: bool = True,
    ) -> None:
        """Load embeddings, config, and labels from a Stage 1 directory.

        Merges Stage 1 ``config.json`` beneath the Stage 2 clustering config so
        downstream extraction scripts can join training and clustering records.

        Args:
            experiment_dir: Plain Stage 1 output directory.
            load_baseline: Whether to load baseline embeddings.
            load_finetuned: Whether to load fine-tuned embeddings.

        Raises:
            EmbeddingsPipelineError: If the directory or requested embedding
                files are missing.
        """
        exp_dir = Path(experiment_dir)
        if not exp_dir.exists():
            raise EmbeddingsPipelineError(f"Experiment directory not found: {exp_dir}")

        config_path = exp_dir / "config.json"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as file_handle:
                stage1_config: dict[str, Any] = json.load(file_handle)
            self.results["original_config"] = stage1_config
            self.config = merge_stage_configs(stage1_config, self.config)
            self.results["config"] = self.config.copy()

        baseline_path = (
            self._resolve_embedding_file(exp_dir, "baseline_embeddings")
            if load_baseline
            else None
        )
        finetuned_path = (
            self._resolve_embedding_file(exp_dir, "finetuned_embeddings")
            if load_finetuned
            else None
        )

        if load_baseline and baseline_path is None:
            raise EmbeddingsPipelineError(
                f"baseline_embeddings (.npy or .pt) not found in {exp_dir}"
            )
        if load_finetuned and finetuned_path is None:
            raise EmbeddingsPipelineError(
                f"finetuned_embeddings (.npy or .pt) not found in {exp_dir}"
            )

        self.load_embeddings_from_files(
            baseline_embeddings_path=baseline_path,
            finetuned_embeddings_path=finetuned_path,
        )

        if load_baseline:
            baseline_test_path = self._resolve_embedding_file(
                exp_dir, "baseline_test_embeddings"
            )
            if baseline_test_path is not None:
                self.baseline_test_embeddings = load_embedding_array(
                    baseline_test_path, np.float32
                )
        if load_finetuned:
            finetuned_test_path = self._resolve_embedding_file(
                exp_dir, "finetuned_test_embeddings"
            )
            if finetuned_test_path is not None:
                self.finetuned_test_embeddings = load_embedding_array(
                    finetuned_test_path, np.float32
                )

        if not self.load_split_metadata_from_dir(exp_dir):
            self.create_dataset_for_labels()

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
                "Run load_embeddings_from_files() or load_from_experiment_dir() first."
            )
        if self.baseline_labels is None:
            raise EmbeddingsPipelineError(
                "Labels not available. Run load_split_metadata_from_dir() or "
                "create_dataset_for_labels() first."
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
                "Run load_embeddings_from_files() or load_from_experiment_dir() first."
            )
        if self.baseline_labels is None:
            raise EmbeddingsPipelineError(
                "Labels not available. Run load_split_metadata_from_dir() or "
                "create_dataset_for_labels() first."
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
        embeddings: np.ndarray,
        labels: np.ndarray,
        phase: str,
    ) -> dict[str, Any]:
        """Run CPU dimensionality reduction, clustering, and visualization.

        Args:
            embeddings: Embeddings matrix of shape ``(N, D)``.
            labels: Ground-truth labels array of shape ``(N,)``.
            phase: ``'baseline'`` or ``'finetuned'``.

        Returns:
            Analysis results dictionary.

        Raises:
            ValueError: If clustering produces no results.
        """
        results: dict[str, Any] = {}
        seed = int(self.config.get("seed", DEFAULT_SEED))
        n_jobs = int(self.config.get("n_jobs", DEFAULT_N_JOBS))

        optuna_n_jobs = int(self.config.get("optuna_n_jobs", 1))
        optuna_storage = self.config.get("optuna_storage")
        raw_spaces = self.config.get("search_spaces")
        search_spaces: dict[str, dict[str, Any]] | None = (
            raw_spaces if isinstance(raw_spaces, dict) else None
        )

        reducer = DimensionalityReducer(
            embeddings=embeddings,
            labels=labels,
            seed=seed,
            optimizer_trials=int(
                self.config.get("reducer_trials", DEFAULT_REDUCER_TRIALS)
            ),
            available_methods=self.config.get(
                "reducer_methods", list(DEFAULT_REDUCER_METHODS)
            ),
            n_jobs=n_jobs,
            use_incremental=bool(
                self.config.get("use_incremental", DEFAULT_USE_INCREMENTAL)
            ),
            batch_size=int(
                self.config.get("reducer_batch_size", DEFAULT_REDUCER_BATCH_SIZE)
            ),
            optuna_n_jobs=optuna_n_jobs,
            optuna_storage=optuna_storage,
            search_spaces=search_spaces,
        )
        reduction_arrays = reducer.reduce_all()
        best_method, best_embeddings = reducer.get_best_result()
        self._phase_reduced_embeddings[phase] = reduction_arrays
        best_red_params = dict(reducer.best_params.get(best_method, {}))
        results["reduction"] = {
            "scores": dict(reducer.scores),
            "best_method": best_method,
            "best_params": best_red_params,
            "best_embeddings_shape": list(best_embeddings.shape),
            "topology_metrics": dict(reducer.topology_metrics),
            "runtimes": dict(reducer.runtimes),
        }

        clustering = ClusteringAnalyzer(
            embeddings=best_embeddings,
            true_labels=labels,
            seed=seed,
            optimizer_trials=int(
                self.config.get("clustering_trials", DEFAULT_CLUSTERING_TRIALS)
            ),
            available_methods=self.config.get(
                "clustering_methods", list(DEFAULT_CLUSTERING_METHODS)
            ),
            n_jobs=n_jobs,
            optuna_n_jobs=optuna_n_jobs,
            optuna_storage=optuna_storage,
            search_spaces=search_spaces,
            hpo_mode=str(self.config.get("hpo_mode", DEFAULT_HPO_MODE)),
        )
        clustering_results = clustering.cluster_all()
        if not clustering_results:
            raise ValueError(f"Could not generate clustering results for {phase}")

        self._phase_cluster_labels[phase] = clustering_results
        comparison_df = clustering.compare_methods()
        best_clustering_method, best_cluster_labels = clustering.get_best_result()
        best_clu_params = dict(clustering.best_params.get(best_clustering_method, {}))
        results["clustering"] = {
            "results": {
                method: {
                    "n_clusters": int(len(np.unique(lbls[lbls != -1]))),
                    "n_noise_points": int(np.sum(lbls == -1)),
                }
                for method, lbls in clustering_results.items()
            },
            "comparison_df": comparison_df.to_dict("records"),
            "best_method": best_clustering_method,
            "best_params": best_clu_params,
            "runtimes": dict(clustering.runtimes),
        }

        if bool(self.config.get("evaluate_retrieval", DEFAULT_EVALUATE_RETRIEVAL)):
            from src.evaluation.retrieval_benchmark import run_retrieval_benchmark

            use_rerank = bool(
                self.config.get("retrieval_rerank", DEFAULT_RETRIEVAL_RERANK)
            )
            use_alpha_qe = bool(
                self.config.get("retrieval_alpha_qe", DEFAULT_RETRIEVAL_ALPHA_QE)
            )
            retrieval_res = run_retrieval_benchmark(
                embeddings,
                labels,
                use_alpha_qe=use_alpha_qe,
                use_rerank=use_rerank,
                seed=seed,
            )
            results["retrieval_evaluation"] = retrieval_res
            ver = retrieval_res.get("verification", {})
            log_metrics(
                {
                    "mAP": float(retrieval_res.get("mAP", 0.0)),
                    "recall@1": float(retrieval_res.get("recall@1", 0.0)),
                    "roc_auc": float(ver.get("roc_auc", 0.0)),
                    "eer": float(ver.get("eer", 1.0)),
                },
                phase=f"retrieval/{phase}",
                logger=logger,
            )
            test_emb_ret = (
                self.baseline_test_embeddings
                if phase == "baseline"
                else self.finetuned_test_embeddings
            )
            if (
                test_emb_ret is not None
                and self.test_labels is not None
                and len(test_emb_ret) == len(self.test_labels)
                and len(test_emb_ret) >= 2
            ):
                test_ret = run_retrieval_benchmark(
                    test_emb_ret,
                    self.test_labels,
                    use_alpha_qe=use_alpha_qe,
                    use_rerank=use_rerank,
                    seed=seed,
                )
                results["test_retrieval_evaluation"] = test_ret

        if bool(self.config.get("evaluate_test", DEFAULT_EVALUATE_TEST)):
            test_emb = (
                self.baseline_test_embeddings
                if phase == "baseline"
                else self.finetuned_test_embeddings
            )
            if (
                test_emb is not None
                and self.test_labels is not None
                and len(test_emb) == len(self.test_labels)
            ):
                logger.info(
                    f"Running one-shot held-out test evaluation for {phase} "
                    f"({len(self.test_labels)} samples) using frozen val params..."
                )
                test_reduced = DimensionalityReducer.apply_with_params(
                    test_emb,
                    best_method,
                    best_red_params,
                    seed=seed,
                    n_jobs=n_jobs,
                    use_incremental=bool(
                        self.config.get("use_incremental", DEFAULT_USE_INCREMENTAL)
                    ),
                    batch_size=int(
                        self.config.get(
                            "reducer_batch_size", DEFAULT_REDUCER_BATCH_SIZE
                        )
                    ),
                )
                test_cluster_labels, test_metrics = (
                    ClusteringAnalyzer.evaluate_with_params(
                        test_reduced,
                        self.test_labels,
                        best_clustering_method,
                        best_clu_params,
                        seed=seed,
                        n_jobs=n_jobs,
                    )
                )
                self._phase_test_reduced[phase] = test_reduced
                self._phase_test_cluster_labels[phase] = test_cluster_labels
                results["test_evaluation"] = {
                    "reduction_method": best_method,
                    "reduction_params": best_red_params,
                    "clustering_method": best_clustering_method,
                    "clustering_params": best_clu_params,
                    "n_samples": int(len(self.test_labels)),
                    "metrics": test_metrics,
                }
                log_metrics(test_metrics, phase=f"test/{phase}", logger=logger)
            else:
                logger.info(
                    f"Skipping held-out test evaluation for {phase} "
                    "(test embeddings or labels not present)."
                )

        should_visualize = bool(
            self.config.get("generate_visualizations", DEFAULT_GENERATE_VISUALIZATIONS)
        )
        if should_visualize and self.class_names is not None:
            visualizer = ClusterVisualizer(
                embeddings=best_embeddings,
                cluster_labels=best_cluster_labels,
                true_labels=labels,
                val_samples=self.val_samples or [],
                label_encoder=self.class_names,
                seed=seed,
            )
            if phase == "baseline":
                self.baseline_visualizer = visualizer
            elif phase == "finetuned":
                self.finetuned_visualizer = visualizer

            visualizer.print_cluster_statistics()
            summary_df = clustering.get_cluster_summary(best_clustering_method)

            n_to_vis = int(
                self.config.get(
                    "n_clusters_to_visualize", DEFAULT_N_CLUSTERS_TO_VISUALIZE
                )
            )
            max_classes_per_cluster = int(
                self.config.get(
                    "max_classes_per_cluster_viz",
                    DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ,
                )
            )
            try:
                visualizer.visualize_best_available_clusters(
                    n_to_vis, max_classes_per_cluster, save_mode=True
                )
            except Exception as exc:
                logger.error(f"Error in adaptive cluster visualization: {exc}")

            try:
                overlap_df = visualizer.get_class_cluster_overlap()
                overlap_records = (
                    overlap_df.to_dict("records") if not overlap_df.empty else []
                )
            except Exception as exc:
                logger.warning(f"Could not generate class overlap: {exc}")
                overlap_records = []

            results["visualization"] = {
                "cluster_summary": summary_df.to_dict("records"),
                "cluster_analysis": visualizer.cluster_analysis,
                "class_cluster_overlap": overlap_records,
            }

        logger.info(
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

        base_test = baseline_analysis.get("test_evaluation", {}).get("metrics")
        fine_test = finetuned_analysis.get("test_evaluation", {}).get("metrics")
        if isinstance(base_test, dict) and isinstance(fine_test, dict):
            comparison["test_performance_improvement"] = {
                "baseline_ari": float(base_test.get("adjusted_rand_score", 0.0)),
                "finetuned_ari": float(fine_test.get("adjusted_rand_score", 0.0)),
                "ari_improvement": float(fine_test.get("adjusted_rand_score", 0.0))
                - float(base_test.get("adjusted_rand_score", 0.0)),
                "baseline_nmi": float(base_test.get("normalized_mutual_info", 0.0)),
                "finetuned_nmi": float(fine_test.get("normalized_mutual_info", 0.0)),
                "nmi_improvement": float(fine_test.get("normalized_mutual_info", 0.0))
                - float(base_test.get("normalized_mutual_info", 0.0)),
                "baseline_silhouette": float(base_test.get("silhouette_score", 0.0)),
                "finetuned_silhouette": float(fine_test.get("silhouette_score", 0.0)),
                "silhouette_improvement": float(fine_test.get("silhouette_score", 0.0))
                - float(base_test.get("silhouette_score", 0.0)),
                "baseline_purity": float(base_test.get("purity", 0.0)),
                "finetuned_purity": float(fine_test.get("purity", 0.0)),
                "purity_improvement": float(fine_test.get("purity", 0.0))
                - float(base_test.get("purity", 0.0)),
            }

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

    def compare_with_saved_baseline(
        self,
        baseline_results_path: str | Path,
    ) -> dict[str, Any]:
        """Compare fine-tuned analysis against a saved baseline ``results.json``.

        Args:
            baseline_results_path: Path to a baseline output directory or
                directly to its ``results.json`` file.

        Returns:
            Comparison summary dictionary.

        Raises:
            EmbeddingsPipelineError: If fine-tuned analysis or the baseline
                file is missing.
        """
        if "finetuned_analysis" not in self.results:
            raise EmbeddingsPipelineError(
                "Fine-tuned analysis must be completed before comparing to a baseline."
            )

        path = Path(baseline_results_path)
        results_file = path / "results.json" if path.is_dir() else path
        if not results_file.exists():
            raise EmbeddingsPipelineError(
                f"Baseline results.json not found: {results_file}"
            )

        with open(results_file, encoding="utf-8") as file_handle:
            baseline_results: dict[str, Any] = json.load(file_handle)

        if "baseline_analysis" not in baseline_results:
            raise EmbeddingsPipelineError(
                f"No baseline_analysis found in {results_file}"
            )

        comparison = self._build_comparison_summary(
            baseline_results["baseline_analysis"],
            self.results["finetuned_analysis"],
            include_extended_metrics=True,
        )
        comparison["baseline_source"] = str(results_file)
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
            experiment_dir: Output experiment directory.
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
            logger.info(f"{phase.capitalize()} visualizations saved: {saved_files}")
        except Exception as exc:
            logger.warning(f"Could not save {phase} visualizations: {exc}")

    def save_results(
        self,
        save_dir: str | Path = "results",
        *,
        output_dir: str | Path | None = None,
        analysis_type: str | None = None,
    ) -> Path:
        """Save all Stage 2 analysis outputs to a plain directory.

        Args:
            save_dir: Base output directory when ``output_dir`` is omitted.
            output_dir: Optional exact output directory path.
            analysis_type: Optional analysis label recorded in ``results.json``.

        Returns:
            Path to the output experiment directory.
        """
        experiment_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(save_dir) / self.experiment_name
        )
        experiment_dir.mkdir(parents=True, exist_ok=True)

        safe_json_dump(self.config, experiment_dir / "config.json")
        self.results["end_time"] = datetime.now().isoformat()
        if analysis_type is not None:
            self.results["analysis_type"] = analysis_type
        safe_json_dump(self.results.copy(), experiment_dir / "results.json")

        if self.baseline_embeddings is not None:
            np.save(
                experiment_dir / "baseline_embeddings.npy",
                to_numpy(self.baseline_embeddings, np.float32),
            )
        if self.finetuned_embeddings is not None:
            np.save(
                experiment_dir / "finetuned_embeddings.npy",
                to_numpy(self.finetuned_embeddings, np.float32),
            )
        if self.baseline_labels is not None:
            np.save(
                experiment_dir / "labels.npy",
                np.asarray(self.baseline_labels, dtype=np.int64),
            )

        for phase, arrays in self._phase_reduced_embeddings.items():
            if arrays:
                reduced_kwds: dict[str, Any] = dict(arrays)
                np.savez_compressed(
                    experiment_dir / f"{phase}_reduced_embeddings.npz",
                    **reduced_kwds,
                )
        for phase, label_arrays in self._phase_cluster_labels.items():
            if label_arrays:
                label_kwds: dict[str, Any] = dict(label_arrays)
                np.savez_compressed(
                    experiment_dir / f"{phase}_cluster_labels.npz",
                    **label_kwds,
                )
        if self.test_labels is not None:
            np.save(
                experiment_dir / "test_labels.npy",
                np.asarray(self.test_labels, dtype=np.int64),
            )
        for phase, test_red in self._phase_test_reduced.items():
            np.save(
                experiment_dir / f"{phase}_test_reduced_embeddings.npy",
                np.asarray(test_red, dtype=np.float32),
            )
        for phase, test_clu in self._phase_test_cluster_labels.items():
            np.save(
                experiment_dir / f"{phase}_test_cluster_labels.npy",
                np.asarray(test_clu, dtype=np.int32),
            )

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

        best_cfg: dict[str, Any] = {}
        for phase_key in ("baseline_analysis", "finetuned_analysis"):
            phase_data = self.results.get(phase_key)
            if isinstance(phase_data, dict):
                best_cfg[phase_key] = {
                    "best_reduction_method": phase_data.get("reduction", {}).get(
                        "best_method"
                    ),
                    "best_reduction_params": phase_data.get("reduction", {}).get(
                        "best_params", {}
                    ),
                    "best_clustering_method": phase_data.get("clustering", {}).get(
                        "best_method"
                    ),
                    "best_clustering_params": phase_data.get("clustering", {}).get(
                        "best_params", {}
                    ),
                }
        if best_cfg:
            import yaml

            (experiment_dir / "best_clustering_config.yaml").write_text(
                yaml.safe_dump(best_cfg, sort_keys=False), encoding="utf-8"
            )

        logger.info(f"Results saved to directory: {experiment_dir}")
        return experiment_dir

    def run_experiment_dir(
        self,
        finetuning_dir: str | Path,
        *,
        output_dir: str | Path | None = None,
        save_dir: str | Path = "results",
        mode: str = "full",
        baseline_results_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run Stage 2 analysis directly from a plain Stage 1 directory.

        Also records structured logs and ML metrics (``run.log``,
        ``events.jsonl``, and ``metrics.jsonl``) inside the output directory.

        Args:
            finetuning_dir: Plain Stage 1 output directory.
            output_dir: Optional exact Stage 2 output directory.
            save_dir: Base output directory when ``output_dir`` is omitted.
            mode: One of ``'full'``, ``'baseline'``, or ``'finetuned'``.
            baseline_results_dir: Optional directory containing a precomputed
                baseline ``results.json`` when ``mode='finetuned'``.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If ``mode`` is invalid or analysis fails.
        """
        if mode not in ("full", "baseline", "finetuned"):
            raise EmbeddingsPipelineError(
                f"Invalid mode '{mode}'. Expected 'full', 'baseline', or 'finetuned'."
            )

        experiment_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(save_dir) / self.experiment_name
        )
        with (
            log_context(
                stage="clustering",
                experiment=self.experiment_name,
                mode=mode,
            ),
            experiment_log_files(experiment_dir),
            MetricLogger(
                experiment_dir / "metrics.jsonl",
                logger=logger,
                mlflow_tracking_uri=self.config.get("mlflow_tracking_uri"),
                mlflow_experiment_name=str(
                    self.config.get(
                        "mlflow_experiment_name", DEFAULT_MLFLOW_EXPERIMENT_NAME
                    )
                ),
                mlflow_run_name=f"{self.experiment_name}_{mode}",
            ) as metric_logger,
        ):
            seed = int(self.config.get("seed", DEFAULT_SEED))
            seed_everything(seed)
            self.results["provenance"] = collect_run_metadata()
            metric_logger.log_hyperparams(self.config)
            try:
                self.load_from_experiment_dir(
                    finetuning_dir,
                    load_baseline=mode in ("full", "baseline"),
                    load_finetuned=mode in ("full", "finetuned"),
                )
                if mode in ("full", "baseline"):
                    self.analyze_baseline_embeddings()
                if mode in ("full", "finetuned"):
                    self.analyze_finetuned_embeddings()

                if mode == "full":
                    self.compare_results()
                elif mode == "finetuned" and baseline_results_dir is not None:
                    candidate = Path(baseline_results_dir)
                    results_file = (
                        candidate / "results.json" if candidate.is_dir() else candidate
                    )
                    if results_file.exists():
                        self.compare_with_saved_baseline(results_file)

                summary_metrics: dict[str, Any] = {}
                if (
                    "comparison" in self.results
                    and "performance_improvement" in self.results["comparison"]
                ):
                    summary_metrics = dict(
                        self.results["comparison"]["performance_improvement"]
                    )
                else:
                    phase_key = (
                        "baseline_analysis"
                        if mode == "baseline"
                        else "finetuned_analysis"
                    )
                    phase_data = self.results.get(phase_key, {})
                    if isinstance(phase_data, dict):
                        reduction_info = phase_data.get("reduction", {})
                        clustering_info = phase_data.get("clustering", {})
                        summary_metrics = {
                            "mode": mode,
                            "best_reduction": (
                                reduction_info.get("best_method")
                                if isinstance(reduction_info, dict)
                                else None
                            ),
                            "best_clustering": (
                                clustering_info.get("best_method")
                                if isinstance(clustering_info, dict)
                                else None
                            ),
                        }
                if summary_metrics:
                    metric_logger.log_summary(summary_metrics)

                saved_dir = self.save_results(
                    save_dir=save_dir,
                    output_dir=output_dir,
                    analysis_type="finetuned_only" if mode == "finetuned" else mode,
                )
                metric_logger.log_artifact(saved_dir / "results.json")
                self.results["saved_to"] = str(saved_dir)
                return self.results
            except EmbeddingsPipelineError as exc:
                self.results["error"] = str(exc)
                logger.error(f"Error in {mode} analysis: {exc}")
                raise
            except Exception as exc:
                self.results["error"] = str(exc)
                logger.error(f"Error in {mode} analysis: {exc}")
                raise EmbeddingsPipelineError(
                    f"Error in {mode} analysis: {exc}"
                ) from exc

    def _ensure_labels_for_files(self, labels_path: str | Path | None) -> None:
        """Ensure labels are loaded either from disk or via legacy DataFrame."""
        if labels_path is not None:
            return
        if self.baseline_labels is None:
            self.create_dataset_for_labels()

    def run_baseline_analysis_from_files(
        self,
        baseline_embeddings_path: str | Path,
        *,
        labels_path: str | Path | None = None,
        save_dir: str | Path = "results",
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run baseline analysis from a standalone embeddings file.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.
            labels_path: Optional path to ``labels.npy``.
            save_dir: Base output directory.
            output_dir: Optional exact output directory.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.load_embeddings_from_files(
                baseline_embeddings_path=baseline_embeddings_path,
                labels_path=labels_path,
            )
            self._ensure_labels_for_files(labels_path)
            self.analyze_baseline_embeddings()
            saved_dir = self.save_results(
                save_dir=save_dir, output_dir=output_dir, analysis_type="baseline"
            )
            self.results["saved_to"] = str(saved_dir)
            return self.results
        except Exception as exc:
            self.results["error"] = str(exc)
            raise EmbeddingsPipelineError(f"Error in baseline analysis: {exc}") from exc

    def run_finetuned_analysis_from_files(
        self,
        finetuned_embeddings_path: str | Path,
        *,
        labels_path: str | Path | None = None,
        save_dir: str | Path = "results",
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run fine-tuned-only analysis from a standalone embeddings file.

        Args:
            finetuned_embeddings_path: Path to fine-tuned embeddings.
            labels_path: Optional path to ``labels.npy``.
            save_dir: Base output directory.
            output_dir: Optional exact output directory.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.load_embeddings_from_files(
                finetuned_embeddings_path=finetuned_embeddings_path,
                labels_path=labels_path,
            )
            self._ensure_labels_for_files(labels_path)
            self.analyze_finetuned_embeddings()
            saved_dir = self.save_results(
                save_dir=save_dir, output_dir=output_dir, analysis_type="finetuned_only"
            )
            self.results["saved_to"] = str(saved_dir)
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
        *,
        labels_path: str | Path | None = None,
        save_dir: str | Path = "results",
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run comparative analysis from separate baseline and fine-tuned files.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.
            finetuned_embeddings_path: Path to fine-tuned embeddings.
            labels_path: Optional path to ``labels.npy``.
            save_dir: Base output directory.
            output_dir: Optional exact output directory.

        Returns:
            Pipeline results dictionary.

        Raises:
            EmbeddingsPipelineError: If analysis fails.
        """
        try:
            self.load_embeddings_from_files(
                baseline_embeddings_path=baseline_embeddings_path,
                finetuned_embeddings_path=finetuned_embeddings_path,
                labels_path=labels_path,
            )
            self._ensure_labels_for_files(labels_path)
            self.analyze_baseline_embeddings()
            self.analyze_finetuned_embeddings()
            self.compare_results()
            saved_dir = self.save_results(
                save_dir=save_dir, output_dir=output_dir, analysis_type="full"
            )
            self.results["saved_to"] = str(saved_dir)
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
        *,
        labels_path: str | Path | None = None,
        save_dir: str | Path = "results",
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run baseline or comparative analysis from embedding files.

        Args:
            baseline_embeddings_path: Path to baseline embeddings.
            finetuned_embeddings_path: Optional path to fine-tuned embeddings.
            labels_path: Optional path to ``labels.npy``.
            save_dir: Base output directory.
            output_dir: Optional exact output directory.

        Returns:
            Pipeline results dictionary.
        """
        if finetuned_embeddings_path is None:
            return self.run_baseline_analysis_from_files(
                baseline_embeddings_path,
                labels_path=labels_path,
                save_dir=save_dir,
                output_dir=output_dir,
            )
        return self.run_comparative_analysis_from_files(
            baseline_embeddings_path,
            finetuned_embeddings_path,
            labels_path=labels_path,
            save_dir=save_dir,
            output_dir=output_dir,
        )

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
            f"labels={'yes' if self.baseline_labels is not None else 'no'}, "
            f"baseline={'yes' if self.baseline_embeddings is not None else 'no'}, "
            f"finetuned={'yes' if self.finetuned_embeddings is not None else 'no'})"
        )


def create_embeddings_pipeline(
    config: dict[str, Any],
    df: pd.DataFrame | None = None,
    experiment_name: str | None = None,
) -> EmbeddingsPipeline:
    """Create an ``EmbeddingsPipeline`` with the given configuration.

    Args:
        config: Pipeline configuration dictionary.
        df: Optional dataset DataFrame for legacy label reconstruction.
        experiment_name: Optional experiment name.

    Returns:
        Configured ``EmbeddingsPipeline`` instance.
    """
    return EmbeddingsPipeline(config, df, experiment_name)
