"""Dimensionality-reduction utilities for embedding clustering analysis.

Provides PCA, t-SNE, and UMAP reduction with Optuna-based hyperparameter
optimization focused on preserving clustering structure.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import warnings
from typing import Any

import numpy as np
import optuna
import umap
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config.defaults import (
    DEFAULT_N_JOBS,
    DEFAULT_REDUCER_BATCH_SIZE,
    DEFAULT_REDUCER_METHODS,
    DEFAULT_REDUCER_TRIALS,
    DEFAULT_SEED,
    DEFAULT_USE_INCREMENTAL,
)
from src.utils.io_utils import to_numpy
from src.utils.logging import get_logger, log_metrics

__all__ = ["DimensionalityReducer"]

logger = get_logger(__name__)


class DimensionalityReducer:
    """Dimensionality reducer optimized for embedding clustering analysis.

    Attributes:
        embeddings: Standardized embedding array of shape ``(N, D)``.
        labels: Ground-truth label array of shape ``(N,)``.
        seed: Random seed for reproducibility.
        optimizer_trials: Number of Optuna trials per method.
        available_methods: List of supported reduction method names.
        use_incremental: Whether to use IncrementalPCA for large datasets.
        batch_size: Batch size for IncrementalPCA.
        n_jobs: Number of worker processes.
        results: Mapping from method name to reduced embeddings.
        best_params: Mapping from method name to best Optuna parameters.
    """

    def __init__(
        self,
        embeddings: Any,
        labels: Any,
        seed: int = DEFAULT_SEED,
        optimizer_trials: int = DEFAULT_REDUCER_TRIALS,
        available_methods: list[str] | None = None,
        use_incremental: bool = DEFAULT_USE_INCREMENTAL,
        n_jobs: int = DEFAULT_N_JOBS,
        batch_size: int = DEFAULT_REDUCER_BATCH_SIZE,
        optuna_n_jobs: int = 1,
        optuna_storage: str | None = None,
        search_spaces: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Initialize the dimensionality reducer.

        Args:
            embeddings: Embedding tensor or array to reduce.
            labels: Ground-truth labels tensor or array.
            seed: Random seed for reproducibility.
            optimizer_trials: Number of Optuna trials.
            available_methods: Methods to run (defaults to PCA, UMAP, t-SNE).
            use_incremental: Use IncrementalPCA for large datasets.
            n_jobs: CPU cores for parallelism (``-1`` uses all minus one).
            batch_size: Batch size for incremental processing.
            optuna_n_jobs: Parallel Optuna trial workers (default: ``1``).
            optuna_storage: Optional Optuna RDB storage URL (e.g., SQLite) for
                resumable sweeps.
            search_spaces: Optional per-method declarative YAML search spaces.
        """
        if available_methods is None:
            available_methods = list(DEFAULT_REDUCER_METHODS)

        raw_embeddings = to_numpy(embeddings, np.float32)
        self.labels = to_numpy(labels, np.int32)
        self.scaler = StandardScaler()
        self.embeddings: np.ndarray = self.scaler.fit_transform(raw_embeddings)

        self.seed = seed
        self.optimizer_trials = optimizer_trials
        self.available_methods = available_methods
        self.use_incremental = use_incremental
        self.batch_size = batch_size
        self.n_jobs = n_jobs if n_jobs != -1 else max(1, mp.cpu_count() - 1)
        self.optuna_n_jobs = max(1, int(optuna_n_jobs))
        self.optuna_storage = optuna_storage
        self.search_spaces: dict[str, dict[str, Any]] = (
            dict(search_spaces) if search_spaces else {}
        )

        self.results: dict[str, np.ndarray] = {}
        self.scores: dict[str, float] = {}
        self.best_params: dict[str, dict[str, Any]] = {}

        logger.info(
            f"DimensionalityReducer initialized: {self.embeddings.shape[0]} samples, "
            f"{self.embeddings.shape[1]} features, {self.n_jobs} CPU cores"
        )

    def _get_pca_params_range(self) -> dict[str, tuple[int, int]]:
        """Compute PCA hyperparameter search ranges from data shape.

        Returns:
            Mapping from parameter name to ``(min, max)`` range.
        """
        n_samples, n_features = self.embeddings.shape
        max_possible = max(2, min(n_features - 1, n_samples - 1))
        min_components = max(2, min(32, max_possible // 4))
        max_components = max(min_components, min(max_possible, int(n_features * 0.9)))
        return {"n_components": (min_components, max_components)}

    def _get_tsne_params_range(self) -> dict[str, tuple[Any, Any]]:
        """Compute t-SNE hyperparameter search ranges from data shape.

        Returns:
            Mapping from parameter name to ``(min, max)`` range.
        """
        n_samples = len(self.embeddings)
        min_perplexity = max(2, min(10, n_samples // 100))
        max_perplexity = max(min_perplexity, min(150, (n_samples - 1) // 2))
        return {
            "n_components": (2, 3),
            "perplexity": (min_perplexity, max_perplexity),
            "learning_rate": (10.0, 1000.0),
            "max_iter": (500, 3000),
            "early_exaggeration": (4.0, 36.0),
        }

    def _get_umap_params_range(self) -> dict[str, Any]:
        """Compute UMAP hyperparameter search ranges from data shape.

        Returns:
            Mapping from parameter name to range tuple or choice list.
        """
        n_samples = len(self.embeddings)
        max_neighbors = max(2, min(300, n_samples - 1))
        min_neighbors = max(2, min(10, n_samples // 100))
        return {
            "n_components": (2, 50),
            "n_neighbors": (min_neighbors, max_neighbors),
            "min_dist": (0.0, 0.8),
            "metric": ["euclidean", "cosine", "manhattan"],
            "n_epochs": (200, 1500),
            "learning_rate": (0.1, 3.0),
            "negative_sample_rate": (2, 15),
        }

    def _create_reducer(self, method: str, params: dict[str, Any]) -> Any:
        """Instantiate the reducer object for ``method`` with ``params``.

        Args:
            method: Reduction method (``'pca'``, ``'tsne'``, or ``'umap'``).
            params: Hyperparameter dictionary for the reducer.

        Returns:
            Configured reducer instance.

        Raises:
            ValueError: If ``method`` is unknown.
        """
        if method == "pca":
            if self.use_incremental and self.embeddings.shape[0] > 10000:
                return IncrementalPCA(
                    n_components=params["n_components"],
                    batch_size=min(self.batch_size, self.embeddings.shape[0] // 10),
                )
            return PCA(random_state=self.seed, **params)
        if method == "tsne":
            return TSNE(random_state=self.seed, n_jobs=self.n_jobs, **params)
        if method == "umap":
            return umap.UMAP(
                random_state=self.seed,
                n_jobs=self.n_jobs,
                low_memory=True,
                **params,
            )
        raise ValueError(f"Unknown method: {method}")

    def _optimize_parameters(self, method: str) -> dict[str, Any]:
        """Optimize hyperparameters for ``method`` using Optuna.

        Args:
            method: Reduction method to optimize.

        Returns:
            Best hyperparameter dictionary found by Optuna.
        """

        def objective(trial: Any) -> float:
            try:
                if method in self.search_spaces:
                    from src.hpo.search_space import sample_search_space

                    n_samples, n_features = self.embeddings.shape
                    max_comp = max(2, min(n_features - 1, n_samples - 1))
                    bounds: dict[str, tuple[float | int, float | int]] = {
                        "n_components": (2, max_comp),
                        "perplexity": (2, max(2, (n_samples - 1) // 2)),
                        "n_neighbors": (2, max(2, n_samples - 1)),
                    }
                    params: dict[str, Any] = sample_search_space(
                        trial,
                        self.search_spaces[method],
                        bounds_override=bounds,
                    )
                elif method == "pca":
                    pca_ranges = self._get_pca_params_range()
                    params = {
                        "n_components": trial.suggest_int(
                            "n_components", *pca_ranges["n_components"]
                        )
                    }
                elif method == "tsne":
                    tsne_ranges = self._get_tsne_params_range()
                    params = {
                        "n_components": trial.suggest_int(
                            "n_components", *tsne_ranges["n_components"]
                        ),
                        "perplexity": trial.suggest_int(
                            "perplexity", *tsne_ranges["perplexity"]
                        ),
                        "learning_rate": trial.suggest_float(
                            "learning_rate", *tsne_ranges["learning_rate"], log=True
                        ),
                        "max_iter": trial.suggest_int(
                            "max_iter", *tsne_ranges["max_iter"]
                        ),
                        "early_exaggeration": trial.suggest_float(
                            "early_exaggeration", *tsne_ranges["early_exaggeration"]
                        ),
                    }
                elif method == "umap":
                    umap_ranges = self._get_umap_params_range()
                    params = {
                        "n_components": trial.suggest_int(
                            "n_components", *umap_ranges["n_components"]
                        ),
                        "n_neighbors": trial.suggest_int(
                            "n_neighbors", *umap_ranges["n_neighbors"]
                        ),
                        "min_dist": trial.suggest_float(
                            "min_dist", *umap_ranges["min_dist"]
                        ),
                        "learning_rate": trial.suggest_float(
                            "learning_rate", *umap_ranges["learning_rate"]
                        ),
                        "metric": trial.suggest_categorical(
                            "metric", umap_ranges["metric"]
                        ),
                        "n_epochs": trial.suggest_int(
                            "n_epochs", *umap_ranges["n_epochs"]
                        ),
                        "negative_sample_rate": trial.suggest_int(
                            "negative_sample_rate", *umap_ranges["negative_sample_rate"]
                        ),
                    }
                else:
                    raise ValueError(f"Unsupported method: {method}")

                reducer = self._create_reducer(method, params)
                reduced_embeddings = reducer.fit_transform(self.embeddings)

                if reduced_embeddings.shape[0] < 2:
                    return -1.0

                silhouette_val = silhouette_score(reduced_embeddings, self.labels)
                if method in ("umap", "tsne"):
                    trust_val = trustworthiness(
                        self.embeddings,
                        reduced_embeddings,
                        n_neighbors=min(5, len(self.embeddings) - 1),
                    )
                    combined_score = 0.7 * ((silhouette_val + 1) / 2) + 0.3 * trust_val
                else:
                    combined_score = (silhouette_val + 1) / 2

                del reducer, reduced_embeddings
                gc.collect()
                return float(combined_score)

            except Exception as exc:
                logger.debug(f"Trial failed for {method}: {exc}")
                return -1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(
                seed=self.seed,
                n_startup_trials=max(10, self.optimizer_trials // 5),
                multivariate=True,
                constant_liar=True,
            )
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"reduction_{method}" if self.optuna_storage else None,
            storage=self.optuna_storage,
            load_if_exists=bool(self.optuna_storage),
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                study.optimize(
                    objective,
                    n_trials=self.optimizer_trials,
                    n_jobs=self.optuna_n_jobs,
                    show_progress_bar=False,
                    catch=(Exception,),
                )
        except KeyboardInterrupt:
            logger.info(f"Optimization interrupted for {method}")

        if study.best_value > 0:
            logger.info(
                f"{method.upper()} optimization: Best score {study.best_value:.4f}"
            )
            logger.info(f"Best parameters: {study.best_params}")
            best_params: dict[str, Any] = dict(study.best_params)
            return best_params

        logger.warning(f"No valid parameters found for {method}")
        return {}

    def reduce(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Reduce embeddings using ``method``.

        Args:
            method: Reduction method to apply.
            params: Optional explicit hyperparameters. When ``None``, Optuna
                optimizes them automatically.

        Returns:
            2-D NumPy array of reduced embeddings.
        """
        if params is None:
            logger.info(f"Optimizing parameters for {method.upper()}...")
            params = self._optimize_parameters(method)
            self.best_params[method] = params

        reducer = self._create_reducer(method, params)
        reduced_embeddings: np.ndarray = reducer.fit_transform(self.embeddings)
        del reducer
        gc.collect()
        return reduced_embeddings

    def reduce_all(
        self,
        methods: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply all specified reduction methods with automatic optimization.

        Args:
            methods: Methods to run; defaults to ``self.available_methods``.

        Returns:
            Mapping from method name to reduced embedding array.
        """
        target_methods = self.available_methods if methods is None else methods
        results: dict[str, np.ndarray] = {}

        for method in target_methods:
            logger.info(f"Processing {method.upper()}...")
            try:
                reduced_embeddings = self.reduce(method)
                results[method] = reduced_embeddings
                score = float(silhouette_score(reduced_embeddings, self.labels))
                self.scores[method] = score
                log_metrics(
                    {"silhouette_score": score},
                    phase=f"reduction/{method}",
                    logger=logger,
                )
                gc.collect()
            except Exception as exc:
                logger.error(f"Error processing {method}: {exc}")
                continue

        self.results = results
        return results

    def compare_methods(self, methods: list[str] | None = None) -> dict[str, float]:
        """Compare reduction methods by silhouette score.

        Args:
            methods: Methods to run if results have not been computed yet.

        Returns:
            Mapping from method name to silhouette score.
        """
        if not self.results:
            self.reduce_all(methods)

        scores: dict[str, float] = {}
        for method, embeddings in self.results.items():
            if method in self.scores:
                score = self.scores[method]
            else:
                score = float(silhouette_score(embeddings, self.labels))
                self.scores[method] = score
            scores[method] = score
            logger.info(f"{method.upper():>8}: {score:.4f}")
        return scores

    def get_best_result(self) -> tuple[str, np.ndarray]:
        """Return the best reduction result by silhouette score.

        Returns:
            Tuple of ``(best_method_name, reduced_embeddings)``.

        Raises:
            ValueError: If no results are available yet.
        """
        if not self.results:
            raise ValueError("No results available. Call reduce_all() first.")

        scores = self.compare_methods()
        best_method = max(scores.keys(), key=lambda k: scores[k])
        return best_method, self.results[best_method]

    @classmethod
    def apply_with_params(
        cls,
        embeddings: np.ndarray,
        method: str,
        params: dict[str, Any],
        *,
        seed: int = DEFAULT_SEED,
        n_jobs: int = DEFAULT_N_JOBS,
        use_incremental: bool = DEFAULT_USE_INCREMENTAL,
        batch_size: int = DEFAULT_REDUCER_BATCH_SIZE,
    ) -> np.ndarray:
        """Apply unsupervised reduction using frozen hyperparameters (no Optuna).

        Safely clamps sample-count-dependent parameters when ``embeddings`` has
        fewer samples than the split on which ``params`` were selected.
        """
        arr = np.asarray(embeddings, dtype=np.float32)
        n_samples, n_features = arr.shape
        safe_params = dict(params)
        clamped: dict[str, Any] = {}

        if method == "pca":
            n_comp = int(safe_params.get("n_components", 2))
            max_comp = max(1, min(n_samples, n_features))
            if n_comp > max_comp:
                safe_params["n_components"] = max_comp
                clamped["n_components"] = max_comp
        elif method == "tsne":
            if "perplexity" in safe_params:
                perp = float(safe_params["perplexity"])
                max_perp = max(1.0, float(n_samples - 1) / 3.0)
                if perp >= n_samples:
                    safe_params["perplexity"] = max_perp
                    clamped["perplexity"] = max_perp
        elif method == "umap":
            if "n_neighbors" in safe_params:
                nn = int(safe_params["n_neighbors"])
                max_nn = max(2, n_samples - 1)
                if nn > max_nn:
                    safe_params["n_neighbors"] = max_nn
                    clamped["n_neighbors"] = max_nn
            if "n_components" in safe_params:
                nc = int(safe_params["n_components"])
                max_nc = max(1, n_samples - 2)
                if nc > max_nc:
                    safe_params["n_components"] = max_nc
                    clamped["n_components"] = max_nc

        if clamped:
            logger.warning(
                f"Clamped frozen {method.upper()} params for n_samples={n_samples}: "
                f"{clamped}"
            )

        dummy_labels = np.zeros(n_samples, dtype=np.int64)
        instance = cls(
            embeddings=arr,
            labels=dummy_labels,
            seed=seed,
            optimizer_trials=0,
            available_methods=[method],
            n_jobs=n_jobs,
            use_incremental=use_incremental,
            batch_size=batch_size,
        )
        reducer = instance._create_reducer(method, safe_params)
        reduced: np.ndarray = reducer.fit_transform(arr)
        del reducer
        gc.collect()
        return reduced
