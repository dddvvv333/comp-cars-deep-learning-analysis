"""Dimensionality-reduction utilities for embedding clustering analysis.

Provides PCA, t-SNE, and UMAP reduction with Optuna-based hyperparameter
optimization focused on preserving clustering structure.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import time
import warnings
from typing import Any

import numpy as np
import optuna
import umap
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.manifold import TSNE, SpectralEmbedding, trustworthiness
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

__all__ = ["DimensionalityReducer", "compute_topology_metrics"]

logger = get_logger(__name__)


class _IdentityL2Reducer:
    """Pass-through reducer returning L2-normalized high-D embeddings."""

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """L2-normalize rows of ``x``."""
        arr = np.asarray(x, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe = np.where(norms > 1e-12, norms, 1.0)
        out: np.ndarray = arr / safe
        return out


def compute_topology_metrics(
    high_d: np.ndarray,
    low_d: np.ndarray,
    *,
    n_neighbors: int = 5,
    max_samples: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Compute local (trustworthiness/continuity) and global (Shepard) metrics."""
    n_samples = int(high_d.shape[0])
    if n_samples < 3:
        return {
            "trustworthiness": 0.0,
            "continuity": 0.0,
            "shepard_spearman": 0.0,
        }
    k = max(1, min(int(n_neighbors), max(1, (n_samples - 1) // 2)))
    trust = float(trustworthiness(high_d, low_d, n_neighbors=k))
    cont = float(trustworthiness(low_d, high_d, n_neighbors=k))

    if n_samples > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_samples, size=max_samples, replace=False)
        sub_h = high_d[idx]
        sub_l = low_d[idx]
    else:
        sub_h = high_d
        sub_l = low_d

    d_high = pdist(sub_h)
    d_low = pdist(sub_l)
    stat = spearmanr(d_high, d_low).statistic
    shepard = float(stat) if np.isfinite(stat) else 0.0
    return {
        "trustworthiness": trust,
        "continuity": cont,
        "shepard_spearman": shepard,
    }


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
        self.topology_metrics: dict[str, dict[str, float]] = {}
        self.runtimes: dict[str, float] = {}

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

    def _get_spectral_params_range(self) -> dict[str, Any]:
        """Compute SpectralEmbedding hyperparameter ranges from data shape."""
        n_samples = len(self.embeddings)
        max_nn = max(2, min(50, n_samples - 1))
        return {
            "n_components": (2, max(2, min(16, n_samples - 2))),
            "n_neighbors": (max(2, min(5, max_nn)), max_nn),
            "affinity": ["nearest_neighbors", "rbf"],
        }

    def _get_pacmap_params_range(self) -> dict[str, Any]:
        """Compute PaCMAP hyperparameter ranges from data shape."""
        n_samples = len(self.embeddings)
        max_nn = max(2, min(30, n_samples - 2))
        return {
            "n_components": (2, max(2, min(10, n_samples - 2))),
            "n_neighbors": (max(2, min(5, max_nn)), max_nn),
            "MN_ratio": (0.2, 1.0),
            "FP_ratio": (1.0, 4.0),
        }

    def _get_trimap_params_range(self) -> dict[str, Any]:
        """Compute TriMAP hyperparameter ranges from data shape."""
        n_samples = len(self.embeddings)
        max_inliers = max(2, min(20, max(2, n_samples // 4)))
        max_outliers = max(1, min(10, max(1, n_samples // 5)))
        max_random = max(1, min(10, max(1, n_samples // 5)))
        return {
            "n_dims": (2, max(2, min(10, n_samples - 2))),
            "n_inliers": (min(2, max_inliers), max_inliers),
            "n_outliers": (1, max_outliers),
            "n_random": (1, max_random),
        }

    def _create_reducer(self, method: str, params: dict[str, Any]) -> Any:
        """Instantiate the reducer object for ``method`` with ``params``.

        Args:
            method: Reduction method name.
            params: Hyperparameter dictionary for the reducer.

        Returns:
            Configured reducer instance.

        Raises:
            ValueError: If ``method`` is unknown.
            ImportError: If an optional manifold library is missing.
        """
        if method == "none":
            return _IdentityL2Reducer()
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
        if method == "densmap":
            return umap.UMAP(
                densmap=True,
                random_state=self.seed,
                n_jobs=self.n_jobs,
                low_memory=True,
                **params,
            )
        if method == "spectral":
            return SpectralEmbedding(
                random_state=self.seed,
                n_jobs=self.n_jobs,
                **params,
            )
        if method == "pacmap":
            import pacmap

            return pacmap.PaCMAP(random_state=self.seed, **params)
        if method == "trimap":
            import trimap

            return trimap.TRIMAP(**params)
        raise ValueError(f"Unknown method: {method}")

    def _optimize_parameters(self, method: str) -> dict[str, Any]:
        """Optimize hyperparameters for ``method`` using Optuna.

        Args:
            method: Reduction method to optimize.

        Returns:
            Best hyperparameter dictionary found by Optuna.
        """
        if method == "none":
            logger.info("NONE reducer requires 0 Optuna trials (L2 pass-through).")
            return {}

        def objective(trial: Any) -> float:
            try:
                if method in self.search_spaces:
                    from src.hpo.search_space import sample_search_space

                    n_samples, n_features = self.embeddings.shape
                    max_comp = max(2, min(n_features - 1, n_samples - 1))
                    bounds: dict[str, tuple[float | int, float | int]] = {
                        "n_components": (2, max_comp),
                        "n_dims": (2, max_comp),
                        "perplexity": (2, max(2, (n_samples - 1) // 2)),
                        "n_neighbors": (2, max(2, n_samples - 2)),
                        "n_inliers": (1, max(2, n_samples // 3)),
                        "n_outliers": (1, max(1, n_samples // 4)),
                        "n_random": (1, max(1, n_samples // 4)),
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
                elif method in ("umap", "densmap"):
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
                    if method == "densmap":
                        params["dens_lambda"] = trial.suggest_float(
                            "dens_lambda", 0.5, 5.0
                        )
                elif method == "spectral":
                    sp_ranges = self._get_spectral_params_range()
                    params = {
                        "n_components": trial.suggest_int(
                            "n_components", *sp_ranges["n_components"]
                        ),
                        "n_neighbors": trial.suggest_int(
                            "n_neighbors", *sp_ranges["n_neighbors"]
                        ),
                        "affinity": trial.suggest_categorical(
                            "affinity", sp_ranges["affinity"]
                        ),
                    }
                elif method == "pacmap":
                    pm_ranges = self._get_pacmap_params_range()
                    params = {
                        "n_components": trial.suggest_int(
                            "n_components", *pm_ranges["n_components"]
                        ),
                        "n_neighbors": trial.suggest_int(
                            "n_neighbors", *pm_ranges["n_neighbors"]
                        ),
                        "MN_ratio": trial.suggest_float(
                            "MN_ratio", *pm_ranges["MN_ratio"]
                        ),
                        "FP_ratio": trial.suggest_float(
                            "FP_ratio", *pm_ranges["FP_ratio"]
                        ),
                    }
                elif method == "trimap":
                    tm_ranges = self._get_trimap_params_range()
                    params = {
                        "n_dims": trial.suggest_int("n_dims", *tm_ranges["n_dims"]),
                        "n_inliers": trial.suggest_int(
                            "n_inliers", *tm_ranges["n_inliers"]
                        ),
                        "n_outliers": trial.suggest_int(
                            "n_outliers", *tm_ranges["n_outliers"]
                        ),
                        "n_random": trial.suggest_int(
                            "n_random", *tm_ranges["n_random"]
                        ),
                    }
                else:
                    raise ValueError(f"Unsupported method: {method}")

                reducer = self._create_reducer(method, params)
                reduced_embeddings = reducer.fit_transform(self.embeddings)

                if reduced_embeddings.shape[0] < 2:
                    return -1.0

                silhouette_val = silhouette_score(reduced_embeddings, self.labels)
                if method in (
                    "umap",
                    "densmap",
                    "tsne",
                    "spectral",
                    "pacmap",
                    "trimap",
                ):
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
            t0 = time.perf_counter()
            try:
                reduced_embeddings = self.reduce(method)
                elapsed = float(time.perf_counter() - t0)
                results[method] = reduced_embeddings
                self.runtimes[method] = elapsed
                score = float(silhouette_score(reduced_embeddings, self.labels))
                self.scores[method] = score
                topo = compute_topology_metrics(
                    self.embeddings, reduced_embeddings, seed=self.seed
                )
                self.topology_metrics[method] = topo
                log_metrics(
                    {
                        "silhouette_score": score,
                        "runtime_seconds": elapsed,
                        **topo,
                    },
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
        elif method in ("umap", "densmap", "spectral", "pacmap"):
            if "n_neighbors" in safe_params:
                nn = int(safe_params["n_neighbors"])
                max_nn = max(2, n_samples - 2 if method == "pacmap" else n_samples - 1)
                if nn > max_nn:
                    safe_params["n_neighbors"] = max_nn
                    clamped["n_neighbors"] = max_nn
            if "n_components" in safe_params:
                nc = int(safe_params["n_components"])
                max_nc = max(1, n_samples - 2)
                if nc > max_nc:
                    safe_params["n_components"] = max_nc
                    clamped["n_components"] = max_nc
        elif method == "trimap":
            if "n_dims" in safe_params:
                nd = int(safe_params["n_dims"])
                max_nd = max(1, n_samples - 2)
                if nd > max_nd:
                    safe_params["n_dims"] = max_nd
                    clamped["n_dims"] = max_nd
            for key, frac in (
                ("n_inliers", 3),
                ("n_outliers", 4),
                ("n_random", 4),
            ):
                if key in safe_params:
                    val = int(safe_params[key])
                    limit = max(1, n_samples // frac)
                    if val > limit:
                        safe_params[key] = limit
                        clamped[key] = limit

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
