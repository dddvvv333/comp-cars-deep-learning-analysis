"""Clustering analysis utilities for embedding data.

Provides DBSCAN, HDBSCAN, OPTICS, and Agglomerative clustering with automatic
Optuna-based hyperparameter optimization.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import time
import warnings
from typing import Any

import numpy as np
import optuna
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.neighbors import NearestNeighbors

from src.config.defaults import (
    DEFAULT_CLUSTERING_METHODS,
    DEFAULT_CLUSTERING_TRIALS,
    DEFAULT_HPO_MODE,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
)
from src.utils.io_utils import to_numpy
from src.utils.logging import get_logger, log_metrics

__all__ = ["ClusteringAnalyzer", "fast_purity_calculation"]

logger = get_logger(__name__)


def _build_mutual_cosine_igraph(x: np.ndarray, n_neighbors: int) -> Any:
    """Build a weighted undirected cosine k-NN ``igraph.Graph``."""
    import igraph as ig

    arr = np.asarray(x, dtype=np.float32)
    n_samples = int(arr.shape[0])
    k = max(2, min(int(n_neighbors), n_samples - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(arr)
    dists, indices = nn.kneighbors(arr)

    edges: dict[tuple[int, int], float] = {}
    for i in range(n_samples):
        for dist, j_raw in zip(dists[i, 1:], indices[i, 1:], strict=True):
            j = int(j_raw)
            if j == i:
                continue
            key = (i, j) if i < j else (j, i)
            weight = max(1e-6, float(1.0 - dist))
            if key not in edges or weight > edges[key]:
                edges[key] = weight

    edge_list = list(edges.keys())
    weights = [edges[e] for e in edge_list]
    graph = ig.Graph(n=n_samples, edges=edge_list, directed=False)
    graph.es["weight"] = weights
    return graph


class _FinchClusterer:
    """Parameter-free FINCH (First Integer Neighbor Clustering Hierarchy)."""

    def __init__(
        self, metric: str = "cosine", target_partition: str = "best"
    ) -> None:
        self.metric = metric
        self.target_partition = target_partition

    def _one_step(self, features: np.ndarray) -> np.ndarray:
        n = int(features.shape[0])
        if n <= 2:
            return np.zeros(n, dtype=np.int32)
        nn = NearestNeighbors(n_neighbors=2, metric=self.metric)
        nn.fit(features)
        _, idx = nn.kneighbors(features)
        first_nn = idx[:, 1]

        # Symmetric + shared 1-NN adjacency matrix
        rows = np.arange(n, dtype=np.int32)
        adj = csr_matrix(
            (np.ones(n, dtype=np.int8), (rows, first_nn)),
            shape=(n, n),
        )
        sym = adj + adj.T
        shared = adj @ adj.T
        combined = (sym + shared).tocsr()
        combined.data[:] = 1
        _, labels = connected_components(combined, directed=False)
        return np.asarray(labels, dtype=np.int32)

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        """Compute FINCH hierarchy and return selected cluster labels."""
        arr = np.asarray(x, dtype=np.float32)
        n_samples = int(arr.shape[0])
        if n_samples < 3:
            return np.zeros(n_samples, dtype=np.int32)

        partitions: list[np.ndarray] = []
        cur_labels = np.arange(n_samples, dtype=np.int32)
        cur_features = arr

        for _ in range(15):
            step = self._one_step(cur_features)
            new_labels = step[cur_labels]
            n_clusters = int(len(np.unique(new_labels)))
            if n_clusters >= len(np.unique(cur_labels)) or n_clusters < 2:
                break
            partitions.append(new_labels)
            cur_labels = new_labels
            if n_clusters <= 2:
                break
            cur_features = np.stack(
                [arr[cur_labels == c].mean(axis=0) for c in range(n_clusters)],
                axis=0,
            )

        if not partitions:
            return self._one_step(arr)
        if self.target_partition != "best":
            return partitions[-1]

        best_labels = partitions[0]
        best_score = -2.0
        for part in partitions:
            n_c = int(len(np.unique(part)))
            if 2 <= n_c <= max(2, int(n_samples * 0.6)):
                try:
                    sc = float(silhouette_score(arr, part))
                except Exception:
                    sc = -1.0
                if sc > best_score:
                    best_score = sc
                    best_labels = part
        return best_labels


class _LouvainClusterer:
    """Louvain community detection on a cosine mutual k-NN graph."""

    def __init__(
        self,
        n_neighbors: int = 15,
        resolution: float = 1.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.n_neighbors = int(n_neighbors)
        self.resolution = float(resolution)
        self.seed = int(seed)

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        """Fit Louvain community partition and return integer labels."""
        np.random.seed(self.seed)
        graph = _build_mutual_cosine_igraph(x, self.n_neighbors)
        partition = graph.community_multilevel(
            weights="weight", resolution=self.resolution
        )
        return np.asarray(partition.membership, dtype=np.int32)


class _LeidenClusterer:
    """Leiden community detection on a cosine mutual k-NN graph."""

    def __init__(
        self,
        n_neighbors: int = 15,
        resolution: float = 1.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.n_neighbors = int(n_neighbors)
        self.resolution = float(resolution)
        self.seed = int(seed)

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        """Fit Leiden community partition and return integer labels."""
        import leidenalg

        graph = _build_mutual_cosine_igraph(x, self.n_neighbors)
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=self.resolution,
            seed=self.seed,
        )
        return np.asarray(partition.membership, dtype=np.int32)


def fast_purity_calculation(
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> float:
    """Compute clustering purity using a sparse contingency matrix.

    Args:
        cluster_labels: Cluster assignments (noise labeled ``-1`` is ignored).
        true_labels: Ground-truth class labels.

    Returns:
        Purity score in ``[0, 1]``.
    """
    cluster_labels = np.asarray(cluster_labels, dtype=np.int32)
    true_labels = np.asarray(true_labels, dtype=np.int32)

    total_samples = len(cluster_labels)
    if total_samples == 0:
        return 0.0

    valid_mask = cluster_labels != -1
    if not np.any(valid_mask):
        return 0.0

    matrix = contingency_matrix(
        true_labels[valid_mask],
        cluster_labels[valid_mask],
        sparse=True,
    )
    correct_assignments = int(matrix.max(axis=0).sum())
    return float(correct_assignments / total_samples)


class ClusteringAnalyzer:
    """Clustering analyzer optimized for embedding data.

    Attributes:
        embeddings: Embedding array of shape ``(N, D)``.
        true_labels: Ground-truth label array of shape ``(N,)``.
        seed: Random seed for reproducibility.
        optimizer_trials: Number of Optuna trials per method.
        available_methods: Supported clustering method names.
        n_jobs: Number of worker processes.
        n_true_clusters: Number of unique ground-truth classes.
        results: Mapping from method name to cluster labels.
        best_params: Mapping from method name to best Optuna parameters.
        cluster_labels: Alias storing computed cluster labels per method.
    """

    def __init__(
        self,
        embeddings: Any,
        true_labels: Any,
        seed: int = DEFAULT_SEED,
        optimizer_trials: int = DEFAULT_CLUSTERING_TRIALS,
        available_methods: list[str] | None = None,
        n_jobs: int = DEFAULT_N_JOBS,
        optuna_n_jobs: int = 1,
        optuna_storage: str | None = None,
        search_spaces: dict[str, dict[str, Any]] | None = None,
        hpo_mode: str = DEFAULT_HPO_MODE,
    ) -> None:
        """Initialize the clustering analyzer.

        Args:
            embeddings: Embedding tensor or array to cluster.
            true_labels: Ground-truth labels tensor or array.
            seed: Random seed for reproducibility.
            optimizer_trials: Number of Optuna trials per method.
            available_methods: Methods to expose.
            n_jobs: CPU cores for parallelism (``-1`` uses all minus one).
            optuna_n_jobs: Parallel Optuna trial workers (default: ``1``).
            optuna_storage: Optional Optuna RDB storage URL (e.g., SQLite) for
                resumable sweeps.
            search_spaces: Optional per-method declarative YAML search spaces.
            hpo_mode: Optimization mode (``'optuna'``, ``'fast_heuristic'``, or
                ``'parameter_free'``).
        """
        if available_methods is None:
            available_methods = list(DEFAULT_CLUSTERING_METHODS)

        self.embeddings = to_numpy(embeddings, np.float32)
        self.true_labels = to_numpy(true_labels, np.int32)
        self.seed = seed
        self.optimizer_trials = optimizer_trials
        self.available_methods = available_methods
        self.n_jobs = n_jobs if n_jobs != -1 else max(1, mp.cpu_count() - 1)
        self.optuna_n_jobs = max(1, int(optuna_n_jobs))
        self.optuna_storage = optuna_storage
        self.search_spaces: dict[str, dict[str, Any]] = (
            dict(search_spaces) if search_spaces else {}
        )
        self.hpo_mode = str(hpo_mode)
        self.n_true_clusters = len(np.unique(self.true_labels))

        self.results: dict[str, np.ndarray] = {}
        self.best_params: dict[str, dict[str, Any]] = {}
        self.cluster_labels: dict[str, np.ndarray] = {}
        self._metrics_cache: dict[str, dict[str, float]] = {}
        self.runtimes: dict[str, float] = {}

        logger.info(
            f"ClusteringAnalyzer initialized: {len(self.embeddings)} samples, "
            f"{self.n_true_clusters} ground-truth clusters"
        )

    def _get_dbscan_params_range(self) -> dict[str, tuple[Any, Any]]:
        """Estimate DBSCAN search range from k-distance statistics.

        Returns:
            Dictionary with ``eps`` and ``min_samples`` ranges.
        """
        n_samples = self.embeddings.shape[0]
        k = max(2, min(20, max(2, n_samples // 100)))
        neighbors = NearestNeighbors(n_neighbors=k, n_jobs=self.n_jobs)
        neighbors.fit(self.embeddings)
        distances, _ = neighbors.kneighbors(self.embeddings)
        k_distances = np.sort(distances[:, k - 1])

        eps_min = float(max(0.001, np.percentile(k_distances, 5)))
        eps_max = float(min(20.0, np.percentile(k_distances, 95)))
        if eps_max - eps_min < 1.0:
            eps_max = eps_min + 2.0

        min_samples_max = max(5, n_samples // 30)
        return {
            "eps": (eps_min, eps_max),
            "min_samples": (1, min_samples_max),
        }

    def _get_hdbscan_params_range(self) -> dict[str, Any]:
        """Return heuristic hyperparameter ranges for HDBSCAN.

        Returns:
            Dictionary of HDBSCAN search ranges.
        """
        n_samples = self.embeddings.shape[0]
        max_cluster_size = max(2, min(20, n_samples // 30))
        return {
            "min_cluster_size": (2, max_cluster_size),
            "min_samples": (1, 15),
            "cluster_selection_epsilon": (0.0, 1.0),
            "cluster_selection_method": ["eom", "leaf"],
        }

    def _get_optics_params_range(self) -> dict[str, tuple[Any, Any]]:
        """Return heuristic hyperparameter ranges for OPTICS.

        Returns:
            Dictionary of OPTICS search ranges.
        """
        n_samples = self.embeddings.shape[0]
        max_samples = max(3, n_samples // 30)
        min_cluster_size = max(2, n_samples // 250)
        max_cluster_size = max(min_cluster_size, min(100, n_samples // 15))
        return {
            "min_samples": (2, max_samples),
            "xi": (0.005, 0.15),
            "min_cluster_size": (min_cluster_size, max_cluster_size),
        }

    def _get_agglomerative_params_range(self) -> dict[str, Any]:
        """Return default hyperparameter ranges for agglomerative clustering.

        Returns:
            Dictionary of agglomerative clustering search ranges.
        """
        return {
            "distance_threshold": (1.0, 50.0),
            "linkage": ["ward", "complete", "average", "single"],
        }

    def _get_graph_params_range(self) -> dict[str, tuple[Any, Any]]:
        """Return search ranges for graph community clusterers."""
        n_samples = len(self.embeddings)
        max_nn = max(2, min(40, n_samples - 1))
        return {
            "n_neighbors": (min(3, max_nn), max_nn),
            "resolution": (0.2, 2.5),
        }

    def _get_heuristic_params(self, method: str) -> dict[str, Any]:
        """Return zero-Optuna heuristic defaults for ``method``."""
        n_samples = len(self.embeddings)
        if method == "finch":
            return {}
        if method in ("louvain", "leiden"):
            return {
                "n_neighbors": max(2, min(15, n_samples - 1)),
                "resolution": 1.0,
            }
        if method == "hdbscan":
            return {"min_cluster_size": max(2, min(5, max(2, n_samples // 5)))}
        if method == "agglomerative":
            return {"linkage": "ward", "distance_threshold": 5.0}
        if method == "dbscan":
            eps_min, eps_max = self._get_dbscan_params_range()["eps"]
            return {"eps": float(0.5 * (eps_min + eps_max)), "min_samples": 3}
        if method == "optics":
            return {"min_samples": max(2, min(3, n_samples - 1))}
        raise ValueError(f"Unknown method: {method}")

    def _create_clusterer(self, method: str, params: dict[str, Any]) -> Any:
        """Instantiate the clusterer for ``method`` with ``params``.

        Args:
            method: Algorithm name.
            params: Hyperparameter dictionary.

        Returns:
            Configured clusterer instance.

        Raises:
            ValueError: If ``method`` is unknown.
        """
        if method == "finch":
            return _FinchClusterer(**params)
        if method == "louvain":
            return _LouvainClusterer(seed=self.seed, **params)
        if method == "leiden":
            return _LeidenClusterer(seed=self.seed, **params)
        if method == "dbscan":
            return DBSCAN(n_jobs=self.n_jobs, **params)
        if method == "hdbscan":
            return HDBSCAN(**params, n_jobs=self.n_jobs)
        if method == "optics":
            return OPTICS(n_jobs=self.n_jobs, **params)
        if method == "agglomerative":
            agg_params = params.copy()
            if (
                "distance_threshold" in agg_params
                and agg_params["distance_threshold"] is not None
            ):
                agg_params["n_clusters"] = None
            return AgglomerativeClustering(**agg_params)
        raise ValueError(f"Unknown method: {method}")

    def _optimize_parameters(self, method: str) -> dict[str, Any]:
        """Optimize hyperparameters for ``method`` using Optuna.

        Args:
            method: Clustering method name.

        Returns:
            Best hyperparameter dictionary found by Optuna.
        """
        if method == "finch":
            logger.info("FINCH is parameter-free (0 Optuna trials).")
            return {}
        if self.hpo_mode in ("parameter_free", "fast_heuristic"):
            return self._get_heuristic_params(method)

        param_ranges: dict[str, Any]
        if method == "dbscan":
            param_ranges = self._get_dbscan_params_range()
        elif method == "hdbscan":
            param_ranges = self._get_hdbscan_params_range()
        elif method == "optics":
            param_ranges = self._get_optics_params_range()
        elif method == "agglomerative":
            param_ranges = self._get_agglomerative_params_range()
        elif method in ("louvain", "leiden"):
            param_ranges = self._get_graph_params_range()
        else:
            raise ValueError(f"Unknown method: {method}")

        def objective(trial: Any) -> float:
            try:
                if method in self.search_spaces:
                    from src.hpo.search_space import sample_search_space

                    n_samples = len(self.embeddings)
                    bounds: dict[str, tuple[float | int, float | int]] = {
                        "min_samples": (1, max(2, n_samples - 1)),
                        "min_cluster_size": (2, max(2, n_samples - 1)),
                    }
                    params: dict[str, Any] = sample_search_space(
                        trial,
                        self.search_spaces[method],
                        bounds_override=bounds,
                    )
                    if method == "agglomerative" and "distance_threshold" in params:
                        params["n_clusters"] = None
                elif method == "dbscan":
                    params = {
                        "eps": trial.suggest_float("eps", *param_ranges["eps"]),
                        "min_samples": trial.suggest_int(
                            "min_samples", *param_ranges["min_samples"]
                        ),
                    }
                elif method == "hdbscan":
                    params = {
                        "min_cluster_size": trial.suggest_int(
                            "min_cluster_size", *param_ranges["min_cluster_size"]
                        ),
                        "min_samples": trial.suggest_int(
                            "min_samples", *param_ranges["min_samples"]
                        ),
                        "cluster_selection_epsilon": trial.suggest_float(
                            "cluster_selection_epsilon",
                            *param_ranges["cluster_selection_epsilon"],
                        ),
                        "cluster_selection_method": trial.suggest_categorical(
                            "cluster_selection_method",
                            param_ranges["cluster_selection_method"],
                        ),
                    }
                elif method == "optics":
                    params = {
                        "min_samples": trial.suggest_int(
                            "min_samples", *param_ranges["min_samples"]
                        ),
                        "xi": trial.suggest_float("xi", *param_ranges["xi"]),
                        "min_cluster_size": trial.suggest_int(
                            "min_cluster_size", *param_ranges["min_cluster_size"]
                        ),
                    }
                elif method == "agglomerative":
                    linkage = trial.suggest_categorical(
                        "linkage", param_ranges["linkage"]
                    )
                    distance_threshold = trial.suggest_float(
                        "distance_threshold",
                        *param_ranges["distance_threshold"],
                    )
                    params = {
                        "distance_threshold": distance_threshold,
                        "linkage": linkage,
                        "n_clusters": None,
                    }
                elif method in ("louvain", "leiden"):
                    params = {
                        "n_neighbors": trial.suggest_int(
                            "n_neighbors", *param_ranges["n_neighbors"]
                        ),
                        "resolution": trial.suggest_float(
                            "resolution", *param_ranges["resolution"]
                        ),
                    }
                else:
                    raise ValueError(f"Unknown method: {method}")

                clusterer = self._create_clusterer(method, params)
                cluster_labels = clusterer.fit_predict(self.embeddings)

                unique_labels = np.unique(cluster_labels)
                n_clusters = len(unique_labels[unique_labels != -1])
                n_samples = len(self.embeddings)

                if n_clusters < 2 or n_clusters > n_samples * 0.6:
                    return -1.0

                if method in ("dbscan", "hdbscan"):
                    n_noise = int(np.sum(cluster_labels == -1))
                    if n_noise > n_samples * 0.4:
                        return -1.0

                valid_mask = cluster_labels != -1
                if int(np.sum(valid_mask)) < max(10, n_samples * 0.1):
                    return -1.0

                try:
                    valid_embeddings = self.embeddings[valid_mask]
                    valid_cluster_labels = cluster_labels[valid_mask]
                    valid_true_labels = self.true_labels[valid_mask]

                    silhouette = silhouette_score(
                        valid_embeddings, valid_cluster_labels
                    )
                    calinski_harabasz = calinski_harabasz_score(
                        valid_embeddings, valid_cluster_labels
                    )
                    ari = adjusted_rand_score(valid_true_labels, valid_cluster_labels)
                    nmi = normalized_mutual_info_score(
                        valid_true_labels, valid_cluster_labels
                    )

                    combined_score = (
                        0.35 * ((silhouette + 1) / 2)
                        + 0.25 * min(1.0, calinski_harabasz / 1000)
                        + 0.25 * max(0.0, ari)
                        + 0.15 * nmi
                    )
                    return float(combined_score)
                except Exception as metric_error:
                    logger.debug(f"Metrics calculation failed: {metric_error}")
                    return -1.0
                finally:
                    del clusterer
                    gc.collect()

            except Exception as exc:
                logger.warning(f"Trial failed for {method}: {exc}")
                return -1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(
                seed=self.seed,
                n_startup_trials=max(15, self.optimizer_trials // 4),
                multivariate=True,
                constant_liar=True,
                n_ei_candidates=32,
            )
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"clustering_{method}" if self.optuna_storage else None,
            storage=self.optuna_storage,
            load_if_exists=bool(self.optuna_storage),
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                study.optimize(
                    objective,
                    n_trials=self.optimizer_trials,
                    show_progress_bar=False,
                    n_jobs=self.optuna_n_jobs,
                    catch=(Exception,),
                )
        except KeyboardInterrupt:
            logger.info(f"Optimization for {method} interrupted by user")
        except Exception as opt_error:
            logger.error(f"Optimization error for {method}: {opt_error}")
            return {}

        if study.best_value > 0:
            logger.info(
                f"{method.upper()} optimization: Best score {study.best_value:.4f}"
            )
            logger.info(f"Best parameters: {study.best_params}")
            return dict(study.best_params)

        logger.warning(f"No valid parameters found for {method}.")
        return {}

    def cluster(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Cluster embeddings using ``method``.

        Args:
            method: Clustering algorithm name.
            params: Optional explicit hyperparameters. When ``None``, Optuna
                optimizes them automatically.

        Returns:
            Integer array of cluster labels (``-1`` denotes noise).

        Raises:
            ValueError: If Optuna fails to find valid parameters.
        """
        if params is None:
            logger.info(f"Optimizing parameters for {method.upper()}...")
            params = self._optimize_parameters(method)
            if not params and method != "finch":
                raise ValueError(f"Could not find valid parameters for {method}")
            self.best_params[method] = params

        clusterer = self._create_clusterer(method, params)
        labels: np.ndarray = clusterer.fit_predict(self.embeddings)
        del clusterer
        gc.collect()
        return labels

    def cluster_all(
        self,
        methods: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply clustering for all specified methods.

        Args:
            methods: Methods to run; defaults to ``self.available_methods``.

        Returns:
            Mapping from method name to cluster label array.
        """
        target_methods = self.available_methods if methods is None else methods
        results: dict[str, np.ndarray] = {}

        for method in target_methods:
            logger.info(f"Processing {method.upper()}...")
            t0 = time.perf_counter()
            try:
                labels = self.cluster(method)
                elapsed = float(time.perf_counter() - t0)
                self.runtimes[method] = elapsed
                results[method] = labels
                self.cluster_labels[method] = labels

                metrics = self.evaluate_clustering(labels, method)
                self._metrics_cache[method] = metrics
                metrics_summary: dict[str, Any] = {
                    "n_clusters": int(len(np.unique(labels))),
                    "silhouette_score": float(metrics["silhouette_score"]),
                    "adjusted_rand_score": float(metrics["adjusted_rand_score"]),
                    "runtime_seconds": elapsed,
                }
                for key in (
                    "normalized_mutual_info",
                    "calinski_harabasz_score",
                    "davies_bouldin_score",
                    "purity",
                ):
                    if key in metrics:
                        metrics_summary[key] = float(metrics[key])
                log_metrics(
                    metrics_summary,
                    phase=f"clustering/{method}",
                    logger=logger,
                )
                gc.collect()
            except Exception as exc:
                logger.error(f"Failed to process {method}: {exc}")
                continue

        self.results = results
        return results

    def evaluate_clustering(
        self,
        cluster_labels: np.ndarray,
        method_name: str = "",
    ) -> dict[str, float]:
        """Evaluate clustering quality using multiple internal and external metrics.

        Args:
            cluster_labels: Cluster assignments to evaluate.
            method_name: Method name used in warning logs.

        Returns:
            Dictionary mapping metric names to scalar scores.
        """
        cluster_labels = cluster_labels.astype(np.int32)
        valid_mask = cluster_labels != -1
        n_valid = int(np.sum(valid_mask))

        if n_valid < 2:
            return {
                "silhouette_score": -1.0,
                "adjusted_rand_score": -1.0,
                "normalized_mutual_info": -1.0,
                "calinski_harabasz_score": -1.0,
                "davies_bouldin_score": float("inf"),
                "n_clusters": 1,
                "n_noise_points": len(self.true_labels) - n_valid,
                "purity": 0.0,
            }

        valid_embeddings = self.embeddings[valid_mask].astype(np.float64)
        valid_cluster_labels = cluster_labels[valid_mask]
        valid_true_labels = self.true_labels[valid_mask]
        n_clusters = len(np.unique(valid_cluster_labels))

        metrics: dict[str, float] = {}
        if n_clusters > 1:
            try:
                metrics["silhouette_score"] = float(
                    silhouette_score(valid_embeddings, valid_cluster_labels)
                )
            except Exception as exc:
                logger.warning(
                    f"Silhouette score calculation failed for {method_name}: {exc}"
                )
                metrics["silhouette_score"] = -1.0
            try:
                metrics["calinski_harabasz_score"] = float(
                    calinski_harabasz_score(valid_embeddings, valid_cluster_labels)
                )
            except Exception as exc:
                logger.warning(
                    f"Calinski Harabasz calculation failed for {method_name}: {exc}"
                )
                metrics["calinski_harabasz_score"] = -1.0
            try:
                metrics["davies_bouldin_score"] = float(
                    davies_bouldin_score(valid_embeddings, valid_cluster_labels)
                )
            except Exception as exc:
                logger.warning(
                    f"Davies Bouldin calculation failed for {method_name}: {exc}"
                )
                metrics["davies_bouldin_score"] = float("inf")
        else:
            metrics["silhouette_score"] = -1.0
            metrics["calinski_harabasz_score"] = -1.0
            metrics["davies_bouldin_score"] = float("inf")

        try:
            metrics["adjusted_rand_score"] = float(
                adjusted_rand_score(valid_true_labels, valid_cluster_labels)
            )
        except Exception as exc:
            logger.warning(
                f"Adjusted rand score calculation failed for {method_name}: {exc}"
            )
            metrics["adjusted_rand_score"] = -1.0
        try:
            metrics["normalized_mutual_info"] = float(
                normalized_mutual_info_score(valid_true_labels, valid_cluster_labels)
            )
        except Exception as exc:
            logger.warning(
                f"Normalized mutual info calculation failed for {method_name}: {exc}"
            )
            metrics["normalized_mutual_info"] = -1.0
        try:
            metrics["purity"] = fast_purity_calculation(
                cluster_labels, self.true_labels
            )
        except Exception as exc:
            logger.warning(f"Purity calculation failed for {method_name}: {exc}")
            metrics["purity"] = 0.0

        metrics["n_clusters"] = float(n_clusters)
        metrics["n_noise_points"] = float(len(self.true_labels) - n_valid)
        return metrics

    def compare_methods(self, methods: list[str] | None = None) -> pd.DataFrame:
        """Compare available clustering methods across multiple metrics.

        Args:
            methods: Methods to run if results are not yet populated.

        Returns:
            DataFrame with one row per method and one column per metric.
        """
        if not self.results:
            self.cluster_all(methods)

        comparison_data: list[dict[str, Any]] = []
        for method, labels in self.results.items():
            metrics = self._metrics_cache.get(method)
            if metrics is None:
                metrics = self.evaluate_clustering(labels, method)
                self._metrics_cache[method] = metrics
            row_data: dict[str, Any] = {"method": method, **metrics}
            comparison_data.append(row_data)

        comparison_df = pd.DataFrame(comparison_data)
        metrics_to_rank = [
            "silhouette_score",
            "adjusted_rand_score",
            "normalized_mutual_info",
            "calinski_harabasz_score",
            "purity",
        ]
        for metric in metrics_to_rank:
            if not comparison_df.empty and metric in comparison_df.columns:
                best_idx = comparison_df[metric].idxmax()
                best_method = comparison_df.loc[best_idx, "method"]
                best_value = comparison_df.loc[best_idx, metric]
                logger.info(
                    f"{metric:25}: {str(best_method).upper():15} ({best_value:.4f})"
                )

        return comparison_df

    def get_best_result(
        self,
        metric: str = "adjusted_rand_score",
    ) -> tuple[str, np.ndarray]:
        """Return the best clustering result for the specified metric.

        Args:
            metric: Metric name used to rank methods.

        Returns:
            Tuple of ``(best_method_name, cluster_label_array)``.

        Raises:
            ValueError: If no results are available yet.
        """
        if not self.results:
            raise ValueError("No results available. Run cluster_all() first.")

        minimize = metric == "davies_bouldin_score"
        best_score = float("inf") if minimize else -float("inf")
        best_method = next(iter(self.results))

        for method, labels in self.results.items():
            metrics = self._metrics_cache.get(method)
            if metrics is None:
                metrics = self.evaluate_clustering(labels, method)
                self._metrics_cache[method] = metrics
            score = metrics[metric]
            if (minimize and score < best_score) or (
                not minimize and score > best_score
            ):
                best_score = score
                best_method = method

        return best_method, self.results[best_method]

    def get_cluster_summary(self, method: str) -> pd.DataFrame:
        """Return per-cluster statistics for a given clustering result.

        Args:
            method: Clustering method name to summarize.

        Returns:
            DataFrame sorted by ``cluster_id``.

        Raises:
            ValueError: If ``method`` is not present in ``self.results``.
        """
        if method not in self.results:
            raise ValueError(
                f"Method {method} not found. Available: {list(self.results.keys())}"
            )

        labels = self.results[method]
        summary_data = []
        for cluster_id in np.unique(labels):
            mask = labels == cluster_id
            cluster_true_labels = self.true_labels[mask]
            if len(cluster_true_labels) == 0:
                continue

            true_label_counts = pd.Series(cluster_true_labels).value_counts()
            summary_data.append(
                {
                    "cluster_id": int(cluster_id),
                    "size": int(np.sum(mask)),
                    "most_common_true_label": int(true_label_counts.index[0]),
                    "purity": float(true_label_counts.iloc[0] / np.sum(mask)),
                    "n_unique_true_labels": int(len(true_label_counts)),
                }
            )

        return pd.DataFrame(summary_data).sort_values("cluster_id")

    @classmethod
    def evaluate_with_params(
        cls,
        embeddings: np.ndarray,
        true_labels: np.ndarray,
        method: str,
        params: dict[str, Any],
        *,
        seed: int = DEFAULT_SEED,
        n_jobs: int = DEFAULT_N_JOBS,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Cluster and evaluate using frozen hyperparameters (no Optuna).

        Safely clamps sample-count-dependent parameters when ``embeddings`` has
        fewer samples than the split on which ``params`` were selected.
        """
        arr = np.asarray(embeddings, dtype=np.float32)
        labels_arr = np.asarray(true_labels)
        n_samples = int(arr.shape[0])
        safe_params = dict(params)
        clamped: dict[str, Any] = {}

        for key in ("min_samples", "min_cluster_size", "n_clusters", "n_neighbors"):
            if key in safe_params:
                val = int(safe_params[key])
                if key == "min_cluster_size":
                    limit = max(2, n_samples)
                elif key == "n_neighbors":
                    limit = max(2, n_samples - 1)
                else:
                    limit = max(1, n_samples)
                if val > limit:
                    safe_params[key] = limit
                    clamped[key] = limit

        if clamped:
            logger.warning(
                f"Clamped frozen {method.upper()} params for n_samples={n_samples}: "
                f"{clamped}"
            )

        instance = cls(
            embeddings=arr,
            true_labels=labels_arr,
            seed=seed,
            optimizer_trials=0,
            available_methods=[method],
            n_jobs=n_jobs,
        )
        clusterer = instance._create_clusterer(method, safe_params)
        cluster_labels: np.ndarray = clusterer.fit_predict(arr)
        metrics = instance.evaluate_clustering(cluster_labels, method)
        del clusterer
        gc.collect()
        return cluster_labels, metrics
