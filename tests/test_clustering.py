"""Offline unit tests for ``src.clustering`` (Stage 2 CPU analysis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.preprocessing import LabelEncoder

import src.clustering as clustering_pkg
import src.clustering.dimensionality_reducer as dr_mod
from src.clustering import (
    ClusteringAnalyzer,
    ClusterVisualizer,
    DimensionalityReducer,
    fast_purity_calculation,
)


def _clustered_data() -> tuple[np.ndarray, np.ndarray]:
    """Return three well-separated 4-D Gaussian clusters."""
    rng = np.random.default_rng(42)
    centers = np.array([[0, 0, 0, 0], [8, 8, 8, 8], [-8, -8, -8, -8]], dtype=np.float32)
    parts = [rng.standard_normal((12, 4)).astype(np.float32) * 0.1 + c for c in centers]
    return np.vstack(parts), np.repeat(np.arange(3), 12).astype(np.int32)


class TestClusteringAnalyzer:
    """Verify purity calculation and ``ClusteringAnalyzer``."""

    @pytest.mark.unit
    def test_fast_purity_calculation(self) -> None:
        """Purity ignores noise points and scores pure clusters as 1.0."""
        assert fast_purity_calculation(
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([0, 0, 1, 1], dtype=np.int32),
        ) == pytest.approx(1.0)
        assert fast_purity_calculation(
            np.array([-1, 0, 0, 1, 1], dtype=np.int32),
            np.array([9, 0, 0, 1, 1], dtype=np.int32),
        ) == pytest.approx(0.8)
        assert (
            fast_purity_calculation(
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
            )
            == 0.0
        )

    @pytest.mark.unit
    def test_cluster_methods_compare_best_and_summary(self) -> None:
        """Exercise all clusterer builders, evaluation, ranking, and summary."""
        embeddings, labels = _clustered_data()
        analyzer = ClusteringAnalyzer(
            embeddings, labels, available_methods=["dbscan"], optimizer_trials=3
        )
        with pytest.raises(ValueError, match="No results"):
            analyzer.get_best_result()
        with pytest.raises(ValueError, match="Unknown method"):
            analyzer._create_clusterer("unknown", {})

        db_labels = analyzer.cluster("dbscan", params={"eps": 1.0, "min_samples": 2})
        agg_labels = analyzer.cluster(
            "agglomerative", params={"distance_threshold": 3.0, "linkage": "ward"}
        )
        hdb_labels = analyzer.cluster("hdbscan", params={"min_cluster_size": 3})
        opt_labels = analyzer.cluster("optics", params={"min_samples": 3})
        analyzer.results = {
            "dbscan": db_labels,
            "agglomerative": agg_labels,
            "hdbscan": hdb_labels,
            "optics": opt_labels,
        }

        df = analyzer.compare_methods()
        assert len(df) == 4
        best_ari, _ = analyzer.get_best_result("adjusted_rand_score")
        best_db, _ = analyzer.get_best_result("davies_bouldin_score")
        assert best_ari in analyzer.results
        assert best_db in analyzer.results

        summary = analyzer.get_cluster_summary("dbscan")
        assert isinstance(summary, pd.DataFrame)
        with pytest.raises(ValueError, match="not found"):
            analyzer.get_cluster_summary("missing")

        noise_metrics = analyzer.evaluate_clustering(np.full(len(labels), -1))
        assert noise_metrics["purity"] == 0.0
        one_cluster_metrics = analyzer.evaluate_clustering(np.zeros(len(labels)))
        assert one_cluster_metrics["silhouette_score"] == -1.0

        assert isinstance(analyzer.cluster_all(["dbscan"]), dict)

    @pytest.mark.unit
    @pytest.mark.parametrize("method", ["dbscan", "hdbscan", "optics", "agglomerative"])
    def test_optimize_parameters_all_methods(self, method: str) -> None:
        """Exercise Optuna parameter optimization for every clustering method."""
        embeddings, labels = _clustered_data()
        analyzer = ClusteringAnalyzer(
            embeddings, labels, available_methods=[method], optimizer_trials=2
        )
        params = analyzer._optimize_parameters(method)
        assert isinstance(params, dict)

    @pytest.mark.unit
    def test_cluster_raises_when_optuna_returns_empty(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``cluster`` raises when optimization yields no valid parameters."""
        embeddings, labels = _clustered_data()
        analyzer = ClusteringAnalyzer(embeddings, labels, optimizer_trials=1)
        monkeypatch.setattr(analyzer, "_optimize_parameters", lambda method: {})
        with pytest.raises(ValueError, match="Could not find valid parameters"):
            analyzer.cluster("dbscan")

        assert analyzer.cluster_all(["dbscan"]) == {}

    @pytest.mark.unit
    def test_evaluate_clustering_metric_failures(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Metric calculation errors fall back to sentinel scores."""
        import src.clustering.clustering_analyzer as ca_mod

        embeddings, labels = _clustered_data()
        analyzer = ClusteringAnalyzer(embeddings, labels, optimizer_trials=1)
        cluster_labels = np.repeat(np.arange(3), 12).astype(np.int32)

        def boom(*args: object, **kwargs: object) -> float:
            raise RuntimeError("metric error")

        monkeypatch.setattr(ca_mod, "silhouette_score", boom)
        monkeypatch.setattr(ca_mod, "calinski_harabasz_score", boom)
        monkeypatch.setattr(ca_mod, "davies_bouldin_score", boom)
        monkeypatch.setattr(ca_mod, "adjusted_rand_score", boom)
        monkeypatch.setattr(ca_mod, "normalized_mutual_info_score", boom)
        monkeypatch.setattr(ca_mod, "fast_purity_calculation", boom)

        metrics = analyzer.evaluate_clustering(cluster_labels, "test")
        assert metrics["silhouette_score"] == -1.0
        assert metrics["calinski_harabasz_score"] == -1.0
        assert metrics["davies_bouldin_score"] == float("inf")
        assert metrics["adjusted_rand_score"] == -1.0
        assert metrics["normalized_mutual_info"] == -1.0
        assert metrics["purity"] == 0.0

        assert isinstance(analyzer.compare_methods(["dbscan"]), pd.DataFrame)


class TestDimensionalityReducer:
    """Verify ``DimensionalityReducer`` across PCA, t-SNE, and UMAP."""

    @pytest.mark.unit
    def test_no_torch_dependency(self) -> None:
        """Stage 2 dimensionality reducer must stay pure CPU without torch."""
        assert "torch" not in dr_mod.__dict__

    @pytest.mark.unit
    def test_reduce_compare_and_best(self) -> None:
        """Exercise reduction with explicit params and Optuna optimization."""
        embeddings = (
            np.random.default_rng(0).standard_normal((30, 8)).astype(np.float32)
        )
        labels = np.repeat(np.arange(3), 10).astype(np.int32)
        reducer = DimensionalityReducer(
            embeddings, labels, available_methods=["pca"], optimizer_trials=2
        )
        with pytest.raises(ValueError, match="No results"):
            reducer.get_best_result()
        with pytest.raises(ValueError, match="Unknown method"):
            reducer._create_reducer("unknown", {})

        assert reducer.reduce("pca", params={"n_components": 2}).shape == (30, 2)
        assert reducer.reduce(
            "tsne", params={"n_components": 2, "perplexity": 5, "max_iter": 250}
        ).shape == (30, 2)
        assert reducer._get_umap_params_range()["metric"] == [
            "euclidean",
            "cosine",
            "manhattan",
        ]

        results = reducer.reduce_all(methods=["pca"])
        assert "pca" in results
        scores = reducer.compare_methods()
        assert "pca" in scores
        best_method, best_emb = reducer.get_best_result()
        assert best_method == "pca"
        assert best_emb.shape[0] == 30

    @pytest.mark.unit
    @pytest.mark.parametrize("method", ["pca", "tsne", "umap"])
    def test_optimize_parameters_all_methods(self, method: str) -> None:
        """Exercise Optuna optimization for PCA, t-SNE, and UMAP."""
        rng = np.random.default_rng(1)
        embeddings = rng.standard_normal((24, 6)).astype(np.float32)
        labels = np.repeat(np.arange(3), 8).astype(np.int32)
        reducer = DimensionalityReducer(
            embeddings, labels, available_methods=[method], optimizer_trials=1
        )
        params = reducer._optimize_parameters(method)
        assert isinstance(params, dict)

    @pytest.mark.unit
    def test_reduce_all_handles_method_failure(self) -> None:
        """``reduce_all`` skips failing methods without crashing."""
        rng = np.random.default_rng(2)
        embeddings = rng.standard_normal((20, 6)).astype(np.float32)
        labels = np.repeat(np.arange(2), 10).astype(np.int32)
        reducer = DimensionalityReducer(
            embeddings, labels, available_methods=["unknown"], optimizer_trials=1
        )
        assert reducer.reduce_all() == {}
        assert reducer.compare_methods(["unknown"]) == {}


class TestClusterVisualizer:
    """Verify ``ClusterVisualizer`` rendering, stats, overlap, and saving."""

    @pytest.mark.unit
    def test_visualizer_pure_mixed_and_save(
        self,
        tmp_path: Path,
        sample_image: Image.Image,
    ) -> None:
        """Render pure and mixed clusters with synthetic image entries."""
        img_path = tmp_path / "car.jpg"
        sample_image.save(img_path)

        embeddings = torch.randn(6, 4)
        cluster_labels = np.array([0, 0, 1, 1, 2, -1], dtype=np.int32)
        true_labels = np.array([0, 0, 0, 1, 2, 1], dtype=np.int32)
        val_samples = [
            ("c0", [str(img_path)]),
            {"images": torch.randn(3, 16, 16)},
            {"images": sample_image},
            ("c1", str(img_path)),
            ("c2", [str(tmp_path / "missing.jpg")]),
            ("c3", [str(img_path)]),
        ]
        encoder = LabelEncoder().fit(["Audi_A4", "BMW_M3", "Ford_GT"])

        visualizer = ClusterVisualizer(
            embeddings=embeddings,
            cluster_labels=cluster_labels,
            true_labels=true_labels,
            val_samples=val_samples,
            label_encoder=encoder,
            seed=3,
        )
        visualizer.print_cluster_statistics()
        overlap = visualizer.get_class_cluster_overlap()
        assert isinstance(overlap, pd.DataFrame)
        assert len(overlap) == 1

        assert visualizer._to_numpy_image(torch.randn(3, 16, 16)) is not None
        assert visualizer._to_numpy_image(torch.full((16, 16, 3), 255.0)) is not None
        assert visualizer._to_numpy_image(sample_image) is not None
        assert visualizer._to_numpy_image(np.zeros((16, 16, 3))) is not None
        assert visualizer._to_numpy_image(np.full((16, 16, 3), 200.0)) is not None
        assert visualizer._to_numpy_image(np.zeros((3, 16, 16))) is not None
        assert visualizer._plot_clusters_row([], [], [], "Empty") is None
        assert visualizer._plot_clusters_row([(0, {})], [[]], [[]], "No Images") is None
        assert (
            visualizer.visualize_mixed_clusters(
                n_clusters=1, max_classes_per_cluster=1, save_mode=True
            )
            is None
        )
        visualizer.visualize_best_available_clusters(
            n_clusters=2, max_classes_per_cluster=4
        )
        saved = visualizer.save_visualizations(
            tmp_path / "viz",
            n_pure_clusters=2,
            n_mixed_clusters=2,
            n_images_per_cluster=4,
        )
        assert "good_clusters" in saved
        assert "mixed_clusters" in saved

    @pytest.mark.unit
    def test_visualizer_accepts_plain_class_names_and_paths(
        self,
        tmp_path: Path,
        sample_image: Image.Image,
    ) -> None:
        """``ClusterVisualizer`` works without sklearn ``LabelEncoder``."""
        img_path = tmp_path / "car.jpg"
        sample_image.save(img_path)

        visualizer = ClusterVisualizer(
            embeddings=np.zeros((4, 2), dtype=np.float32),
            cluster_labels=np.array([0, 0, 1, 1], dtype=np.int32),
            true_labels=np.array([0, 0, 0, 1], dtype=np.int32),
            val_samples=[
                ["ClassA", [str(img_path)]],
                str(img_path),
                [str(img_path)],
                ["ClassB", [str(img_path)]],
            ],
            label_encoder=["ClassA", "ClassB"],
            seed=3,
        )
        overlap = visualizer.get_class_cluster_overlap()
        assert overlap["class_name"].tolist() == ["ClassA"]
        assert visualizer._load_sample_image(1) is not None
        assert visualizer._load_sample_image(2) is not None

    @pytest.mark.unit
    def test_visualizer_empty_clusters(self) -> None:
        """All-noise labels trigger safe empty-cluster handling."""
        visualizer = ClusterVisualizer(
            embeddings=np.zeros((2, 2)),
            cluster_labels=np.array([-1, -1]),
            true_labels=np.array([0, 0]),
            val_samples=[],
            label_encoder=["A"],
            seed=3,
        )
        visualizer.print_cluster_statistics()
        assert visualizer.visualize_good_clusters(1, save_mode=True) is None
        assert visualizer.visualize_mixed_clusters(1, save_mode=True) is None
        assert visualizer.get_class_cluster_overlap().empty
        visualizer.visualize_best_available_clusters()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "symbol",
        [
            "ClusteringAnalyzer",
            "DimensionalityReducer",
            "ClusterVisualizer",
            "fast_purity_calculation",
        ],
    )
    def test_package_exports(self, symbol: str) -> None:
        """All public symbols are exported from ``src.clustering``."""
        assert hasattr(clustering_pkg, symbol)

    @pytest.mark.unit
    def test_metric_caching_and_optuna_storage(self, tmp_path: Path) -> None:
        """Caches reduction/clustering metrics and supports SQLite Optuna storage."""
        rng = np.random.default_rng(333)
        emb = np.vstack(
            [
                rng.normal(-2.0, 0.2, size=(12, 4)),
                rng.normal(2.0, 0.2, size=(12, 4)),
            ]
        ).astype(np.float32)
        labels = np.array([0] * 12 + [1] * 12, dtype=np.int32)
        db_url = f"sqlite:///{tmp_path / 'optuna.db'}"

        reducer = DimensionalityReducer(
            emb,
            labels,
            seed=333,
            optimizer_trials=2,
            available_methods=["pca"],
            optuna_n_jobs=1,
            optuna_storage=db_url,
        )
        red_results = reducer.reduce_all()
        assert "pca" in red_results
        assert "pca" in reducer.scores
        assert reducer.compare_methods()["pca"] == reducer.scores["pca"]

        analyzer = ClusteringAnalyzer(
            red_results["pca"],
            labels,
            seed=333,
            optimizer_trials=20,
            available_methods=["agglomerative"],
            optuna_n_jobs=1,
            optuna_storage=db_url,
        )
        c_results = analyzer.cluster_all()
        assert "agglomerative" in c_results
        assert "agglomerative" in analyzer._metrics_cache
        df = analyzer.compare_methods()
        assert len(df) == 1
        best_method, _ = analyzer.get_best_result()
        assert best_method == "agglomerative"

    @pytest.mark.unit
    def test_apply_and_evaluate_with_frozen_params_clamps_small_test(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Frozen val params apply to small test splits without calling Optuna."""
        import optuna

        def _fail_optuna(*args: object, **kwargs: object) -> None:
            raise AssertionError("Optuna must not be called for frozen test eval")

        monkeypatch.setattr(optuna, "create_study", _fail_optuna)

        rng = np.random.default_rng(333)
        emb = np.vstack(
            [
                rng.normal(-2.0, 0.1, size=(6, 4)),
                rng.normal(2.0, 0.1, size=(6, 4)),
            ]
        ).astype(np.float32)
        labels = np.array([0] * 6 + [1] * 6, dtype=np.int32)

        # PCA with n_components > n_features clamps safely.
        pca_out = DimensionalityReducer.apply_with_params(
            emb, "pca", {"n_components": 50}, seed=333
        )
        assert pca_out.shape == (12, 4)

        # t-SNE with perplexity >= n_samples clamps safely.
        tsne_out = DimensionalityReducer.apply_with_params(
            emb, "tsne", {"perplexity": 50.0, "n_components": 2}, seed=333
        )
        assert tsne_out.shape == (12, 2)

        # UMAP with oversized n_neighbors/n_components clamps safely.
        umap_out = DimensionalityReducer.apply_with_params(
            emb, "umap", {"n_neighbors": 50, "n_components": 20}, seed=333
        )
        assert umap_out.shape[0] == 12

        # Clustering with oversized min_cluster_size / n_clusters clamps safely.
        clu_labels, metrics = ClusteringAnalyzer.evaluate_with_params(
            pca_out,
            labels,
            "agglomerative",
            {"n_clusters": 2},
            seed=333,
        )
        assert clu_labels.shape == (12,)
        assert "adjusted_rand_score" in metrics
        assert metrics["adjusted_rand_score"] == pytest.approx(1.0)

        hdb_labels, _ = ClusteringAnalyzer.evaluate_with_params(
            pca_out,
            labels,
            "hdbscan",
            {"min_cluster_size": 50, "min_samples": 50},
            seed=333,
        )
        assert hdb_labels.shape == (12,)
