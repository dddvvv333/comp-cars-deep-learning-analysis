"""Unit tests for Phase 5 manifold reducers, topology metrics, & graph clustering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.clustering.clustering_analyzer import ClusteringAnalyzer
from src.clustering.dimensionality_reducer import (
    DimensionalityReducer,
    compute_topology_metrics,
)
from src.config.schemas import ClusteringConfig, ConfigError
from src.hpo.search_space import load_hpo_config


def _make_clustered_embeddings(
    n_per_cluster: int = 12, n_clusters: int = 3, dim: int = 12, seed: int = 333
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for c in range(n_clusters):
        center = np.zeros(dim, dtype=np.float32)
        center[c] = 5.0
        pts = center + rng.normal(0.0, 0.4, size=(n_per_cluster, dim)).astype(
            np.float32
        )
        xs.append(pts)
        ys.append(np.full(n_per_cluster, c, dtype=np.int32))
    return np.vstack(xs), np.concatenate(ys)


def test_topology_metrics_and_identity_reducer() -> None:
    """Validate trustworthiness, continuity, Shepard Spearman, and 'none' reducer."""
    x, y = _make_clustered_embeddings(n_per_cluster=10, n_clusters=3, dim=8)
    topo = compute_topology_metrics(x, x, n_neighbors=4, max_samples=20)
    assert topo["trustworthiness"] == pytest.approx(1.0, abs=1e-4)
    assert topo["continuity"] == pytest.approx(1.0, abs=1e-4)
    assert topo["shepard_spearman"] == pytest.approx(1.0, abs=1e-4)

    small_topo = compute_topology_metrics(x[:2], x[:2])
    assert small_topo["shepard_spearman"] == 0.0

    reducer = DimensionalityReducer(
        x, y, available_methods=["none"], optimizer_trials=0
    )
    out = reducer.reduce_all()
    assert "none" in out
    norms = np.linalg.norm(out["none"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert "none" in reducer.topology_metrics
    assert reducer.runtimes["none"] >= 0.0

    applied = DimensionalityReducer.apply_with_params(x[:10], "none", {})
    assert applied.shape == (10, 8)


def test_spectral_densmap_pacmap_trimap_reducers() -> None:
    """Validate spectral, densmap, pacmap, and trimap reducer instantiation."""
    x, y = _make_clustered_embeddings(n_per_cluster=12, n_clusters=3, dim=10)

    # Spectral works fast with pure sklearn
    red_sp = DimensionalityReducer(
        x, y, available_methods=["spectral"], optimizer_trials=1, n_jobs=1
    )
    out_sp = red_sp.reduce(
        "spectral", params={"n_components": 2, "n_neighbors": 5, "affinity": "rbf"}
    )
    assert out_sp.shape == (len(x), 2)

    # DensMAP via UMAP
    out_dm = DimensionalityReducer.apply_with_params(
        x,
        "densmap",
        {"n_components": 2, "n_neighbors": 999, "min_dist": 0.1, "dens_lambda": 2.0},
        n_jobs=1,
    )
    assert out_dm.shape == (len(x), 2)

    # PaCMAP (clamped n_neighbors)
    out_pm = DimensionalityReducer.apply_with_params(
        x,
        "pacmap",
        {"n_components": 2, "n_neighbors": 999, "MN_ratio": 0.5, "FP_ratio": 2.0},
        n_jobs=1,
    )
    assert out_pm.shape == (len(x), 2)

    # TriMAP (clamped n_inliers/n_outliers/n_random)
    out_tm = DimensionalityReducer.apply_with_params(
        x,
        "trimap",
        {"n_dims": 2, "n_inliers": 99, "n_outliers": 99, "n_random": 99},
        n_jobs=1,
    )
    assert out_tm.shape == (len(x), 2)

    # Check parameter-range helpers
    assert "dens_lambda" not in red_sp._get_spectral_params_range()
    assert "MN_ratio" in red_sp._get_pacmap_params_range()
    assert "n_inliers" in red_sp._get_trimap_params_range()


def test_finch_louvain_leiden_and_hpo_modes() -> None:
    """Validate FINCH (0 trials), Louvain, Leiden, and heuristic hpo_mode."""
    x, y = _make_clustered_embeddings(n_per_cluster=10, n_clusters=3, dim=8)

    analyzer = ClusteringAnalyzer(
        x,
        y,
        available_methods=["finch", "louvain", "leiden"],
        hpo_mode="parameter_free",
        optimizer_trials=0,
        n_jobs=1,
    )
    res = analyzer.cluster_all()
    assert set(res.keys()) == {"finch", "louvain", "leiden"}
    for method in ("finch", "louvain", "leiden"):
        assert len(res[method]) == len(x)
        assert analyzer.runtimes[method] >= 0.0

    # Heuristic defaults across all algorithms
    heur = ClusteringAnalyzer(x, y, hpo_mode="fast_heuristic", n_jobs=1)
    assert heur._get_heuristic_params("finch") == {}
    assert "n_neighbors" in heur._get_heuristic_params("louvain")
    assert "min_cluster_size" in heur._get_heuristic_params("hdbscan")
    assert "distance_threshold" in heur._get_heuristic_params("agglomerative")
    assert "eps" in heur._get_heuristic_params("dbscan")
    assert "min_samples" in heur._get_heuristic_params("optics")
    with pytest.raises(ValueError, match="Unknown method"):
        heur._get_heuristic_params("bogus")

    # Clamped evaluate_with_params for graph clusterers
    lbls_l, metrics_l = ClusteringAnalyzer.evaluate_with_params(
        x[:10],
        y[:10],
        "leiden",
        {"n_neighbors": 999, "resolution": 1.0},
        n_jobs=1,
    )
    assert len(lbls_l) == 10
    assert "adjusted_rand_score" in metrics_l

    lbls_f, _ = ClusteringAnalyzer.evaluate_with_params(
        x[:10], y[:10], "finch", {}, n_jobs=1
    )
    assert len(lbls_f) == 10

    # Optuna mode for louvain with 1 trial
    opt_an = ClusteringAnalyzer(
        x, y, available_methods=["louvain"], optimizer_trials=1, n_jobs=1
    )
    assert "n_neighbors" in opt_an._get_graph_params_range()
    opt_res = opt_an.cluster("louvain", params={"n_neighbors": 5, "resolution": 1.0})
    assert len(opt_res) == len(x)


def test_clustering_config_and_stage2_yaml() -> None:
    """Validate ClusteringConfig enums and expanded stage2_clustering.yaml."""
    cfg = ClusteringConfig.from_dict(
        {
            "reducer_methods": [
                "pca",
                "umap",
                "tsne",
                "densmap",
                "spectral",
                "none",
                "pacmap",
                "trimap",
            ],
            "clustering_methods": [
                "dbscan",
                "hdbscan",
                "optics",
                "agglomerative",
                "finch",
                "louvain",
                "leiden",
            ],
            "hpo_mode": "fast_heuristic",
            "evaluate_retrieval": True,
            "retrieval_rerank": False,
            "retrieval_alpha_qe": False,
        }
    )
    assert cfg.hpo_mode == "fast_heuristic"

    schema = ClusteringConfig.to_json_schema()
    assert schema["properties"]["hpo_mode"]["enum"] == [
        "fast_heuristic",
        "optuna",
        "parameter_free",
    ]

    with pytest.raises(ConfigError, match="hpo_mode"):
        ClusteringConfig.from_dict({"hpo_mode": "invalid"})

    repo_root = Path(__file__).resolve().parent.parent
    hpo_cfg = load_hpo_config(repo_root / "configs" / "hpo" / "stage2_clustering.yaml")
    for key in ("densmap", "spectral", "pacmap", "trimap", "louvain", "leiden"):
        assert key in hpo_cfg["search_space"]
