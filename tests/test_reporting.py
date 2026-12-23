"""Offline unit tests for ``src.reporting`` and its CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.reporting import (
    EmbeddingIndex,
    build_comparison_table,
    discover_experiments,
    export_report,
    load_metrics_jsonl,
    render_markdown_report,
)
from src.reporting.cli import main as report_cli_main


def _write_fake_experiments(root: Path) -> tuple[Path, Path]:
    """Create minimal Stage 1 and Stage 2 experiment directories."""
    s1 = root / "stage1_run"
    s1.mkdir(parents=True)
    (s1 / "results.json").write_text(
        json.dumps(
            {
                "experiment_name": "resnet50_demo",
                "config": {"model_name": "resnet50", "objective": "classification"},
                "summary": {
                    "metric_name": "accuracy",
                    "baseline_accuracy": 10.0,
                    "finetuned_accuracy": 85.5,
                },
                "provenance": {"package_version": "3.2.0", "git_commit": "abc1234"},
            }
        ),
        encoding="utf-8",
    )
    (s1 / "metrics.jsonl").write_text(
        json.dumps({"event": "metric", "epoch": 1, "metrics": {"train_loss": 0.5}})
        + "\n\n",
        encoding="utf-8",
    )
    emb = np.array(
        [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    np.save(s1 / "finetuned_embeddings.npy", emb)
    np.save(s1 / "labels.npy", np.array([0, 0, 1, 2], dtype=np.int64))
    (s1 / "split_metadata.json").write_text(
        json.dumps(
            {
                "class_names": ["Toyota", "Honda", "Ford"],
                "samples": [
                    ["Toyota", ["img0.jpg"]],
                    ["Toyota", ["img1.jpg"]],
                    ["Honda", ["img2.jpg"]],
                    ["Ford", ["img3.jpg"]],
                ],
            }
        ),
        encoding="utf-8",
    )

    s2 = root / "stage2_run"
    s2.mkdir(parents=True)
    (s2 / "results.json").write_text(
        json.dumps(
            {
                "experiment_name": "resnet50_cluster",
                "original_config": {
                    "model_name": "resnet50",
                    "objective": "classification",
                },
                "finetuned_analysis": {
                    "reduction": {"best_method": "pca"},
                    "clustering": {
                        "best_method": "agglomerative",
                        "comparison_df": [
                            {
                                "method": "agglomerative",
                                "adjusted_rand_score": 0.72,
                                "normalized_mutual_info": 0.81,
                                "silhouette_score": 0.65,
                                "purity": 0.88,
                            }
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (s2 / "bad" / "results.json").parent.mkdir(parents=True)
    (s2 / "bad" / "results.json").write_text("{invalid json", encoding="utf-8")
    return s1, s2


class TestReportingExperiments:
    """Verify experiment discovery, comparison tables, and report exports."""

    @pytest.mark.unit
    def test_discover_build_render_and_export(self, tmp_path: Path) -> None:
        """Discovers Stage 1/2 runs, renders Markdown, and exports CSV/MD."""
        assert discover_experiments(tmp_path / "missing") == []
        assert build_comparison_table(tmp_path / "missing").empty
        assert "No experiments found" in render_markdown_report(
            build_comparison_table(tmp_path / "missing")
        )

        s1, _s2 = _write_fake_experiments(tmp_path)
        events = load_metrics_jsonl(s1 / "metrics.jsonl")
        assert len(events) == 1
        assert load_metrics_jsonl(tmp_path / "nope.jsonl") == []

        summaries = discover_experiments(tmp_path)
        assert [s.stage for s in summaries] == ["stage1", "stage2"]
        assert summaries[0].finetuned_metric == pytest.approx(85.5)
        assert summaries[1].best_ari == pytest.approx(0.72)

        outputs = export_report(tmp_path, tmp_path / "out")
        assert outputs["summary_csv"].exists()
        assert outputs["report_md"].exists()
        md = outputs["report_md"].read_text(encoding="utf-8")
        assert "resnet50_demo" in md
        assert "resnet50_cluster" in md


class TestEmbeddingIndexAndCLI:
    """Verify cosine similarity retrieval and ``compcars-report`` CLI."""

    @pytest.mark.unit
    def test_embedding_index_queries_and_errors(self, tmp_path: Path) -> None:
        """Retrieves expected nearest neighbor and validates inputs."""
        s1, _s2 = _write_fake_experiments(tmp_path)
        index = EmbeddingIndex.from_experiment_dir(s1, phase="finetuned")
        matches = index.query_sample(0, top_k=2)
        assert len(matches) == 2
        assert matches[0].index == 1
        assert matches[0].class_name == "Toyota"
        assert matches[0].image_paths == ["img1.jpg"]

        with pytest.raises(FileNotFoundError):
            EmbeddingIndex.from_experiment_dir(s1, phase="baseline")
        with pytest.raises(ValueError, match="2-D"):
            EmbeddingIndex(np.zeros((4,)))
        with pytest.raises(ValueError, match="top_k"):
            index.query_vector(np.array([1.0, 0.0, 0.0]), top_k=0)
        with pytest.raises(ValueError, match="dimension"):
            index.query_vector(np.array([1.0, 0.0]), top_k=1)
        with pytest.raises(IndexError):
            index.query_sample(99)

        # Fallback labels-only description
        emb = np.eye(3, dtype=np.float32)
        idx_labels = EmbeddingIndex(
            emb, labels=np.array([0, 1, 2]), class_names=["A", "B", "C"]
        )
        assert idx_labels.query_sample(0, top_k=1)[0].class_name in {"B", "C"}

    @pytest.mark.unit
    def test_report_cli_summarize_and_query(self, tmp_path: Path) -> None:
        """Runs ``summarize`` and ``query`` subcommands cleanly."""
        s1, _s2 = _write_fake_experiments(tmp_path)
        assert (
            report_cli_main(
                [
                    "summarize",
                    "--root",
                    str(tmp_path),
                    "--output-dir",
                    str(tmp_path / "rep"),
                ]
            )
            == 0
        )
        assert (tmp_path / "rep" / "report.md").exists()
        assert (
            report_cli_main(
                [
                    "query",
                    "--experiment-dir",
                    str(s1),
                    "--sample-index",
                    "0",
                    "--top-k",
                    "2",
                ]
            )
            == 0
        )

    @pytest.mark.unit
    def test_embedding_index_faiss_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Supports optional FAISS IndexFlatIP backend and errors clearly if absent."""
        import sys
        import types

        from src.reporting import EmbeddingIndex

        emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)

        # Missing faiss with explicit backend="faiss"
        monkeypatch.setitem(sys.modules, "faiss", None)  # type: ignore[arg-type]
        with pytest.raises(ImportError, match="faiss"):
            EmbeddingIndex(emb, backend="faiss")

        # Invalid backend
        with pytest.raises(ValueError, match="backend"):
            EmbeddingIndex(emb, backend="invalid")  # type: ignore[arg-type]

        # Fake faiss module
        class _FakeIndexFlatIP:
            def __init__(self, _dim: int) -> None:
                self._vecs: np.ndarray | None = None

            def add(self, mat: np.ndarray) -> None:
                self._vecs = mat.copy()

            def search(
                self, queries: np.ndarray, k: int
            ) -> tuple[np.ndarray, np.ndarray]:
                assert self._vecs is not None
                scores = queries @ self._vecs.T
                order = np.argsort(scores, axis=1)[:, ::-1][:, :k]
                top_scores = np.take_along_axis(scores, order, axis=1)
                return top_scores, order

        fake_faiss = types.SimpleNamespace(IndexFlatIP=_FakeIndexFlatIP)
        monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

        idx = EmbeddingIndex(emb, backend="faiss")
        assert idx.backend == "faiss"
        matches = idx.query_sample(0, top_k=2)
        assert [m.index for m in matches] == [1, 2]

        idx_auto = EmbeddingIndex(emb, backend="auto")
        assert idx_auto.backend == "faiss"

    @pytest.mark.unit
    def test_extraction_and_plotting_primitives(self, tmp_path: Path) -> None:
        """Verifies shared extraction and plotting helpers in src.reporting."""
        import matplotlib.pyplot as plt
        import pandas as pd

        from src.reporting import (
            annotate_bars,
            apply_publication_style,
            compute_duration_minutes,
            create_config_key,
            extract_class_overlap_metrics,
            extract_cluster_quality_metrics,
            normalize_recall_pct,
            save_figure,
        )

        key1 = create_config_key({"views": ["front", "rear"], "model_name": "resnet50"})
        key2 = create_config_key({"model_name": "resnet50", "views": ["front", "rear"]})
        assert key1 == key2

        assert compute_duration_minutes(None, "2026-01-01T00:00:00") is None
        assert compute_duration_minutes("bad", "2026-01-01T00:00:00") is None
        dur = compute_duration_minutes("2026-01-01T00:00:00", "2026-01-01T00:15:00")
        assert dur == pytest.approx(15.0)

        assert extract_cluster_quality_metrics({}) == {}
        ca = {
            "0": {"size": 10, "is_pure": True, "is_mixed": False, "is_dominant": True},
            "1": {
                "size": 5,
                "is_pure": False,
                "is_mixed": True,
                "n_unique_models": 3,
                "is_dominant": False,
            },
        }
        q_sum = extract_cluster_quality_metrics(ca, summary_only=True)
        assert q_sum["n_pure_clusters"] == 1
        q_full = extract_cluster_quality_metrics(ca)
        assert q_full["avg_models_per_mixed_cluster"] == pytest.approx(3.0)

        assert extract_class_overlap_metrics([], summary_only=True) == {
            "n_overlapping_classes": 0
        }
        assert extract_class_overlap_metrics([])["n_overlapping_classes"] == 0
        ov = extract_class_overlap_metrics([{"class_name": "Civic", "n_clusters": 2}])
        assert ov["max_clusters_per_overlapping_class"] == 2

        apply_publication_style()
        pcts = normalize_recall_pct(pd.Series([0.5, 72.5, np.nan]))
        assert pcts.iloc[0] == pytest.approx(50.0)
        assert pcts.iloc[1] == pytest.approx(72.5)
        assert np.isnan(pcts.iloc[2])

        fig, ax = plt.subplots()
        bars = ax.bar(["A", "B"], [10.0, 20.0])
        annotate_bars(ax, bars, fmt="{:.1f}%")
        out_png = save_figure(fig, tmp_path / "plots" / "bar.png", dpi=72)
        assert out_png.exists()

    @pytest.mark.unit
    def test_discover_experiments_includes_test_evaluation_metrics(
        self, tmp_path: Path
    ) -> None:
        """``discover_experiments`` surfaces held-out Stage 2 test metrics."""
        s2 = tmp_path / "stage2_with_test"
        s2.mkdir(parents=True)
        (s2 / "results.json").write_text(
            json.dumps(
                {
                    "experiment_name": "with_test_eval",
                    "finetuned_analysis": {
                        "reduction": {"best_method": "pca"},
                        "clustering": {"best_method": "agglomerative"},
                        "test_evaluation": {
                            "metrics": {
                                "adjusted_rand_score": 0.61,
                                "normalized_mutual_info": 0.74,
                                "silhouette_score": 0.52,
                                "purity": 0.80,
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        summaries = discover_experiments(tmp_path)
        assert len(summaries) == 1
        assert summaries[0].test_ari == pytest.approx(0.61)
        assert summaries[0].test_nmi == pytest.approx(0.74)
        assert summaries[0].test_silhouette == pytest.approx(0.52)
        assert summaries[0].test_purity == pytest.approx(0.80)
