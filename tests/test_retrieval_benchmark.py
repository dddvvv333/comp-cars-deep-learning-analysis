"""Unit tests for Phase 5 forensic CBIR benchmark and query-image CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.evaluation.retrieval_benchmark import (
    alpha_query_expansion,
    evaluate_cross_view_retrieval,
    evaluate_retrieval,
    evaluate_verification_calibration,
    k_reciprocal_rerank,
    run_retrieval_benchmark,
)
from src.models.backbone_factory import BackboneResult
from src.reporting.cli import main as report_main
from src.reporting.experiments import discover_experiments, render_markdown_report


def _separable_embeddings() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(333)
    embs: list[np.ndarray] = []
    labels: list[int] = []
    cams: list[int] = []
    for c in range(3):
        base = np.zeros(8, dtype=np.float32)
        base[c] = 1.0
        for i in range(4):
            vec = base + rng.normal(0.0, 0.05, size=8).astype(np.float32)
            embs.append(vec)
            labels.append(c)
            cams.append(i % 2)
    return (
        np.stack(embs, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(cams, dtype=np.int64),
    )


def test_alpha_qe_and_k_reciprocal_rerank() -> None:
    """Validate alpha-QE and k-reciprocal re-ranking shapes and finiteness."""
    embs, _labels, _cams = _separable_embeddings()
    expanded = alpha_query_expansion(embs, alpha=3.0, top_k=3)
    assert expanded.shape == embs.shape
    assert np.allclose(np.linalg.norm(expanded, axis=1), 1.0, atol=1e-4)

    single = alpha_query_expansion(embs[:1])
    assert single.shape == (1, embs.shape[1])

    sim = k_reciprocal_rerank(embs[:6], embs[6:], k1=4, k2=2, lambda_value=0.3)
    assert sim.shape == (6, 6)
    assert np.all(np.isfinite(sim))

    empty = k_reciprocal_rerank(embs[:0], embs[:3])
    assert empty.shape == (0, 3)


def test_evaluate_retrieval_loo_gallery_cross_view_and_verification() -> None:
    """Validate LOO, camera-aware gallery, cross-view, and verification metrics."""
    embs, labels, cams = _separable_embeddings()

    loo = evaluate_retrieval(embs, labels)
    assert loo["recall@1"] == pytest.approx(1.0)
    assert loo["mAP"] == pytest.approx(1.0)
    assert loo["mAP@R"] == pytest.approx(1.0)
    assert loo["mrr"] == pytest.approx(1.0)
    assert loo["ndcg@5"] == pytest.approx(1.0)
    assert len(loo["cmc"]) >= 1

    # Camera-aware LOO with alpha-QE + k-reciprocal re-ranking
    reranked = evaluate_retrieval(
        embs,
        labels,
        query_camera_ids=cams,
        gallery_camera_ids=cams,
        use_alpha_qe=True,
        use_rerank=True,
        rerank_k1=4,
        rerank_k2=2,
    )
    assert reranked["mAP"] > 0.9

    # Cross-view retrieval
    cv = evaluate_cross_view_retrieval(
        embs[:6], labels[:6], embs[:6] + 0.01, labels[:6]
    )
    assert cv["mean_mAP"] == pytest.approx(1.0)
    assert cv["mean_recall@1"] == pytest.approx(1.0)

    # Verification calibration
    ver = evaluate_verification_calibration(embs, labels)
    assert ver["roc_auc"] == pytest.approx(1.0)
    assert ver["eer"] == pytest.approx(0.0, abs=1e-4)
    assert ver["tar_at_far_0.01"] == pytest.approx(1.0)
    assert ver["tar_at_far_0.001"] == pytest.approx(1.0)

    # Small/degenerate verification edge cases
    assert evaluate_verification_calibration(embs[:2], labels[:2])["eer"] == 1.0
    assert (
        evaluate_verification_calibration(embs[:3], np.array([0, 0, 0]))["roc_auc"]
        == 0.0
    )

    full = run_retrieval_benchmark(embs, labels, camera_ids=cams)
    assert "verification" in full
    assert full["verification"]["roc_auc"] == pytest.approx(1.0)


def test_experiment_summary_retrieval_fields_and_query_image_cli(
    tmp_path: Path,
) -> None:
    """Validate ExperimentSummary retrieval parsing and query-image CLI."""
    exp_dir = tmp_path / "exp_stage2"
    exp_dir.mkdir()
    results = {
        "experiment_name": "demo_s2",
        "config": {"model_name": "resnet50", "objective": "metric_learning"},
        "finetuned_analysis": {
            "reduction": {"best_method": "pca"},
            "clustering": {
                "best_method": "finch",
                "comparison_df": [
                    {
                        "adjusted_rand_score": 0.8,
                        "normalized_mutual_info": 0.85,
                        "silhouette_score": 0.6,
                        "purity": 0.9,
                    }
                ],
            },
            "retrieval_evaluation": {"mAP": 0.77, "recall@1": 0.88},
            "test_retrieval_evaluation": {
                "mAP": 0.72,
                "recall@1": 0.81,
                "verification": {"eer": 0.09},
            },
        },
    }
    (exp_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    summaries = discover_experiments(tmp_path)
    assert len(summaries) == 1
    assert summaries[0].val_map == pytest.approx(0.77)
    assert summaries[0].test_map == pytest.approx(0.72)
    assert summaries[0].test_eer == pytest.approx(0.09)

    import pandas as pd

    md = render_markdown_report(
        pd.DataFrame([s.__dict__ for s in summaries])
    )
    assert "val_map" in md and "test_map" in md

    # Forensic query-image CLI test (CPU, mocked tiny backbone)
    class _Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.conv(x).mean(dim=(-2, -1))
            return out

    q_exp = tmp_path / "q_exp"
    q_exp.mkdir()
    embs, labels, _cams = _separable_embeddings()
    np.save(q_exp / "finetuned_embeddings.npy", embs)
    np.save(q_exp / "labels.npy", labels)
    (q_exp / "config.json").write_text(
        json.dumps({"model_name": "tiny", "image_size": [24, 24], "grayscale": False}),
        encoding="utf-8",
    )
    img_path = tmp_path / "query.jpg"
    Image.fromarray(np.full((24, 24, 3), 120, dtype=np.uint8)).save(img_path)

    with patch(
        "src.models.backbone_factory.build_vision_backbone",
        return_value=BackboneResult(
            module=_Dummy(), embedding_dim=8, provider="tv", model_name="tiny"
        ),
    ):
        rc = report_main(
            [
                "query-image",
                "--experiment-dir",
                str(q_exp),
                "--image",
                str(img_path),
                "--top-k",
                "3",
            ]
        )
        assert rc == 0

        rc_rr = report_main(
            [
                "query-image",
                "--experiment-dir",
                str(q_exp),
                "--image",
                str(img_path),
                "--top-k",
                "3",
                "--rerank",
            ]
        )
        assert rc_rr == 0
