"""Offline unit tests for ``src.pipeline``."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

import src.pipeline as pipeline_pkg
from src.models.clip_model import CLIPModel, CLIPProcessor
from src.models.vision_model import models as tv_models
from src.pipeline import (
    EmbeddingsPipeline,
    EmbeddingsPipelineError,
    FineTuningPipeline,
    FineTuningPipelineError,
    create_embeddings_pipeline,
    create_finetuning_pipeline,
)
from tests.conftest import DummyCLIPBackbone, DummyCLIPProcessor, DummyVisionBackbone


class TestFineTuningPipeline:
    """Verify vision and CLIP fine-tuning pipelines offline."""

    @pytest.mark.unit
    def test_errors_before_setup(self, synthetic_dataset_df: pd.DataFrame) -> None:
        """Pipeline raises when methods are invoked before prerequisites."""
        pipeline = create_finetuning_pipeline({}, synthetic_dataset_df, "exp")
        assert "FineTuningPipeline" in str(pipeline)
        assert "dataset=no" in repr(pipeline)
        with pytest.raises(FineTuningPipelineError):
            pipeline.create_model()
        with pytest.raises(FineTuningPipelineError):
            pipeline.extract_baseline_embeddings()
        with pytest.raises(FineTuningPipelineError):
            pipeline.run_finetuning()
        with pytest.raises(FineTuningPipelineError):
            pipeline.extract_finetuned_embeddings()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "scheduler_type",
        ["cosine_warmup", "reduce_on_plateau", "cosine"],
    )
    def test_vision_metric_learning_pipeline_run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
        scheduler_type: str,
    ) -> None:
        """Run full vision metric-learning pipeline with mocked backbone."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        config: dict[str, Any] = {
            "model_name": "resnet18",
            "objective": "metric_learning",
            "finetune_criterion": "contrastive",
            "views": ["front"],
            "min_images": 5,
            "image_size": [16, 16],
            "batch_size": 4,
            "p_classes": 2,
            "k_samples": 2,
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "test_ratio": 0.2,
            "finetune_epochs": 1,
            "warmup_epochs": 0,
            "use_scheduler": True,
            "scheduler_type": scheduler_type,
            "use_early_stopping": True,
            "patience": 2,
            "use_amp": False,
            "device": "cpu",
        }
        pipeline = create_finetuning_pipeline(
            config, synthetic_dataset_df, f"vision_{scheduler_type}", "vision"
        )
        pipeline.create_dataset()
        pipeline.create_model()
        pipeline.extract_baseline_embeddings()
        pipeline.run_finetuning()
        pipeline.extract_finetuned_embeddings()
        zip_path = pipeline.save_results(tmp_path)
        assert zip_path.exists()

    @pytest.mark.unit
    def test_vision_classification_and_mismatched_loss(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """Classification uses torch.nn losses and rejects metric-only losses."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        config: dict[str, Any] = {
            "model_name": "resnet18",
            "objective": "classification",
            "finetune_criterion": "CrossEntropyLoss",
            "views": ["front"],
            "min_images": 5,
            "image_size": [16, 16],
            "batch_size": 4,
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "test_ratio": 0.2,
            "finetune_epochs": 1,
            "warmup_epochs": 0,
            "use_scheduler": False,
            "use_early_stopping": False,
            "use_amp": False,
            "device": "cpu",
        }
        pipeline = create_finetuning_pipeline(
            config, synthetic_dataset_df, "cls_exp", "vision"
        )
        pipeline.create_dataset()
        pipeline.create_model()
        pipeline.extract_baseline_embeddings()
        history = pipeline.run_finetuning()
        assert len(history["train_loss"]) == 1

        pipeline.config["finetune_criterion"] = {"type": "triplet"}
        with pytest.raises(FineTuningPipelineError, match="metric_learning"):
            pipeline.run_finetuning()

    @pytest.mark.unit
    def test_clip_pipeline_full_execution(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        dummy_clip_components: tuple[DummyCLIPBackbone, DummyCLIPProcessor],
        tmp_path: Path,
    ) -> None:
        """Run full CLIP phased fine-tuning pipeline offline."""
        backbone, processor = dummy_clip_components
        monkeypatch.setattr(
            CLIPModel, "from_pretrained", lambda *args, **kwargs: backbone
        )
        monkeypatch.setattr(
            CLIPProcessor, "from_pretrained", lambda *args, **kwargs: processor
        )
        monkeypatch.setattr(
            FineTuningPipeline,
            "save_results",
            lambda self, save_dir=tmp_path: tmp_path / f"{self.experiment_name}.zip",
        )
        config: dict[str, Any] = {
            "model_name": "clip-vit-base-patch32",
            "model_type": "multimodal",
            "objective": "CLIP",
            "views": ["front"],
            "min_images": 5,
            "image_size": [16, 16],
            "batch_size": 4,
            "train_ratio": 0.6,
            "val_ratio": 0.2,
            "test_ratio": 0.2,
            "use_amp": False,
            "device": "cpu",
            "clip_finetuning_phases": {
                "phase 1": {"type": "text", "epochs": 1, "warmup_steps": 0, "lr": 1e-4},
                "phase 2": {
                    "type": "vision",
                    "epochs": 1,
                    "warmup_steps": 0,
                    "lr": 1e-4,
                },
            },
        }
        pipeline = create_finetuning_pipeline(
            config, synthetic_dataset_df, "clip_exp", "clip"
        )
        results = pipeline.run_full_pipeline()
        assert results["summary"]["metric_name"] == "recall@1"


class TestEmbeddingsPipeline:
    """Verify embeddings loading, analysis, comparison, and archiving."""

    def _base_config(self) -> dict[str, Any]:
        return {
            "views": ["front"],
            "min_images": 5,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "batch_size": 4,
            "num_workers": 0,
            "seed": 3,
            "reducer_methods": ["pca"],
            "clustering_methods": ["agglomerative"],
            "reducer_trials": 2,
            "clustering_trials": 2,
            "generate_visualizations": True,
        }

    @pytest.mark.unit
    def test_error_paths_before_loading(
        self,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Verify guard clauses raise ``EmbeddingsPipelineError``."""
        pipeline = create_embeddings_pipeline(
            self._base_config(), synthetic_dataset_df, "err_exp"
        )
        assert "EmbeddingsPipeline" in str(pipeline)
        assert "baseline=no" in repr(pipeline)

        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_embeddings_from_files(tmp_path / "missing.pt")
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_embeddings_from_zip(tmp_path / "missing.zip")
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.analyze_baseline_embeddings()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.analyze_finetuned_embeddings()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.compare_results()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_results_from_zip(tmp_path / "missing.zip")

    @pytest.mark.unit
    def test_file_and_zip_comparative_analysis(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Run full comparative analysis from files and ZIP archives."""
        pipeline = create_embeddings_pipeline(
            self._base_config(), synthetic_dataset_df, "emb_exp"
        )
        pipeline.create_dataset_for_labels()
        assert pipeline.baseline_labels is not None
        n_val = len(pipeline.baseline_labels)

        base_emb = torch.randn(n_val, 8)
        ft_emb = base_emb + 0.5
        base_path = tmp_path / "baseline_embeddings.pt"
        ft_path = tmp_path / "finetuned_embeddings.pt"
        bad_ft_path = tmp_path / "bad_ft.pt"
        torch.save(base_emb, base_path)
        torch.save(ft_emb, ft_path)
        torch.save(torch.randn(n_val + 1, 8), bad_ft_path)

        with pytest.raises(EmbeddingsPipelineError, match="do not match"):
            pipeline.load_embeddings_from_files(base_path, bad_ft_path)

        fake_analysis = {
            "reduction": {"best_method": "pca", "best_embeddings_shape": [n_val, 2]},
            "clustering": {
                "best_method": "agglomerative",
                "comparison_df": [
                    {
                        "method": "agglomerative",
                        "adjusted_rand_score": 0.5,
                        "silhouette_score": 0.4,
                        "calinski_harabasz_score": 10.0,
                        "normalized_mutual_info": 0.6,
                    }
                ],
            },
        }
        monkeypatch.setattr(
            EmbeddingsPipeline,
            "_analyze_embeddings",
            lambda self, embeddings, labels, phase: fake_analysis,
        )
        original_save = EmbeddingsPipeline.save_results
        monkeypatch.setattr(
            EmbeddingsPipeline,
            "save_results",
            lambda self, save_dir=tmp_path: original_save(self, tmp_path),
        )

        res_files = pipeline.run_full_analysis_from_files(base_path, ft_path)
        assert "comparison" in res_files
        res_base = pipeline.run_full_analysis_from_files(base_path)
        assert "baseline_analysis" in res_base
        res_ft = pipeline.run_finetuned_analysis_from_files(ft_path)
        assert "finetuned_analysis" in res_ft

        input_zip = tmp_path / "input.zip"
        with zipfile.ZipFile(input_zip, "w") as zf:
            zf.write(base_path, "baseline_embeddings.pt")
            zf.write(ft_path, "finetuned_embeddings.pt")
            zf.writestr("config.json", json.dumps({"seed": 3}))

        assert "baseline_analysis" in pipeline.run_baseline_analysis_from_zip(input_zip)
        assert "finetuned_analysis" in pipeline.run_finetuned_analysis_from_zip(
            input_zip
        )
        assert "comparison" in pipeline.run_full_analysis_from_zip(input_zip)

        saved_zip = Path(res_files["saved_to"])
        loaded = pipeline.load_results_from_zip(saved_zip)
        assert "baseline_analysis" in loaded

        compared = pipeline.compare_saved_results(
            saved_zip, saved_zip, save_comparison=False
        )
        assert "performance_improvement" in compared

    @pytest.mark.unit
    def test_embeddings_pipeline_analyze_real_pca_and_agglomerative(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Exercise ``_analyze_embeddings`` end-to-end with real PCA and clustering."""
        from src.utils.clustering_analyzer import ClusteringAnalyzer

        config = self._base_config()
        config["reducer_trials"] = 1
        config["clustering_trials"] = 2
        pipeline = create_embeddings_pipeline(config, synthetic_dataset_df, "real_exp")
        pipeline.create_dataset_for_labels()
        assert pipeline.baseline_labels is not None

        monkeypatch.setattr(
            ClusteringAnalyzer,
            "_optimize_parameters",
            lambda self, method: {"distance_threshold": 0.5, "linkage": "ward"},
        )

        embeddings = pipeline.baseline_labels.float().unsqueeze(1).repeat(1, 6) * 10.0
        pipeline.baseline_embeddings = embeddings
        result = pipeline.analyze_baseline_embeddings()
        assert result["reduction"]["best_method"] == "pca"
        assert "clustering" in result
        assert "visualization" in result

        saved_zip = pipeline.save_results(tmp_path)
        assert saved_zip.exists()

    @pytest.mark.unit
    def test_embeddings_pipeline_missing_finetuned_paths(
        self,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Missing sibling baseline or fine-tuned embeddings raise errors."""
        pipeline = create_embeddings_pipeline(
            self._base_config(), synthetic_dataset_df, "ft_err"
        )
        ft_path = tmp_path / "finetuned_embeddings.pt"
        torch.save(torch.randn(4, 4), ft_path)
        with pytest.raises(EmbeddingsPipelineError, match="Baseline embeddings"):
            pipeline.run_finetuned_analysis_from_files(ft_path)

        base_only_zip = tmp_path / "base_only.zip"
        base_path = tmp_path / "baseline_embeddings.pt"
        torch.save(torch.randn(4, 4), base_path)
        with zipfile.ZipFile(base_only_zip, "w") as zf:
            zf.write(base_path, "baseline_embeddings.pt")
        with pytest.raises(EmbeddingsPipelineError, match="fine-tuned"):
            pipeline.run_finetuned_analysis_from_zip(base_only_zip)
        with pytest.raises(EmbeddingsPipelineError, match="Fine-tuned"):
            pipeline.run_comparative_analysis_from_zip(base_only_zip)

        bad_results_zip = tmp_path / "bad_res.zip"
        with zipfile.ZipFile(bad_results_zip, "w") as zf:
            zf.writestr("results.json", json.dumps({}))
        with pytest.raises(EmbeddingsPipelineError, match="baseline analysis"):
            pipeline.compare_saved_results(
                bad_results_zip, bad_results_zip, save_comparison=False
            )

    @pytest.mark.unit
    def test_compare_saved_results_saves_files(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """``compare_saved_results`` writes JSON and CSV when requested."""
        import src.pipeline.embeddings_pipeline as ep_mod

        monkeypatch.setattr(ep_mod, "PROJECT_ROOT", tmp_path)
        pipeline = create_embeddings_pipeline(
            self._base_config(), synthetic_dataset_df, "cmp_save"
        )
        analysis = {
            "reduction": {"best_method": "pca"},
            "clustering": {
                "best_method": "agglomerative",
                "comparison_df": [
                    {
                        "method": "agglomerative",
                        "adjusted_rand_score": 0.5,
                        "silhouette_score": 0.4,
                        "calinski_harabasz_score": 10.0,
                        "normalized_mutual_info": 0.6,
                    }
                ],
            },
        }
        payload = {"baseline_analysis": analysis, "finetuned_analysis": analysis}
        res_zip = tmp_path / "res.zip"
        with zipfile.ZipFile(res_zip, "w") as zf:
            zf.writestr("results.json", json.dumps(payload))

        comparison = pipeline.compare_saved_results(
            res_zip, res_zip, save_comparison=True
        )
        assert "performance_improvement" in comparison
        assert (tmp_path / "results").exists()

    @pytest.mark.unit
    def test_missing_zip_entries_raise(
        self,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Missing files inside ZIP archives raise ``EmbeddingsPipelineError``."""
        empty_zip = tmp_path / "empty.zip"
        with zipfile.ZipFile(empty_zip, "w") as zf:
            zf.writestr("other.txt", "hello")

        pipeline = create_embeddings_pipeline(
            self._base_config(), synthetic_dataset_df, "zip_err"
        )
        with pytest.raises(EmbeddingsPipelineError, match="baseline_embeddings.pt"):
            pipeline.load_embeddings_from_zip(empty_zip)
        with pytest.raises(EmbeddingsPipelineError, match="results.json"):
            pipeline.load_results_from_zip(empty_zip)

    @pytest.mark.unit
    def test_package_exports(self) -> None:
        """Pipeline classes are re-exported from ``src.pipeline``."""
        assert hasattr(pipeline_pkg, "FineTuningPipeline")
        assert hasattr(pipeline_pkg, "EmbeddingsPipeline")
