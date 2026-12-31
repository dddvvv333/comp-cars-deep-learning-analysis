"""Offline unit tests for Stage 1 & Stage 2 pipelines and CLI scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

import src.pipeline as pipeline_pkg
from scripts.pipeline import embeddings as embeddings_cli
from scripts.pipeline import finetuning as finetuning_cli
from src.clustering.clustering_analyzer import ClusteringAnalyzer
from src.models.backbone_factory import tv_models
from src.models.clip_model import CLIPModel, CLIPProcessor
from src.pipeline import (
    EmbeddingsPipeline,
    EmbeddingsPipelineError,
    FineTuningPipeline,
    FineTuningPipelineError,
    create_embeddings_pipeline,
    create_finetuning_pipeline,
)
from tests.conftest import DummyCLIPBackbone, DummyCLIPProcessor, DummyVisionBackbone


def _clustering_config(**overrides: Any) -> dict[str, Any]:
    """Return a minimal Stage 2 CPU clustering config for unit tests."""
    cfg: dict[str, Any] = {
        "seed": 3,
        "reducer_methods": ["pca"],
        "clustering_methods": ["agglomerative"],
        "reducer_trials": 1,
        "clustering_trials": 2,
        "generate_visualizations": True,
    }
    cfg.update(overrides)
    return cfg


def _fake_analysis(n_samples: int) -> dict[str, Any]:
    """Return deterministic mocked reduction/clustering payload."""
    return {
        "reduction": {"best_method": "pca", "best_embeddings_shape": [n_samples, 2]},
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


class TestFineTuningPipeline:
    """Verify Stage 1 (GPU) vision and CLIP fine-tuning pipelines offline."""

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
    def test_vision_metric_learning_pipeline_exports_plain_dir(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
        scheduler_type: str,
    ) -> None:
        """Stage 1 exports a self-contained plain directory (no ZIP)."""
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
        out_dir = pipeline.save_results(tmp_path)

        assert out_dir.is_dir()
        for name in (
            "config.json",
            "results.json",
            "baseline_embeddings.npy",
            "finetuned_embeddings.npy",
            "labels.npy",
            "split_metadata.json",
            "training_history.pt",
            "model.pth",
            "dataset_stats.csv",
        ):
            assert (out_dir / name).exists(), f"Missing Stage 1 artifact: {name}"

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
            "train_ratio": 0.4,
            "val_ratio": 0.4,
            "test_ratio": 0.2,
            "finetune_epochs": 1,
            "warmup_epochs": 0,
            "use_scheduler": False,
            "use_early_stopping": False,
            "use_amp": False,
            "device": "cpu",
        }
        pipeline = create_finetuning_pipeline(config, synthetic_dataset_df, "cls_exp")
        pipeline.create_dataset()
        pipeline.create_model()
        pipeline.extract_baseline_embeddings()
        history = pipeline.run_finetuning()
        assert len(history["train_loss"]) == 1

        pipeline.config["finetune_criterion"] = {"type": "triplet"}
        with pytest.raises(FineTuningPipelineError, match="metric_learning"):
            pipeline.run_finetuning()

    @pytest.mark.unit
    def test_clip_pipeline_auto_detects_model_type(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        dummy_clip_components: tuple[DummyCLIPBackbone, DummyCLIPProcessor],
        tmp_path: Path,
    ) -> None:
        """``create_finetuning_pipeline`` infers CLIP from ``config['model_type']``."""
        backbone, processor = dummy_clip_components
        monkeypatch.setattr(
            CLIPModel, "from_pretrained", lambda *args, **kwargs: backbone
        )
        monkeypatch.setattr(
            CLIPProcessor, "from_pretrained", lambda *args, **kwargs: processor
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
        pipeline = create_finetuning_pipeline(config, synthetic_dataset_df, "clip_exp")
        assert pipeline.model_type == "clip"
        assert pipeline.dataset_model_type == "multimodal"
        out_dir = tmp_path / "clip_stage1"
        results = pipeline.run_full_pipeline(output_dir=out_dir)
        assert results["summary"]["metric_name"] == "recall@1"
        assert results["saved_to"] == str(out_dir)
        assert (out_dir / "labels.npy").exists()
        assert (out_dir / "split_metadata.json").exists()


class TestEmbeddingsPipeline:
    """Verify Stage 2 (CPU) embeddings loading, analysis, and plain-dir outputs."""

    @pytest.mark.unit
    def test_error_paths_before_loading(self, tmp_path: Path) -> None:
        """Verify guard clauses raise ``EmbeddingsPipelineError``."""
        pipeline = create_embeddings_pipeline(_clustering_config(), experiment_name="e")
        assert "EmbeddingsPipeline" in str(pipeline)
        assert "baseline=no" in repr(pipeline)

        with pytest.raises(EmbeddingsPipelineError, match="At least one"):
            pipeline.load_embeddings_from_files()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_embeddings_from_files(tmp_path / "missing.pt")
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_embeddings_from_files(
                finetuned_embeddings_path=tmp_path / "missing_ft.npy"
            )
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.load_from_experiment_dir(tmp_path / "missing_dir")
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.analyze_baseline_embeddings()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.analyze_finetuned_embeddings()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.compare_results()
        with pytest.raises(EmbeddingsPipelineError):
            pipeline.compare_with_saved_baseline(tmp_path / "baseline")
        with pytest.raises(EmbeddingsPipelineError, match="no dataset DataFrame"):
            pipeline.create_dataset_for_labels()
        with pytest.raises(EmbeddingsPipelineError, match="Invalid mode"):
            pipeline.run_experiment_dir(tmp_path, mode="invalid")

    @pytest.mark.unit
    def test_stage1_to_stage2_handoff_without_dataset_df(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Stage 2 runs end-to-end with ``df=None`` from Stage 1 outputs."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        stage1_dir = tmp_path / "stage1"
        stage2_dir = tmp_path / "stage2"
        train_cfg: dict[str, Any] = {
            "model_name": "resnet18",
            "objective": "classification",
            "finetune_criterion": "CrossEntropyLoss",
            "views": ["front"],
            "min_images": 5,
            "image_size": [16, 16],
            "batch_size": 4,
            "train_ratio": 0.4,
            "val_ratio": 0.4,
            "test_ratio": 0.2,
            "finetune_epochs": 1,
            "warmup_epochs": 0,
            "use_scheduler": False,
            "use_early_stopping": False,
            "use_amp": False,
            "device": "cpu",
        }
        ft_pipeline = create_finetuning_pipeline(
            train_cfg, synthetic_dataset_df, "handoff_exp"
        )
        ft_pipeline.run_full_pipeline(output_dir=stage1_dir)

        monkeypatch.setattr(
            ClusteringAnalyzer,
            "_optimize_parameters",
            lambda self, method: {"distance_threshold": 0.5, "linkage": "ward"},
        )
        emb_pipeline = create_embeddings_pipeline(
            _clustering_config(), df=None, experiment_name="handoff_emb"
        )
        res = emb_pipeline.run_experiment_dir(
            stage1_dir, output_dir=stage2_dir, mode="full"
        )
        assert res["dataset_info"]["source"] == "split_metadata.json"
        assert "baseline_analysis" in res
        assert "finetuned_analysis" in res
        assert "comparison" in res
        assert res["config"]["model_name"] == "resnet18"
        assert (stage2_dir / "results.json").exists()
        assert (stage2_dir / "labels.npy").exists()
        assert (stage2_dir / "baseline_embeddings.npy").exists()
        assert (stage2_dir / "finetuned_embeddings.npy").exists()
        assert (stage2_dir / "performance_comparison.csv").exists()

        # Verify per-experiment structured log artifacts for both stages
        for exp_dir, expected_stage, expected_name in (
            (stage1_dir, "training", "handoff_exp"),
            (stage2_dir, "clustering", "handoff_emb"),
        ):
            assert (exp_dir / "run.log").exists()
            events = [
                json.loads(line)
                for line in (exp_dir / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            assert events
            assert any(
                ev.get("stage") == expected_stage
                and ev.get("experiment") == expected_name
                for ev in events
            )
            metric_events = [
                json.loads(line)
                for line in (exp_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            assert metric_events
            assert metric_events[0]["event"] == "hyperparams"

    @pytest.mark.unit
    def test_legacy_dir_fallback_and_baseline_comparison(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Legacy dirs without ``labels.npy`` fall back to ``df`` reconstruction."""
        legacy_dir = tmp_path / "legacy_ft"
        legacy_dir.mkdir()
        probe = create_embeddings_pipeline(
            {
                "views": ["front"],
                "min_images": 5,
                "train_ratio": 0.5,
                "val_ratio": 0.25,
                "test_ratio": 0.25,
                "seed": 3,
            },
            df=synthetic_dataset_df,
        )
        probe.create_dataset_for_labels()
        assert probe.baseline_labels is not None
        n_val = len(probe.baseline_labels)

        torch.save(torch.randn(n_val, 8), legacy_dir / "baseline_embeddings.pt")
        torch.save(torch.randn(n_val, 8), legacy_dir / "finetuned_embeddings.pt")
        (legacy_dir / "config.json").write_text(
            json.dumps(
                {
                    "views": ["front"],
                    "min_images": 5,
                    "train_ratio": 0.5,
                    "val_ratio": 0.25,
                    "test_ratio": 0.25,
                    "seed": 3,
                    "save_all_clusters": False,
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(
            EmbeddingsPipeline,
            "_analyze_embeddings",
            lambda self, embeddings, labels, phase: _fake_analysis(len(labels)),
        )

        base_out = tmp_path / "base_out"
        base_pipe = create_embeddings_pipeline(
            _clustering_config(), df=synthetic_dataset_df, experiment_name="base"
        )
        base_res = base_pipe.run_experiment_dir(
            legacy_dir, output_dir=base_out, mode="baseline"
        )
        assert base_res["dataset_info"]["source"] == "legacy_car_dataset"
        assert "save_all_clusters" not in base_res["config"]

        ft_out = tmp_path / "ft_out"
        ft_pipe = create_embeddings_pipeline(
            _clustering_config(), df=synthetic_dataset_df, experiment_name="ft"
        )
        ft_res = ft_pipe.run_experiment_dir(
            legacy_dir,
            output_dir=ft_out,
            mode="finetuned",
            baseline_results_dir=base_out,
        )
        assert ft_res["analysis_type"] == "finetuned_only"
        assert "comparison" in ft_res
        assert "baseline_source" in ft_res["comparison"]

    @pytest.mark.unit
    def test_file_based_methods_and_shape_mismatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Standalone ``.npy`` file methods work without a DataFrame."""
        rng = np.random.default_rng(7)
        base = rng.standard_normal((10, 6)).astype(np.float32)
        ft = base + 0.25
        labels = np.repeat([0, 1], 5).astype(np.int64)

        base_path = tmp_path / "baseline.npy"
        ft_path = tmp_path / "finetuned.npy"
        bad_ft_path = tmp_path / "bad_ft.npy"
        labels_path = tmp_path / "labels.npy"
        np.save(base_path, base)
        np.save(ft_path, ft)
        np.save(bad_ft_path, rng.standard_normal((12, 6)).astype(np.float32))
        np.save(labels_path, labels)

        monkeypatch.setattr(
            EmbeddingsPipeline,
            "_analyze_embeddings",
            lambda self, embeddings, labels, phase: _fake_analysis(len(labels)),
        )

        pipeline = create_embeddings_pipeline(_clustering_config(), df=None)
        with pytest.raises(EmbeddingsPipelineError, match="do not match"):
            pipeline.load_embeddings_from_files(base_path, bad_ft_path)
        with pytest.raises(EmbeddingsPipelineError, match="Labels file not found"):
            pipeline.load_embeddings_from_files(
                base_path, labels_path=tmp_path / "no_labels.npy"
            )

        assert "baseline_analysis" in pipeline.run_full_analysis_from_files(
            base_path, labels_path=labels_path, output_dir=tmp_path / "out_base"
        )
        assert "finetuned_analysis" in pipeline.run_finetuned_analysis_from_files(
            ft_path, labels_path=labels_path, output_dir=tmp_path / "out_ft"
        )
        assert "comparison" in pipeline.run_full_analysis_from_files(
            base_path,
            ft_path,
            labels_path=labels_path,
            output_dir=tmp_path / "out_full",
        )


class TestPipelineCLIs:
    """Verify Stage 1 and Stage 2 CLI entrypoints."""

    @pytest.mark.unit
    def test_finetuning_cli_runs_and_handles_missing_dataset(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Stage 1 CLI loads validated YAML and exports artifacts."""
        csv_path = tmp_path / "dataset.csv"
        synthetic_dataset_df.to_csv(csv_path, index=False)
        cfg_path = tmp_path / "train.yaml"
        cfg_path.write_text(
            "\n".join(
                [
                    "model_name: resnet18",
                    "objective: classification",
                    "finetune_criterion: CrossEntropyLoss",
                    "views: ['front']",
                    "min_images: 5",
                    "image_size: [16, 16]",
                    "batch_size: 4",
                    "train_ratio: 0.6",
                    "val_ratio: 0.2",
                    "test_ratio: 0.2",
                    "finetune_epochs: 1",
                    "warmup_epochs: 0",
                    "use_scheduler: false",
                    "use_early_stopping: false",
                    "use_amp: false",
                    "device: cpu",
                ]
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        out_dir = tmp_path / "cli_stage1"
        cli_log = tmp_path / "cli_stage1.log"
        code = finetuning_cli.main(
            [
                "--config",
                str(cfg_path),
                "--dataset",
                str(csv_path),
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--log-level",
                "INFO",
                "--log-format",
                "json",
                "--log-file",
                str(cli_log),
            ]
        )
        assert code == 0
        assert (out_dir / "labels.npy").exists()
        assert (out_dir / "events.jsonl").exists()
        assert (out_dir / "metrics.jsonl").exists()
        assert cli_log.exists()

        missing_code = finetuning_cli.main(
            ["--config", str(cfg_path), "--dataset", str(tmp_path / "nope.csv")]
        )
        assert missing_code == 1

    @pytest.mark.unit
    def test_embeddings_cli_single_and_batch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Stage 2 CLI works in single-directory and batch modes."""
        cfg_path = tmp_path / "clustering.yaml"
        cfg_path.write_text(
            "\n".join(
                [
                    "seed: 3",
                    "reducer_methods: ['pca']",
                    "reducer_trials: 1",
                    "clustering_methods: ['agglomerative']",
                    "clustering_trials: 1",
                    "generate_visualizations: false",
                ]
            ),
            encoding="utf-8",
        )
        results_root = tmp_path / "models"
        ft_dir = results_root / "resnet50" / "classification" / "finetuning" / "front"
        ft_dir.mkdir(parents=True)
        rng = np.random.default_rng(1)
        np.save(ft_dir / "baseline_embeddings.npy", rng.standard_normal((8, 4)))
        np.save(ft_dir / "finetuned_embeddings.npy", rng.standard_normal((8, 4)))
        np.save(ft_dir / "labels.npy", np.repeat([0, 1], 4))
        (ft_dir / "config.json").write_text(
            json.dumps({"model_name": "resnet50"}), encoding="utf-8"
        )

        monkeypatch.setattr(
            EmbeddingsPipeline,
            "_analyze_embeddings",
            lambda self, embeddings, labels, phase: _fake_analysis(len(labels)),
        )

        single_out = tmp_path / "single_out"
        assert (
            embeddings_cli.main(
                [
                    "--config",
                    str(cfg_path),
                    "--dataset",
                    str(tmp_path / "missing.csv"),
                    "--experiment-dir",
                    str(ft_dir),
                    "--output-dir",
                    str(single_out),
                    "--log-level",
                    "INFO",
                    "--log-format",
                    "json",
                ]
            )
            == 0
        )
        assert (single_out / "results.json").exists()
        assert (single_out / "events.jsonl").exists()
        assert (single_out / "metrics.jsonl").exists()

        assert (
            embeddings_cli.main(
                [
                    "--config",
                    str(cfg_path),
                    "--dataset",
                    str(tmp_path / "missing.csv"),
                    "--results-dir",
                    str(results_root),
                    "--models",
                    "resnet50",
                ]
            )
            == 0
        )
        batch_out = (
            results_root / "resnet50" / "classification" / "embeddings" / "front"
        )
        assert (batch_out / "results.json").exists()

    @pytest.mark.unit
    def test_package_exports(self) -> None:
        """Pipeline classes are re-exported from ``src.pipeline``."""
        assert hasattr(pipeline_pkg, "FineTuningPipeline")
        assert hasattr(pipeline_pkg, "EmbeddingsPipeline")

    @pytest.mark.unit
    def test_vision_cosine_warmup_no_double_warmup_and_arcface_optimizer(
        self,
        synthetic_dataset_df: pd.DataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Vision cosine_warmup passes warmup_epochs=0; ArcFace W is optimized."""
        captured: dict[str, Any] = {}

        def _fake_finetune(**kwargs: Any) -> dict[str, list[Any]]:
            captured.update(kwargs)
            return {
                "train_loss": [1.0],
                "val_loss": [0.9],
                "val_accuracy": [50.0],
                "val_recall@1": [50.0],
                "val_recall@3": [70.0],
                "val_recall@5": [80.0],
            }

        cfg = {
            "model_type": "vision",
            "model_name": "resnet18",
            "objective": "metric_learning",
            "views": ["front"],
            "min_images": 3,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "finetune_epochs": 10,
            "warmup_epochs": 3,
            "use_scheduler": True,
            "scheduler_type": "cosine_warmup",
            "finetune_criterion": {"type": "arcface"},
            "finetune_head_lr": 1e-3,
        }
        pipe = FineTuningPipeline(cfg, synthetic_dataset_df, experiment_name="arc_t")
        pipe.dataset_dict = {
            "dataset": type(
                "_DS",
                (),
                {"get_num_classes_for_training": lambda self: 3},
            )()
        }
        backbone = torch.nn.Linear(4, 4)
        head = torch.nn.Identity()
        pipe.model = type(
            "_M",
            (),
            {
                "objective": "metric_learning",
                "embedding_dim": 4,
                "device": torch.device("cpu"),
                "model": backbone,
                "head_layer": head,
                "finetune": staticmethod(_fake_finetune),
            },
        )()

        pipe.run_finetuning()
        assert captured["warmup_epochs"] == 0
        opt_param_ids = {
            id(p)
            for group in captured["optimizer"].param_groups
            for p in group["params"]
        }
        backbone_ids = {id(p) for p in backbone.parameters()}
        assert len(opt_param_ids - backbone_ids) == 1  # ArcFace W included

    @pytest.mark.unit
    def test_embeddings_pipeline_summary_and_provenance(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``EmbeddingsPipeline`` writes provenance and non-null summary metrics."""
        ft_dir = tmp_path / "ft"
        ft_dir.mkdir()
        rng = np.random.default_rng(333)
        np.save(ft_dir / "finetuned_embeddings.npy", rng.standard_normal((8, 4)))
        np.save(ft_dir / "labels.npy", np.repeat([0, 1], 4))
        (ft_dir / "config.json").write_text(
            json.dumps({"model_name": "resnet50"}), encoding="utf-8"
        )

        monkeypatch.setattr(
            EmbeddingsPipeline,
            "_analyze_embeddings",
            lambda self, embeddings, labels, phase: _fake_analysis(len(labels)),
        )

        out_dir = tmp_path / "out"
        pipe = EmbeddingsPipeline({"seed": 333}, experiment_name="prov_test")
        res = pipe.run_experiment_dir(ft_dir, output_dir=out_dir, mode="finetuned")
        assert res["provenance"]["package_version"] == "4.0.0"

        metrics_lines = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        summaries = [m for m in metrics_lines if m.get("event") == "summary"]
        assert len(summaries) == 1
        assert summaries[0]["summary"]["best_reduction"] == "pca"
        assert summaries[0]["summary"]["best_clustering"] == "agglomerative"

    @pytest.mark.unit
    def test_stage1_cli_stage_local_dir_flag(self) -> None:
        """Parses --stage-local-dir in Stage 1 CLI."""
        from scripts.pipeline.finetuning import build_parser

        args = build_parser().parse_args(["--stage-local-dir", "/tmp/scratch"])
        assert args.stage_local_dir == "/tmp/scratch"

    @pytest.mark.unit
    def test_hybrid_and_joint_clip_pipeline_wiring(
        self,
        synthetic_dataset_df: pd.DataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """FineTuningPipeline wires hybrid models, diff LRs, and joint CLIP phases."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda _name, weights=None: DummyVisionBackbone(feature_dim=8),
        )
        hybrid_cfg = {
            "model_type": "hybrid",
            "cnn_model_name": "tv:resnet18",
            "transformer_model_name": "tv:vit_b_32",
            "cnn_weights": "none",
            "transformer_weights": "none",
            "fusion_type": "gated",
            "fusion_dim": 16,
            "objective": "classification",
            "finetune_criterion": "CrossEntropyLoss",
            "cnn_lr": 1e-4,
            "transformer_lr": 2e-5,
            "fusion_lr": 5e-4,
            "finetune_epochs": 1,
            "warmup_epochs": 0,
            "use_scheduler": False,
            "use_early_stopping": False,
            "use_amp": False,
            "batch_size": 4,
            "views": ["front"],
            "min_images": 5,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "device": "cpu",
        }
        pipe_h = FineTuningPipeline(
            hybrid_cfg, synthetic_dataset_df, experiment_name="hyb_test"
        )
        pipe_h.create_dataset()
        pipe_h.create_model()
        assert pipe_h.results["model_info"]["fusion_type"] == "gated"
        hist_h = pipe_h.run_finetuning()
        assert len(hist_h["train_loss"]) == 1

        # Missing hybrid branch name fails cleanly.
        bad_h = FineTuningPipeline(
            {
                "model_type": "hybrid",
                "objective": "classification",
                "views": ["front"],
                "min_images": 5,
                "train_ratio": 0.5,
                "val_ratio": 0.25,
                "test_ratio": 0.25,
                "batch_size": 4,
            },
            synthetic_dataset_df,
            experiment_name="bad_h",
        )
        bad_h.create_dataset()
        with pytest.raises(FineTuningPipelineError, match="cnn_model_name"):
            bad_h.create_model()

        # Joint CLIP phase with differential LRs and auxiliary metric loss.
        monkeypatch.setattr(
            CLIPModel,
            "from_pretrained",
            staticmethod(lambda _name, use_safetensors=True: DummyCLIPBackbone(dim=8)),
        )
        monkeypatch.setattr(
            CLIPProcessor,
            "from_pretrained",
            staticmethod(lambda _name: DummyCLIPProcessor()),
        )
        clip_cfg = {
            "model_type": "multimodal",
            "model_name": "clip-vit-base-patch32",
            "objective": "CLIP",
            "multimodal_loss": "clip",
            "auxiliary_metric_criterion": {"type": "ntxent", "temperature": 0.1},
            "auxiliary_metric_weight": 0.1,
            "use_amp": False,
            "batch_size": 4,
            "views": ["front"],
            "min_images": 5,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "device": "cpu",
            "clip_finetuning_phases": {
                "phase_joint": {
                    "type": "joint",
                    "vision_lr": 1e-5,
                    "text_lr": 2e-5,
                    "projection_lr": 5e-5,
                    "temperature_lr": 1e-4,
                    "epochs": 1,
                    "warmup_steps": 0,
                    "save_best": False,
                    "num_vision_layers": 1,
                    "num_text_layers": 1,
                    "grad_accum_steps": 2,
                }
            },
        }
        pipe_c = FineTuningPipeline(
            clip_cfg, synthetic_dataset_df, experiment_name="joint_test"
        )
        pipe_c.create_dataset()
        pipe_c.create_model()
        hist_c = pipe_c.run_finetuning()
        assert "phase_joint" in hist_c
