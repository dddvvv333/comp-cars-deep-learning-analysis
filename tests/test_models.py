"""Offline unit tests for ``src.models``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import src.models as models_pkg
from src.config.defaults import DEFAULT_ARCFACE_SCALE, DEFAULT_CONTRASTIVE_MARGIN
from src.models import (
    ArcFaceLossWrapper,
    CLIPLoss,
    CLIPModelError,
    ContrastiveLossWrapper,
    MultiSimilarityLossWrapper,
    MultiViewVisionModel,
    NTXentLossWrapper,
    TripletLossWrapper,
    VisionModelError,
    create_clip_model,
    create_metric_learning_loss,
    create_miner,
    create_vision_model,
)
from src.models.base import setup_amp_scaler, validate_common_model_params
from src.models.clip_model import CLIPModel, CLIPProcessor
from src.models.vision_model import models as tv_models
from tests.conftest import DummyCLIPBackbone, DummyCLIPProcessor, DummyVisionBackbone


def _random_embeddings(batch: int = 12, dim: int = 16) -> torch.Tensor:
    """Return L2-normalized random embeddings."""
    return torch.nn.functional.normalize(torch.randn(batch, dim), p=2, dim=1)


def _random_labels(batch: int = 12, num_classes: int = 3) -> torch.Tensor:
    """Return integer labels tensor."""
    return torch.randint(0, num_classes, (batch,))


class TestBaseHelpers:
    """Verify shared model validation and AMP helpers."""

    @pytest.mark.unit
    def test_validate_common_model_params_errors(
        self,
        synthetic_dataset_dict: dict[str, Any],
    ) -> None:
        """Validation rejects invalid names, devices, batch sizes, and loaders."""
        with pytest.raises(ValueError, match="name"):
            validate_common_model_params(
                "", torch.device("cpu"), synthetic_dataset_dict, 4
            )
        with pytest.raises(ValueError, match="device"):
            validate_common_model_params("m", None, synthetic_dataset_dict, 4)
        with pytest.raises(ValueError, match="device"):
            validate_common_model_params("m", "cpu", synthetic_dataset_dict, 4)
        with pytest.raises(ValueError, match="batch_size"):
            validate_common_model_params(
                "m", torch.device("cpu"), synthetic_dataset_dict, 0
            )
        with pytest.raises(ValueError, match="dataset_dict"):
            validate_common_model_params("m", torch.device("cpu"), None, 4)
        with pytest.raises(ValueError, match="train_loader"):
            validate_common_model_params("m", torch.device("cpu"), {}, 4)
        bad_dict = dict(synthetic_dataset_dict, val_loader="not_a_loader")
        with pytest.raises(ValueError, match="DataLoader"):
            validate_common_model_params("m", torch.device("cpu"), bad_dict, 4)

    @pytest.mark.unit
    def test_setup_amp_scaler_cpu(self) -> None:
        """AMP is disabled on CPU with a warning."""
        enabled, scaler = setup_amp_scaler(torch.device("cpu"), use_amp=True)
        assert enabled is False
        assert scaler is None
        enabled2, scaler2 = setup_amp_scaler(torch.device("cpu"), use_amp=False)
        assert enabled2 is False
        assert scaler2 is None


class TestMetricLearningLosses:
    """Verify loss wrappers and factories."""

    @pytest.mark.unit
    @pytest.mark.parametrize("distance", ["euclidean", "cosine", "dot"])
    @pytest.mark.parametrize("reducer", ["mean", "sum", "other"])
    def test_triplet_loss(self, distance: str, reducer: str) -> None:
        """Triplet loss supports all distances and reducers."""
        loss_fn = TripletLossWrapper(margin=0.2, distance=distance, reducer=reducer)
        value = loss_fn(_random_embeddings(), _random_labels())
        assert value.ndim == 0

    @pytest.mark.unit
    def test_triplet_invalid_distance_raises(self) -> None:
        """Unsupported triplet distance raises ``ValueError``."""
        with pytest.raises(ValueError, match="Unsupported distance"):
            TripletLossWrapper(distance="manhattan")

    @pytest.mark.unit
    def test_contrastive_loss(self) -> None:
        """Contrastive loss runs forward and validates distance."""
        loss_fn = ContrastiveLossWrapper()
        assert loss_fn.neg_margin == pytest.approx(DEFAULT_CONTRASTIVE_MARGIN)
        assert loss_fn(_random_embeddings(), _random_labels()).ndim == 0
        with pytest.raises(ValueError, match="Unsupported distance"):
            ContrastiveLossWrapper(distance="dot")

    @pytest.mark.unit
    def test_arcface_loss(self) -> None:
        """ArcFace loss converts radian margins and computes logits."""
        loss_fn = ArcFaceLossWrapper(num_classes=3, embedding_dim=16, margin=0.3)
        assert loss_fn.scale == pytest.approx(DEFAULT_ARCFACE_SCALE)
        assert loss_fn.margin == pytest.approx(math.degrees(0.3))
        emb = _random_embeddings()
        assert loss_fn(emb, _random_labels()).ndim == 0
        assert loss_fn.get_logits(emb).shape == (12, 3)

    @pytest.mark.unit
    def test_ntxent_multisimilarity_and_clip_losses(self) -> None:
        """NT-Xent, MultiSimilarity, and CLIP losses return scalar tensors."""
        emb, lbl = _random_embeddings(), _random_labels()
        assert NTXentLossWrapper()(emb, lbl).ndim == 0
        assert MultiSimilarityLossWrapper()(emb, lbl).ndim == 0
        logits = torch.eye(4) * 20.0
        assert CLIPLoss()(logits, logits.T).item() < 0.1

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "loss_type",
        [
            "triplet",
            "contrastive",
            "ntxent",
            "multisimilarity",
            "multi_similarity",
            "clip",
        ],
    )
    def test_create_metric_learning_loss(self, loss_type: str) -> None:
        """Loss factory returns ``nn.Module`` instances."""
        assert isinstance(create_metric_learning_loss(loss_type), nn.Module)

    @pytest.mark.unit
    def test_create_metric_learning_loss_arcface_and_errors(self) -> None:
        """ArcFace requires class and embedding dims; invalid names raise."""
        assert isinstance(
            create_metric_learning_loss("arcface", num_classes=4, embedding_dim=8),
            ArcFaceLossWrapper,
        )
        with pytest.raises(ValueError, match="num_classes"):
            create_metric_learning_loss("arcface", embedding_dim=8)
        with pytest.raises(ValueError, match="Unsupported loss type"):
            create_metric_learning_loss("unknown")

    @pytest.mark.unit
    def test_create_miner_variants(self) -> None:
        """Miner factory handles all supported modes and unknown fallback."""
        assert create_miner("all") is None
        assert create_miner("hard") is not None
        assert create_miner("semihard") is not None
        assert create_miner("distance") is not None
        assert create_miner("multisimilarity") is not None
        assert create_miner("unknown") is None


class TestMultiViewVisionModel:
    """Verify ``MultiViewVisionModel`` using lightweight mocked backbones."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("model_name", "head_attr"),
        [
            ("resnet18", "fc"),
            ("densenet121", "classifier"),
            ("swin_t", "head"),
        ],
    )
    def test_backbone_variants_and_dimension_extraction(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
        model_name: str,
        head_attr: str,
    ) -> None:
        """Model initializes across backbone head attribute conventions."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda name, weights: DummyVisionBackbone(
                feature_dim=8, head_attr=head_attr
            ),
        )
        model = create_vision_model(
            model_name=model_name,
            dataset_dict=synthetic_dataset_dict,
            device=torch.device("cpu"),
            objective="metric_learning",
        )
        assert model.embedding_dim == 8
        assert "MultiViewVisionModel" in str(model)
        assert "MultiViewVisionModel" in repr(model)

    @pytest.mark.unit
    def test_sequential_head_and_unknown_backbone_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
    ) -> None:
        """Generic Sequential head is supported; unknown heads raise."""

        class SeqBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = nn.Sequential(nn.Linear(6, 4))

        monkeypatch.setattr(tv_models, "get_model", lambda n, weights: SeqBackbone())
        model = create_vision_model(
            "custom_net", synthetic_dataset_dict, device=torch.device("cpu")
        )
        assert model.embedding_dim == 6

        class HeadlessBackbone(nn.Module):
            pass

        monkeypatch.setattr(
            tv_models, "get_model", lambda n, weights: HeadlessBackbone()
        )
        with pytest.raises(VisionModelError, match="embedding dimension"):
            create_vision_model(
                "headless", synthetic_dataset_dict, device=torch.device("cpu")
            )

        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        model_ok = create_vision_model(
            "resnet18", synthetic_dataset_dict, device=torch.device("cpu")
        )
        model_ok.model = HeadlessBackbone()
        with pytest.raises(VisionModelError, match="Could not replace"):
            model_ok._replace_final_layer()

    @pytest.mark.unit
    def test_validation_and_init_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
    ) -> None:
        """Invalid model names, objectives, and loader errors raise cleanly."""
        with pytest.raises(ValueError, match="model_name"):
            MultiViewVisionModel(
                name="x",
                model_name="",
                device=torch.device("cpu"),
                dataset_dict=synthetic_dataset_dict,
            )

        def fail_loader(name: str, weights: str) -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(tv_models, "get_model", fail_loader)
        with pytest.raises(VisionModelError, match="Failed to initialize"):
            create_vision_model(
                "resnet18", synthetic_dataset_dict, device=torch.device("cpu")
            )

        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        with pytest.raises(ValueError, match="objective"):
            create_vision_model(
                "resnet18",
                synthetic_dataset_dict,
                device=torch.device("cpu"),
                objective="invalid",
            )

    @pytest.mark.unit
    def test_classification_finetune_evaluate_and_checkpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        """Classification mode supports finetune, evaluate, save, and load."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        model = create_vision_model(
            "resnet18",
            synthetic_dataset_dict,
            device=torch.device("cpu"),
            objective="classification",
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history = model.finetune(
            criterion=nn.CrossEntropyLoss(),
            optimizer=optimizer,
            epochs=2,
            warmup_epochs=1,
            early_stopping={"patience": 1, "restore_best_weights": True},
            save_best=True,
            checkpoint_dir=tmp_path / "ckpts",
            use_amp=True,
            gradient_clip_value=1.0,
        )
        assert len(history["train_loss"]) >= 1

        metrics = model.evaluate()
        assert metrics["method"] == "classification"
        assert "accuracy" in metrics

        val_emb = model.extract_val_embeddings(apply_scaling=True)
        test_emb = model.extract_test_embeddings(apply_scaling=False)
        assert val_emb.shape == (8, 8)
        assert test_emb.shape == (4, 8)

        save_dir = tmp_path / "saved"
        model.save_model(save_dir, epoch=1)
        meta = model.load_model(save_dir)
        assert meta["epoch"] == 1
        model._save_checkpoint(tmp_path / "ckpts", epoch=0, accuracy=0.5)

        val_emb_no_pbar = model.extract_embeddings(
            model.val_loader, apply_scaling=False, show_progress=False
        )
        assert val_emb_no_pbar.shape == (8, 8)
        assert model.get_model_info()["embedding_dim"] == 8

        class BrokenLoader:
            def __iter__(self) -> Any:
                raise RuntimeError("broken")

        with pytest.raises(VisionModelError, match="Failed to extract"):
            model.extract_embeddings(BrokenLoader())

        with pytest.raises(VisionModelError, match="No checkpoint"):
            model.load_model(tmp_path / "missing")

    @pytest.mark.unit
    def test_metric_learning_finetune_and_evaluate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
    ) -> None:
        """Metric-learning mode supports finetune and cosine/euclidean evaluation."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda n, weights: DummyVisionBackbone(feature_dim=8),
        )
        model = create_vision_model(
            "resnet18",
            synthetic_dataset_dict,
            device=torch.device("cpu"),
            objective="metric_learning",
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history = model.finetune(
            criterion=ContrastiveLossWrapper(),
            optimizer=optimizer,
            epochs=1,
            warmup_epochs=0,
            use_amp=False,
        )
        assert len(history["val_loss"]) == 1

        cosine_eval = model.evaluate(distance_metric="cosine", k_values=(1, 3, 5))
        euclid_eval = model.evaluate(distance_metric="euclidean", k_values=(1, 3))
        assert cosine_eval["method"] == "metric_learning_inference"
        assert euclid_eval["distance_metric"] == "euclidean"

        with pytest.raises(ValueError, match="Unsupported distance"):
            model.evaluate(distance_metric="chebyshev")


class TestMultiViewCLIPModel:
    """Verify ``MultiViewCLIPModel`` using lightweight mocked CLIP components."""

    @pytest.mark.unit
    def test_clip_init_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
    ) -> None:
        """Invalid model key or load failure raises expected errors."""
        with pytest.raises(ValueError, match="model_name"):
            create_clip_model("invalid-clip", synthetic_dataset_dict)

        def fail_pretrained(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("offline")

        monkeypatch.setattr(CLIPModel, "from_pretrained", fail_pretrained)
        with pytest.raises(CLIPModelError, match="Failed to initialize"):
            create_clip_model("clip-vit-base-patch32", synthetic_dataset_dict)

    @pytest.mark.unit
    def test_clip_embeddings_freezing_finetune_eval_and_checkpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        synthetic_dataset_dict: dict[str, Any],
        dummy_clip_components: tuple[DummyCLIPBackbone, DummyCLIPProcessor],
        tmp_path: Path,
    ) -> None:
        """Exercise full CLIP lifecycle without downloading HuggingFace weights."""
        backbone, processor = dummy_clip_components
        monkeypatch.setattr(
            CLIPModel, "from_pretrained", lambda *args, **kwargs: backbone
        )
        monkeypatch.setattr(
            CLIPProcessor, "from_pretrained", lambda *args, **kwargs: processor
        )

        model = create_clip_model(
            "clip-vit-base-patch32",
            synthetic_dataset_dict,
            device=torch.device("cpu"),
        )
        assert "MultiViewCLIPModel" in str(model)
        assert "MultiViewCLIPModel" in repr(model)

        assert model.extract_val_embeddings().shape == (8, 16)
        assert model.extract_test_embeddings().shape == (4, 16)

        model.unfreeze_text_encoder(num_layers=-1)
        assert model.get_trainable_params_count()["trainable"] > 0
        model.unfreeze_text_encoder(num_layers=1)
        model.unfreeze_vision_final_layers(num_layers=-1)
        model.unfreeze_vision_final_layers(num_layers=1)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history = model.finetune_phase(
            phase="text",
            optimizer=optimizer,
            epochs=2,
            warmup_steps=1,
            early_stopping={"patience": 1, "restore_best_weights": True},
            save_best=True,
            checkpoint_dir=tmp_path / "clip_ckpts",
            use_amp=True,
        )
        assert len(history["train_loss"]) >= 1

        model.finetune_phase("vision", optimizer, epochs=1, warmup_steps=0)
        with pytest.raises(ValueError, match="Unsupported phase"):
            model.finetune_phase("invalid", optimizer)

        metrics = model.evaluate()
        assert "recall@1" in metrics

        ckpt_path = tmp_path / "clip.pth"
        model.save_model(ckpt_path, epoch=2)
        loaded = model.load_model(ckpt_path)
        assert loaded["epoch"] == 2

        with pytest.raises(FileNotFoundError):
            model.load_model(tmp_path / "missing.pth")

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "symbol",
        [
            "MultiViewVisionModel",
            "MultiViewCLIPModel",
            "TripletLossWrapper",
            "ContrastiveLossWrapper",
            "ArcFaceLossWrapper",
            "NTXentLossWrapper",
            "MultiSimilarityLossWrapper",
            "CLIPLoss",
            "VisionModelError",
            "CLIPModelError",
            "create_vision_model",
            "create_clip_model",
            "create_metric_learning_loss",
            "create_miner",
        ],
    )
    def test_package_exports(self, symbol: str) -> None:
        """All public symbols are exported from ``src.models``."""
        assert hasattr(models_pkg, symbol)
