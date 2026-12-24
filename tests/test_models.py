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
    create_vision_model,
)
from src.models.backbone_factory import tv_models
from src.models.base import setup_amp_scaler, validate_common_model_params
from src.models.clip_model import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
from src.models.metric_learning_losses import SigLIPLoss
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

        from src.models.backbone_factory import (
            BackboneFactoryError,
            _strip_torchvision_classifier,
        )

        with pytest.raises(BackboneFactoryError, match="Could not determine"):
            _strip_torchvision_classifier(HeadlessBackbone(), "headless")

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
        ],
    )
    def test_package_exports(self, symbol: str) -> None:
        """All public symbols are exported from ``src.models``."""
        assert hasattr(models_pkg, symbol)
        assert not hasattr(models_pkg, "create_miner")


class TestResumableCheckpointingAndClipScheduler:
    """Tests for v2.2.1 Spot checkpointing/resume and per-batch CLIP warmup."""

    @pytest.mark.unit
    def test_vision_save_and_resume_checkpoint(
        self,
        synthetic_dataset_dict: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Vision finetune saves ``latest_checkpoint.pth`` and resumes cleanly."""
        monkeypatch.setattr(
            tv_models,
            "get_model",
            lambda _name, weights=None: DummyVisionBackbone(feature_dim=8),
        )
        model = create_vision_model(
            model_name="resnet18",
            dataset_dict=synthetic_dataset_dict,
            device=torch.device("cpu"),
            objective="classification",
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ckpt_dir = tmp_path / "ckpts"

        history1 = model.finetune(
            criterion=criterion,
            optimizer=optimizer,
            epochs=1,
            warmup_epochs=0,
            checkpoint_dir=ckpt_dir,
            use_amp=False,
        )
        latest = ckpt_dir / "latest_checkpoint.pth"
        assert latest.exists()
        assert len(history1["train_loss"]) == 1

        history2 = model.finetune(
            criterion=criterion,
            optimizer=optimizer,
            epochs=2,
            warmup_epochs=0,
            checkpoint_dir=ckpt_dir,
            use_amp=False,
            resume_from=latest,
        )
        assert len(history2["train_loss"]) == 2

    @pytest.mark.unit
    def test_clip_warmup_steps_per_batch(
        self,
        synthetic_dataset_dict: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """CLIP warmup steps per batch and supports checkpoint save/resume."""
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
        clip_model = create_clip_model(
            model_name="clip-vit-base-patch32",
            dataset_dict=synthetic_dataset_dict,
            device=torch.device("cpu"),
        )
        optimizer = torch.optim.AdamW(clip_model.model.parameters(), lr=1e-3)
        ckpt_dir = tmp_path / "clip_ckpts"
        steps_seen: list[int] = []
        orig_step = clip_model._train_epoch

        def _wrap_train_epoch(*args: Any, **kwargs: Any) -> float:
            sched = kwargs.get("scheduler")
            before = sched.last_epoch if sched is not None else -1
            loss = orig_step(*args, **kwargs)
            after = sched.last_epoch if sched is not None else -1
            steps_seen.append(after - before)
            return loss

        monkeypatch.setattr(clip_model, "_train_epoch", _wrap_train_epoch)
        h1 = clip_model.finetune(
            optimizer=optimizer,
            epochs=1,
            warmup_steps=5,
            checkpoint_dir=ckpt_dir,
            use_amp=False,
        )
        assert steps_seen == [len(clip_model.train_loader)]
        latest = ckpt_dir / "latest_checkpoint.pth"
        assert latest.exists()
        assert len(h1["train_loss"]) == 1

        h2 = clip_model.finetune(
            optimizer=optimizer,
            epochs=2,
            warmup_steps=5,
            checkpoint_dir=ckpt_dir,
            use_amp=False,
            resume_from=latest,
        )
        assert len(h2["train_loss"]) == 2

    @pytest.mark.unit
    def test_resolve_amp_dtype_and_setup_scaler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``resolve_amp_dtype`` and ``setup_amp_scaler`` handle fp16/bf16/auto."""
        from src.models.base import resolve_amp_dtype

        cpu = torch.device("cpu")
        assert resolve_amp_dtype(cpu, "float16") == torch.float16
        assert resolve_amp_dtype(cpu, "bfloat16") == torch.bfloat16
        assert resolve_amp_dtype(cpu, "auto") == torch.float16
        with pytest.raises(ValueError, match="Unsupported amp_dtype"):
            resolve_amp_dtype(cpu, "fp8")

        cuda = torch.device("cuda")
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        assert resolve_amp_dtype(cuda, "auto") == torch.bfloat16
        enabled_bf16, scaler_bf16 = setup_amp_scaler(cuda, True, amp_dtype="bfloat16")
        assert enabled_bf16 is True
        assert scaler_bf16 is None

        monkeypatch.setattr(torch.amp, "GradScaler", lambda *_a, **_kw: "fake_scaler")
        enabled_fp16, scaler_fp16 = setup_amp_scaler(cuda, True, amp_dtype="float16")
        assert enabled_fp16 is True
        assert scaler_fp16 == "fake_scaler"


class TestSigLIPAndJointMultimodal:
    """Tests for v4.0 SigLIP loss, joint training, differential LRs, and modes."""

    @pytest.mark.unit
    def test_siglip_loss_standard_and_multi_positive(self) -> None:
        """SigLIPLoss handles single-positive diagonal and multi-positive labels."""
        logits = torch.randn(4, 4, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])

        loss_std = SigLIPLoss(multi_positive=False)(logits, labels=labels)
        loss_mp = SigLIPLoss(multi_positive=True)(logits, labels=labels)
        assert loss_std.ndim == 0 and torch.isfinite(loss_std)
        assert loss_mp.ndim == 0 and torch.isfinite(loss_mp)
        assert not torch.isclose(loss_std, loss_mp)
        loss_mp.backward()
        assert logits.grad is not None

        factory_loss = create_metric_learning_loss("siglip", multi_positive=True)
        assert isinstance(factory_loss, SigLIPLoss)
        assert factory_loss.multi_positive is True

    @pytest.mark.unit
    def test_joint_unfreeze_differential_lrs_and_embedding_modes(
        self,
        synthetic_dataset_dict: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Supports SigLIP loading, joint unfreeze, diff LRs, and embedding modes."""

        class _DummySigLIP(DummyCLIPBackbone):
            def __init__(self, dim: int = 8) -> None:
                super().__init__(dim=dim)
                self.logit_scale = nn.Parameter(torch.tensor(0.5))
                self.logit_bias = nn.Parameter(torch.tensor(-1.0))

        monkeypatch.setattr(
            AutoModel,
            "from_pretrained",
            staticmethod(lambda _name, use_safetensors=True: _DummySigLIP(dim=8)),
        )
        monkeypatch.setattr(
            AutoProcessor,
            "from_pretrained",
            staticmethod(lambda _name: DummyCLIPProcessor()),
        )
        model = create_clip_model(
            model_name="siglip-base-patch16-224",
            dataset_dict=synthetic_dataset_dict,
            device=torch.device("cpu"),
            multi_positive=True,
            embedding_mode="image_only",
        )
        assert model.family == "siglip"
        assert model.loss_type == "siglip"
        assert isinstance(model.contrastive_criterion, SigLIPLoss)

        # Joint unfreeze keeps both branches and learnable temperature/bias trainable.
        model.unfreeze_joint(num_vision_layers=1, num_text_layers=1)
        assert model.model.logit_scale.requires_grad is True
        assert model.model.logit_bias.requires_grad is True
        groups = model.get_parameter_groups(
            vision_lr=1e-5,
            text_lr=2e-5,
            projection_lr=5e-5,
            temperature_lr=1e-4,
            weight_decay=0.01,
        )
        lrs = {g["lr"] for g in groups}
        assert 1e-4 in lrs

        # Train with gradient accumulation + auxiliary metric loss + epoch callback.
        seen_epochs: list[int] = []
        aux_loss = create_metric_learning_loss("ntxent", temperature=0.1)
        opt = torch.optim.AdamW(groups)
        history = model.finetune(
            optimizer=opt,
            epochs=1,
            warmup_steps=1,
            use_amp=False,
            save_best=False,
            save_latest=False,
            grad_accum_steps=2,
            auxiliary_metric_criterion=aux_loss,
            auxiliary_metric_weight=0.2,
            epoch_callback=lambda ep, _m: seen_epochs.append(ep),
        )
        assert len(history["train_loss"]) == 1
        assert seen_epochs == [0]

        # Test all embedding extraction modes.
        for mode, expected_dim in (
            ("joint", 16),
            ("image_only", 8),
            ("text_only", 8),
            ("mean", 8),
        ):
            model.embedding_mode = mode
            emb = model.extract_val_embeddings()
            assert emb.shape[1] == expected_dim

        # Joint phase via finetune_phase works and invalid phase fails.
        hist_joint = model.finetune_phase(
            phase="joint",
            optimizer=opt,
            epochs=1,
            warmup_steps=0,
            use_amp=False,
            save_best=False,
            num_vision_layers=1,
            num_text_layers=1,
            grad_accum_steps=2,
        )
        assert len(hist_joint["train_loss"]) == 1
        with pytest.raises(ValueError, match="Unsupported phase"):
            model.finetune_phase(phase="bad", optimizer=opt)
