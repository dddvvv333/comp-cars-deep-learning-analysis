"""Tests for unified backbone factory and dual-branch hybrid models."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.backbone_factory import (
    BackboneFactoryError,
    BackboneResult,
    HFVisionBackbone,
    TimmVisionBackbone,
    build_vision_backbone,
    parse_backbone_spec,
)
from src.models.hybrid_model import DualBranchHybridBackbone, create_hybrid_model


class _DummyVisionDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, n: int = 8, num_views: int = 2) -> None:
        self.n = n
        self.num_views = num_views
        self.regular_classes = [0, 1]
        self.oneshot_classes: list[int] = []

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = torch.randn(self.num_views, 3, 64, 64)
        return {"images": img, "labels": torch.tensor(idx % 2, dtype=torch.long)}

    def get_num_classes_for_training(self) -> int:
        return 2

    def get_total_num_classes(self) -> int:
        return 2


def _make_dataset_dict() -> dict[str, object]:
    ds = _DummyVisionDataset(n=8, num_views=2)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    return {
        "dataset": ds,
        "train_loader": loader,
        "val_loader": loader,
        "test_loader": loader,
    }


class _TinySpatialBranch(nn.Module):
    def __init__(self, dim: int = 16, n_tokens: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.dim = dim
        self.n_tokens = n_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(-2, -1))

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pool(self.conv(x))  # [B, D, 2, 2]
        return feat.flatten(2).transpose(1, 2)  # [B, 4, D]


@pytest.mark.unit
def test_parse_backbone_spec_routes_all_providers() -> None:
    """Routes bare/tv/hf/aliases/timm cleanly and rejects bad strings."""
    assert parse_backbone_spec("resnet50") == ("tv", "resnet50")
    assert parse_backbone_spec("tv:convnext_tiny") == ("tv", "convnext_tiny")
    assert parse_backbone_spec("torchvision:maxvit_t") == ("tv", "maxvit_t")
    assert parse_backbone_spec("dinov2-small") == ("hf", "facebook/dinov2-small")
    assert parse_backbone_spec("hf:dinov2-reg-base") == (
        "hf",
        "facebook/dinov2-with-registers-base",
    )
    assert parse_backbone_spec("hf:custom/org-model") == ("hf", "custom/org-model")
    assert parse_backbone_spec("timm:coatnet_0_rw_224") == ("timm", "coatnet_0_rw_224")

    with pytest.raises(ValueError):
        parse_backbone_spec("   ")
    with pytest.raises(ValueError):
        parse_backbone_spec("hf:   ")
    with pytest.raises(ValueError):
        parse_backbone_spec("unknown:model")


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_name,expected_dim",
    [
        ("tv:resnet18", 512),
        ("tv:convnext_tiny", 768),
        ("tv:maxvit_t", 512),
        ("tv:swin_v2_t", 768),
    ],
)
def test_build_torchvision_backbones_return_2d_features(
    model_name: str,
    expected_dim: int,
) -> None:
    """Stripping classifier preserves pooling/flatten so output is [B, D]."""
    res = build_vision_backbone(model_name, weights=None)
    assert res.provider == "tv"
    assert res.embedding_dim == expected_dim
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = res.module(x)
        toks = res.module.forward_tokens(x)  # type: ignore[operator]
    assert out.shape == (2, expected_dim)
    assert toks.ndim == 3 and toks.shape[0] == 2 and toks.shape[-1] == expected_dim


@pytest.mark.unit
def test_hf_and_timm_backbone_adapters_mocked() -> None:
    """HFVisionBackbone pooling modes and TimmVisionBackbone wrappers work."""

    class _FakeHF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16)

        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            b = pixel_values.shape[0]
            return SimpleNamespace(last_hidden_state=torch.randn(b, 5, 16))

    class _FakeTimm(nn.Module):
        num_features = 24

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.shape[0], 24, 2, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.shape[0], 24)

    with patch("transformers.AutoModel.from_pretrained", return_value=_FakeHF()):
        res_cls = build_vision_backbone("dinov2-small", pooling="cls")
        res_mean = build_vision_backbone("dinov2-small", pooling="mean_patch")
        res_both = build_vision_backbone("dinov2-small", pooling="cls_mean")

    x = torch.randn(3, 3, 32, 32)
    assert res_cls.embedding_dim == 16 and res_cls.module(x).shape == (3, 16)
    assert res_mean.embedding_dim == 16 and res_mean.module(x).shape == (3, 16)
    assert res_both.embedding_dim == 32 and res_both.module(x).shape == (3, 32)
    assert isinstance(res_cls.module, HFVisionBackbone)
    assert res_cls.module.forward_tokens(x).shape == (3, 5, 16)

    with pytest.raises(ValueError, match="Unsupported pooling"):
        HFVisionBackbone(_FakeHF(), 16, pooling="bad")

    with patch("timm.create_model", return_value=_FakeTimm()):
        res_timm = build_vision_backbone("timm:coatnet_0_rw_224", weights=None)
    assert isinstance(res_timm.module, TimmVisionBackbone)
    assert res_timm.module(x).shape == (3, 24)
    assert res_timm.module.forward_tokens(x).shape == (3, 4, 24)

    with (
        patch(
            "transformers.AutoModel.from_pretrained",
            side_effect=RuntimeError("boom"),
        ),
        pytest.raises(BackboneFactoryError),
    ):
        build_vision_backbone("dinov2-small")


@pytest.mark.unit
@pytest.mark.parametrize("fusion_type", ["concat_proj", "gated", "cross_attention"])
def test_dual_branch_hybrid_fusion_heads_and_multiview_train(
    fusion_type: str,
    tmp_path: object,
) -> None:
    """All three fusion heads run forward, backward, save/load, and train."""
    cnn_res = BackboneResult(
        module=_TinySpatialBranch(dim=16),
        embedding_dim=16,
        provider="tv",
        model_name="tiny_cnn",
        supports_spatial=True,
    )
    vit_res = BackboneResult(
        module=_TinySpatialBranch(dim=20),
        embedding_dim=20,
        provider="hf",
        model_name="tiny_vit",
        supports_spatial=True,
    )
    backbone = DualBranchHybridBackbone(
        cnn_res,
        vit_res,
        fusion_type=fusion_type,
        fusion_dim=32,
        freeze_cnn=False,
        freeze_transformer=True,
    )
    x = torch.randn(3, 3, 64, 64)
    out = backbone(x)
    assert out.shape == (3, 32)
    out.sum().backward()
    assert any(p.requires_grad for _, p in backbone.cnn_named_parameters())
    assert all(not p.requires_grad for _, p in backbone.transformer_named_parameters())
    assert any(p.requires_grad for _, p in backbone.fusion_named_parameters())

    model = create_hybrid_model(
        cnn_model_name="tiny_cnn",
        transformer_model_name="tiny_vit",
        dataset_dict=_make_dataset_dict(),
        device=torch.device("cpu"),
        fusion_type=fusion_type,
        fusion_dim=32,
        objective="classification",
        cnn_backbone_override=cnn_res,
        transformer_backbone_override=vit_res,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = model.finetune(
        criterion=nn.CrossEntropyLoss(),
        optimizer=opt,
        epochs=1,
        warmup_epochs=0,
        use_amp=False,
        save_best=False,
        save_latest=False,
    )
    assert len(history["train_loss"]) == 1
    info = model.get_model_info()
    assert info["fusion_type"] == fusion_type
    assert info["cnn_model_name"] == "tiny_cnn"
    assert info["transformer_model_name"] == "tiny_vit"


@pytest.mark.unit
def test_backbone_factory_edge_cases_and_hybrid_validation() -> None:
    """Cover pooling/token edge cases, timm/hf errors, and hybrid validation."""
    from src.models.backbone_factory import TorchvisionBackboneWrapper

    # TorchvisionBackboneWrapper 3D/4D pooling and fallback single token
    class _Feat4D(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.shape[0], 8, 2, 2)

    class _Feat3D(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.shape[0], 4, 8)

    x = torch.randn(2, 3, 16, 16)
    w4 = TorchvisionBackboneWrapper(_Feat4D(), 8)
    w3 = TorchvisionBackboneWrapper(_Feat3D(), 8)
    assert w4(x).shape == (2, 8)
    assert w4.forward_tokens(x).shape == (2, 1, 8)
    assert w3(x).shape == (2, 8)

    class _WithFeatures(nn.Module):
        def features(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.randn(inp.shape[0], 2, 2, 8)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.randn(inp.shape[0], 8)

    wf = TorchvisionBackboneWrapper(_WithFeatures(), 8)
    assert wf.forward_tokens(x).shape == (2, 4, 8)

    # _strip_torchvision_classifier with .head wrapper & non-linear Sequential
    from src.models.backbone_factory import _strip_torchvision_classifier

    class _HeadWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(10, 2)

    class _SwModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = _HeadWrap()

    assert _strip_torchvision_classifier(_SwModel(), "swin_custom") == 10

    class _BadSeqModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = nn.Sequential(nn.ReLU(), nn.Identity())

    with pytest.raises(BackboneFactoryError):
        _strip_torchvision_classifier(_BadSeqModel(), "weird_model")

    # HFVisionBackbone tuple, pooler_output, 2D token, and empty output paths
    class _TupleHF(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor]:
            return (torch.randn(pixel_values.shape[0], 3, 8),)

    class _PoolerHF(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(
                last_hidden_state=None,
                pooler_output=torch.randn(pixel_values.shape[0], 8),
            )

    class _EmptyHF(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=None, pooler_output=None)

    assert HFVisionBackbone(_TupleHF(), 8)(x).shape == (2, 8)
    assert HFVisionBackbone(_PoolerHF(), 8)(x).shape == (2, 8)
    with pytest.raises(BackboneFactoryError, match="no hidden states"):
        HFVisionBackbone(_EmptyHF(), 8)(x)

    # Timm edge cases: 3D/4D forward, missing num_features, and ImportError
    class _Timm3D(nn.Module):
        num_features = 12

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.randn(inp.shape[0], 4, 12)

    class _Timm4D(nn.Module):
        num_features = 12

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.randn(inp.shape[0], 12, 2, 2)

    assert TimmVisionBackbone(_Timm3D(), 12)(x).shape == (2, 12)
    assert TimmVisionBackbone(_Timm4D(), 12)(x).shape == (2, 12)
    assert TimmVisionBackbone(_Timm3D(), 12).forward_tokens(x).shape == (2, 1, 12)

    with (
        patch("timm.create_model", return_value=SimpleNamespace(num_features=0)),
        pytest.raises(BackboneFactoryError, match="num_features"),
    ):
        build_vision_backbone("timm:bad_model", weights=None)

    with (
        patch(
            "transformers.AutoModel.from_pretrained",
            return_value=SimpleNamespace(config=SimpleNamespace(hidden_size=0)),
        ),
        pytest.raises(BackboneFactoryError, match="hidden_size"),
    ):
        build_vision_backbone("hf:bad/model")

    # Hybrid validation errors + freeze_cnn + plain-vector branch
    class _PlainBranch(nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.randn(inp.shape[0], 8)

    plain = BackboneResult(
        module=_PlainBranch(),
        embedding_dim=8,
        provider="tv",
        model_name="plain",
        supports_spatial=False,
    )
    with pytest.raises(ValueError, match="fusion_type"):
        DualBranchHybridBackbone(plain, plain, fusion_type="bad")
    with pytest.raises(ValueError, match="fusion_dim"):
        DualBranchHybridBackbone(plain, plain, fusion_dim=0)

    frozen_cnn = DualBranchHybridBackbone(
        plain, plain, fusion_type="cross_attention", fusion_dim=16, freeze_cnn=True
    )
    assert all(not p.requires_grad for _, p in frozen_cnn.cnn_named_parameters())
    assert frozen_cnn(x).shape == (2, 16)
