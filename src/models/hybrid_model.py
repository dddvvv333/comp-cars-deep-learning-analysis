"""Explicit dual-branch CNN + Transformer hybrid vision architecture.

Combines a convolutional backbone (local textures and fine geometric details)
with a Vision Transformer backbone (global semantic context) through one of
three ablatable fusion heads: ``concat_proj``, ``gated``, or
``cross_attention``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional

from src.config.defaults import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OBJECTIVE,
    DEFAULT_PIN_MEMORY,
    DEFAULT_WEIGHTS,
)
from src.utils.logging import get_logger

from .backbone_factory import BackboneResult, build_vision_backbone
from .vision_model import MultiViewVisionModel

__all__ = [
    "DualBranchHybridBackbone",
    "MultiViewHybridModel",
    "create_hybrid_model",
]

logger = get_logger(__name__)

_VALID_FUSION_TYPES: frozenset[str] = frozenset(
    {"concat_proj", "gated", "cross_attention"}
)


class DualBranchHybridBackbone(nn.Module):
    """Dual-branch CNN + Transformer backbone with configurable fusion head."""

    def __init__(
        self,
        cnn_backbone: BackboneResult,
        transformer_backbone: BackboneResult,
        *,
        fusion_type: str = "concat_proj",
        fusion_dim: int = 512,
        dropout: float = 0.1,
        freeze_cnn: bool = False,
        freeze_transformer: bool = False,
    ) -> None:
        """Initialize the dual-branch hybrid backbone.

        Args:
            cnn_backbone: Loaded convolutional branch.
            transformer_backbone: Loaded Transformer branch.
            fusion_type: One of ``"concat_proj"``, ``"gated"``, or
                ``"cross_attention"``.
            fusion_dim: Output embedding dimensionality of the fusion head.
            dropout: Dropout rate inside the fusion head.
            freeze_cnn: Freeze all CNN branch parameters.
            freeze_transformer: Freeze all Transformer branch parameters.

        Raises:
            ValueError: If ``fusion_type`` is unsupported or ``fusion_dim <= 0``.
        """
        super().__init__()
        if fusion_type not in _VALID_FUSION_TYPES:
            raise ValueError(
                f"Unsupported fusion_type '{fusion_type}'. "
                f"Expected one of {sorted(_VALID_FUSION_TYPES)}."
            )
        if fusion_dim <= 0:
            raise ValueError(f"fusion_dim must be > 0, got {fusion_dim}")

        self.cnn = cnn_backbone.module
        self.transformer = transformer_backbone.module
        self.cnn_dim = cnn_backbone.embedding_dim
        self.transformer_dim = transformer_backbone.embedding_dim
        self.cnn_name = cnn_backbone.model_name
        self.transformer_name = transformer_backbone.model_name
        self.fusion_type = fusion_type
        self.fusion_dim = int(fusion_dim)
        self.embedding_dim = self.fusion_dim

        if freeze_cnn:
            for param in self.cnn.parameters():
                param.requires_grad = False
        if freeze_transformer:
            for param in self.transformer.parameters():
                param.requires_grad = False

        if fusion_type == "concat_proj":
            self.fusion: nn.Module = nn.Sequential(
                nn.LayerNorm(self.cnn_dim + self.transformer_dim),
                nn.Linear(self.cnn_dim + self.transformer_dim, self.fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.fusion_dim, self.fusion_dim),
            )
        elif fusion_type == "gated":
            self.cnn_proj = nn.Sequential(
                nn.LayerNorm(self.cnn_dim),
                nn.Linear(self.cnn_dim, self.fusion_dim),
            )
            self.transformer_proj = nn.Sequential(
                nn.LayerNorm(self.transformer_dim),
                nn.Linear(self.transformer_dim, self.fusion_dim),
            )
            self.gate_proj = nn.Sequential(
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
                nn.Sigmoid(),
            )
            self.fusion = nn.ModuleList(
                [self.cnn_proj, self.transformer_proj, self.gate_proj]
            )
        else:
            num_heads = 4 if self.fusion_dim % 4 == 0 else 1
            self.cnn_tok_proj = nn.Linear(self.cnn_dim, self.fusion_dim)
            self.transformer_tok_proj = nn.Linear(self.transformer_dim, self.fusion_dim)
            self.cnn_to_vit_attn = nn.MultiheadAttention(
                self.fusion_dim, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.vit_to_cnn_attn = nn.MultiheadAttention(
                self.fusion_dim, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.cnn_norm = nn.LayerNorm(self.fusion_dim)
            self.vit_norm = nn.LayerNorm(self.fusion_dim)
            self.out_proj = nn.Sequential(
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.fusion_dim, self.fusion_dim),
            )
            self.fusion = nn.ModuleList(
                [
                    self.cnn_tok_proj,
                    self.transformer_tok_proj,
                    self.cnn_to_vit_attn,
                    self.vit_to_cnn_attn,
                    self.cnn_norm,
                    self.vit_norm,
                    self.out_proj,
                ]
            )

    def _extract_tokens(self, branch: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Extract ``[B, N, D]`` tokens from ``branch``."""
        tokens_fn = getattr(branch, "forward_tokens", None)
        if callable(tokens_fn):
            tokens: torch.Tensor = tokens_fn(x)
            return tokens.unsqueeze(1) if tokens.ndim == 2 else tokens
        vec: torch.Tensor = branch(x)
        return vec.unsqueeze(1) if vec.ndim == 2 else vec

    def cnn_named_parameters(self) -> Iterable[tuple[str, nn.Parameter]]:
        """Yield named parameters belonging to the CNN branch."""
        return self.cnn.named_parameters()

    def transformer_named_parameters(self) -> Iterable[tuple[str, nn.Parameter]]:
        """Yield named parameters belonging to the Transformer branch."""
        return self.transformer.named_parameters()

    def fusion_named_parameters(self) -> Iterable[tuple[str, nn.Parameter]]:
        """Yield named parameters belonging to the fusion head."""
        return self.fusion.named_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run both branches and fuse into a ``[B, fusion_dim]`` embedding."""
        if self.fusion_type == "cross_attention":
            cnn_tok = self.cnn_tok_proj(self._extract_tokens(self.cnn, x))
            vit_tok = self.transformer_tok_proj(
                self._extract_tokens(self.transformer, x)
            )
            cnn_ctx, _ = self.cnn_to_vit_attn(cnn_tok, vit_tok, vit_tok)
            vit_ctx, _ = self.vit_to_cnn_attn(vit_tok, cnn_tok, cnn_tok)
            cnn_pooled = self.cnn_norm(cnn_tok + cnn_ctx).mean(dim=1)
            vit_pooled = self.vit_norm(vit_tok + vit_ctx).mean(dim=1)
            fused: torch.Tensor = self.out_proj(
                torch.cat([cnn_pooled, vit_pooled], dim=-1)
            )
            return fused

        cnn_feat = functional.normalize(self.cnn(x), p=2, dim=-1)
        vit_feat = functional.normalize(self.transformer(x), p=2, dim=-1)

        if self.fusion_type == "concat_proj":
            fused_concat: torch.Tensor = self.fusion(
                torch.cat([cnn_feat, vit_feat], dim=-1)
            )
            return fused_concat

        p_cnn = self.cnn_proj(cnn_feat)
        p_vit = self.transformer_proj(vit_feat)
        gate = self.gate_proj(torch.cat([p_cnn, p_vit], dim=-1))
        gated_out: torch.Tensor = gate * p_cnn + (1.0 - gate) * p_vit
        return gated_out


class MultiViewHybridModel(MultiViewVisionModel):
    """Multi-view wrapper for :class:`DualBranchHybridBackbone`."""

    def __init__(
        self,
        name: str,
        cnn_model_name: str,
        transformer_model_name: str,
        *,
        cnn_weights: str | None = DEFAULT_WEIGHTS,
        transformer_weights: str | None = DEFAULT_WEIGHTS,
        fusion_type: str = "concat_proj",
        fusion_dim: int = 512,
        dropout: float = 0.1,
        freeze_cnn: bool = False,
        freeze_transformer: bool = False,
        pooling: str = "cls",
        device: torch.device | None = None,
        objective: str = DEFAULT_OBJECTIVE,
        dataset_dict: dict[str, Any] | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        pin_memory: bool = DEFAULT_PIN_MEMORY,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] | None = None,
        lora_backend: str = "native",
        cnn_backbone_override: BackboneResult | None = None,
        transformer_backbone_override: BackboneResult | None = None,
    ) -> None:
        """Initialize the multi-view dual-branch hybrid model."""
        cnn_res = (
            cnn_backbone_override
            if cnn_backbone_override is not None
            else build_vision_backbone(cnn_model_name, weights=cnn_weights)
        )
        transformer_res = (
            transformer_backbone_override
            if transformer_backbone_override is not None
            else build_vision_backbone(
                transformer_model_name, weights=transformer_weights, pooling=pooling
            )
        )
        hybrid_backbone = DualBranchHybridBackbone(
            cnn_res,
            transformer_res,
            fusion_type=fusion_type,
            fusion_dim=fusion_dim,
            dropout=dropout,
            freeze_cnn=freeze_cnn,
            freeze_transformer=freeze_transformer,
        )
        override = BackboneResult(
            module=hybrid_backbone,
            embedding_dim=hybrid_backbone.embedding_dim,
            provider="hybrid",
            model_name=f"{cnn_model_name}+{transformer_model_name}",
            supports_spatial=False,
        )
        self.cnn_model_name = cnn_model_name
        self.transformer_model_name = transformer_model_name
        self.fusion_type = fusion_type
        self.fusion_dim = fusion_dim

        super().__init__(
            name=name,
            model_name=override.model_name,
            weights="hybrid",
            device=device,
            objective=objective,
            dataset_dict=dataset_dict,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            lora_backend=lora_backend,
            backbone_override=override,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return metadata including CNN, Transformer, and fusion details."""
        info = super().get_model_info()
        info.update(
            {
                "cnn_model_name": self.cnn_model_name,
                "transformer_model_name": self.transformer_model_name,
                "fusion_type": self.fusion_type,
                "fusion_dim": self.fusion_dim,
            }
        )
        return info


def create_hybrid_model(
    cnn_model_name: str,
    transformer_model_name: str,
    dataset_dict: dict[str, Any],
    device: torch.device | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    **kwargs: Any,
) -> MultiViewHybridModel:
    """Create and return a :class:`MultiViewHybridModel` instance."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = kwargs.pop(
        "name",
        f"Hybrid_{cnn_model_name}_{transformer_model_name}",
    )
    return MultiViewHybridModel(
        name=name,
        cnn_model_name=cnn_model_name,
        transformer_model_name=transformer_model_name,
        device=device,
        dataset_dict=dataset_dict,
        batch_size=batch_size,
        **kwargs,
    )
