"""Vehicle Re-Identification pooling heads and composite loss functions.

Implements:
- :class:`GeM2d`: Generalized Mean Pooling with learnable exponent ``p``.
- :class:`PartStripePool`: Horizontal part-stripe pooling + projection.
- :class:`BNNeckHead`: Bag-of-Tricks BatchNorm neck separating unconstrained
  metric-learning features from hypersphere ID classification logits.
- :class:`CenterLoss`: Learnable per-class feature center penalty.
- :class:`CompositeReIDLoss`: Weighted combination of label-smoothed CE,
  metric-learning loss, and optional center loss.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .metric_learning_losses import create_metric_learning_loss

__all__ = [
    "BNNeckHead",
    "CenterLoss",
    "CompositeReIDLoss",
    "GeM2d",
    "PartStripePool",
]


class GeM2d(nn.Module):
    """Generalized Mean (GeM) Pooling over 4-D feature maps or 3-D token seqs."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        """Initialize GeM pooling.

        Args:
            p: Initial learnable pooling exponent.
            eps: Numerical stability clamp minimum.
        """
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool spatial maps ``[B, C, H, W]`` or tokens ``[B, N, D]`` to 2-D."""
        if x.ndim == 2:
            return x
        p_eff = self.p.clamp(min=1.0)
        if x.ndim == 4:
            pooled = x.clamp(min=self.eps).pow(p_eff).mean(dim=(-2, -1))
            out: torch.Tensor = pooled.pow(1.0 / p_eff)
            return out
        if x.ndim == 3:
            pooled = x.clamp(min=self.eps).pow(p_eff).mean(dim=1)
            out = pooled.pow(1.0 / p_eff)
            return out
        raise ValueError(
            f"GeM2d expects a 2-D, 3-D, or 4-D tensor, got shape {tuple(x.shape)}."
        )


class PartStripePool(nn.Module):
    """Horizontal part-stripe GeM pooling with linear projection + LayerNorm."""

    def __init__(
        self,
        num_stripes: int,
        embedding_dim: int,
        out_dim: int | None = None,
        gem_p: float = 3.0,
    ) -> None:
        """Initialize horizontal stripe pooling.

        Args:
            num_stripes: Number of horizontal stripes/segments.
            embedding_dim: Channel/token feature dimension ``D``.
            out_dim: Output dimension (defaults to ``embedding_dim``).
            gem_p: Initial GeM exponent per stripe.

        Raises:
            ValueError: If ``num_stripes < 1`` or ``embedding_dim <= 0``.
        """
        super().__init__()
        if num_stripes < 1:
            raise ValueError("num_stripes must be >= 1.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0.")
        self.num_stripes = int(num_stripes)
        self.embedding_dim = int(embedding_dim)
        self.out_dim = int(out_dim) if out_dim is not None else int(embedding_dim)
        self.gem = GeM2d(p=gem_p)
        self.proj = nn.Linear(self.num_stripes * self.embedding_dim, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool input tensor into ``[B, out_dim]``."""
        if x.ndim == 2:
            if x.shape[-1] == self.out_dim:
                return x
            repeated = x.repeat(1, self.num_stripes)
            out: torch.Tensor = self.norm(self.proj(repeated))
            return out
        if x.ndim == 4:
            chunks = torch.chunk(x, self.num_stripes, dim=2)
            pooled = [self.gem(chunk) for chunk in chunks]
            # Pad if H < num_stripes
            while len(pooled) < self.num_stripes:
                pooled.append(self.gem(x))
            concat = torch.cat(pooled[: self.num_stripes], dim=1)
            out = self.norm(self.proj(concat))
            return out
        if x.ndim == 3:
            chunks = torch.chunk(x, self.num_stripes, dim=1)
            pooled = [self.gem(chunk) for chunk in chunks]
            while len(pooled) < self.num_stripes:
                pooled.append(self.gem(x))
            concat = torch.cat(pooled[: self.num_stripes], dim=1)
            out = self.norm(self.proj(concat))
            return out
        raise ValueError(
            f"PartStripePool expects 2-D, 3-D, or 4-D tensor, got {tuple(x.shape)}."
        )


class BNNeckHead(nn.Module):
    """Bag-of-Tricks BNNeck head for vehicle re-identification."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        *,
        num_stripes: int = 1,
        use_gem: bool = True,
        gem_p: float = 3.0,
    ) -> None:
        """Initialize the BNNeck head.

        Args:
            embedding_dim: Feature dimension ``D``.
            num_classes: Number of identity/model classes for ID logits.
            num_stripes: Horizontal part-stripe count (``>1`` uses stripe pool).
            use_gem: Whether to use :class:`GeM2d` when ``num_stripes == 1``.
            gem_p: Initial GeM exponent.
        """
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.num_stripes = int(num_stripes)

        if self.num_stripes > 1:
            self.pool: nn.Module = PartStripePool(
                self.num_stripes, self.embedding_dim, self.embedding_dim, gem_p=gem_p
            )
        elif use_gem:
            self.pool = GeM2d(p=gem_p)
        else:
            self.pool = nn.Identity()

        self.bottleneck = nn.BatchNorm1d(self.embedding_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.embedding_dim, self.num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return ``metric_features``, ``bn_features``, and ID ``logits``."""
        metric_features: torch.Tensor = self.pool(x) if x.ndim > 2 else x
        bn_features: torch.Tensor = self.bottleneck(metric_features)
        logits: torch.Tensor = self.classifier(bn_features)
        return {
            "metric_features": metric_features,
            "bn_features": bn_features,
            "logits": logits,
        }

    def extract_features(
        self, x: torch.Tensor, *, normalize: bool = True
    ) -> torch.Tensor:
        """Extract inference features from the BNNeck bottleneck."""
        feat: torch.Tensor = self.pool(x) if x.ndim > 2 else x
        bn_feat: torch.Tensor = self.bottleneck(feat)
        if normalize:
            return functional.normalize(bn_feat, p=2, dim=1)
        return bn_feat


class CenterLoss(nn.Module):
    """Center loss pulling embeddings toward learnable class centroids."""

    def __init__(self, num_classes: int, embedding_dim: int) -> None:
        """Initialize learnable class centers."""
        super().__init__()
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.centers = nn.Parameter(
            torch.randn(self.num_classes, self.embedding_dim) * 0.01
        )

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute mean half-squared Euclidean distance to class centers."""
        selected = self.centers[labels]
        return 0.5 * ((features - selected) ** 2).sum(dim=1).mean()


class CompositeReIDLoss(nn.Module):
    """Composite Re-ID loss: label-smoothed CE + metric loss + optional center."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        metric_loss_type: str = "multisimilarity",
        *,
        id_weight: float = 1.0,
        metric_weight: float = 1.0,
        center_weight: float = 0.0,
        label_smoothing: float = 0.1,
        metric_loss_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize composite Re-ID loss."""
        super().__init__()
        self.id_weight = float(id_weight)
        self.metric_weight = float(metric_weight)
        self.center_weight = float(center_weight)
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
        self.metric_loss = create_metric_learning_loss(
            loss_type=metric_loss_type,
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            **(metric_loss_kwargs or {}),
        )
        self.center_loss: CenterLoss | None = (
            CenterLoss(num_classes, embedding_dim) if self.center_weight > 0 else None
        )
        self.last_components: dict[str, float] = {}

    def forward(
        self,
        head_output: dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted sum of ID, metric, and optional center losses."""
        metric_features = head_output["metric_features"]
        logits = head_output["logits"]

        id_val = self.ce_loss(logits, labels)
        metric_val = self.metric_loss(metric_features, labels)
        total: torch.Tensor = self.id_weight * id_val + self.metric_weight * metric_val

        center_scalar = 0.0
        if self.center_loss is not None:
            center_val = self.center_loss(metric_features, labels)
            total = total + self.center_weight * center_val
            center_scalar = float(center_val.detach().item())

        self.last_components = {
            "id_loss": float(id_val.detach().item()),
            "metric_loss": float(metric_val.detach().item()),
            "center_loss": center_scalar,
            "total_loss": float(total.detach().item()),
        }
        return total
