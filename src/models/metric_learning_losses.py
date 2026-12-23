"""Metric learning loss functions and miners for the CompCars project.

Provides thin wrappers around ``pytorch_metric_learning`` losses, a
bidirectional CLIP contrastive loss, and factory helpers for losses and miners.
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional
from pytorch_metric_learning import distances, losses, miners, reducers

from src.config.defaults import (
    DEFAULT_ARCFACE_MARGIN,
    DEFAULT_ARCFACE_SCALE,
    DEFAULT_CONTRASTIVE_MARGIN,
    DEFAULT_TRIPLET_MARGIN,
)

__all__ = [
    "ArcFaceLossWrapper",
    "CLIPLoss",
    "ContrastiveLossWrapper",
    "MultiSimilarityLossWrapper",
    "NTXentLossWrapper",
    "TripletLossWrapper",
    "create_metric_learning_loss",
    "create_miner",
]

warnings.filterwarnings("ignore")
logging.getLogger(__name__).addHandler(logging.NullHandler())


def _build_distance(distance: str, allow_dot: bool = False) -> Any:
    """Create a ``pytorch_metric_learning`` distance object from its name.

    Args:
        distance: Distance metric name.
        allow_dot: Whether ``'dot'`` similarity is supported.

    Returns:
        Configured distance object.

    Raises:
        ValueError: If ``distance`` is unsupported.
    """
    if distance == "euclidean":
        return distances.LpDistance(p=2, normalize_embeddings=True)
    if distance == "cosine":
        return distances.CosineSimilarity()
    if allow_dot and distance == "dot":
        return distances.DotProductSimilarity()
    raise ValueError(f"Unsupported distance: '{distance}'")


class TripletLossWrapper(nn.Module):
    """Triplet margin loss wrapper for ``pytorch_metric_learning``."""

    def __init__(
        self,
        margin: float = DEFAULT_TRIPLET_MARGIN,
        distance: str = "euclidean",
        reducer: str = "mean",
    ) -> None:
        """Initialize the triplet loss wrapper.

        Args:
            margin: Minimum margin between positive and negative distances.
            distance: Distance metric (``'euclidean'``, ``'cosine'``, ``'dot'``).
            reducer: Reduction strategy (``'mean'`` or ``'sum'``).
        """
        super().__init__()
        distance_obj = _build_distance(distance, allow_dot=True)
        self.loss_fn = losses.TripletMarginLoss(
            margin=margin,
            distance=distance_obj,
            reducer=self._get_reducer(reducer),
        )
        self.margin = margin
        self.distance_type = distance
        logging.info(f"TripletLossWrapper: margin={margin}, distance={distance}")

    def _get_reducer(self, reducer: str) -> Any:
        """Return a ``pytorch_metric_learning`` reducer instance.

        Args:
            reducer: Reduction type (``'mean'`` or ``'sum'``).

        Returns:
            Corresponding reducer instance, defaulting to ``MeanReducer``.
        """
        if reducer == "sum":
            return reducers.SumReducer()
        return reducers.MeanReducer()

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the triplet margin loss.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.
            labels: Class labels of shape ``[batch_size]``.

        Returns:
            Scalar triplet loss tensor.
        """
        result: torch.Tensor = self.loss_fn(embeddings, labels)
        return result


class ContrastiveLossWrapper(nn.Module):
    """Contrastive loss wrapper for ``pytorch_metric_learning``."""

    def __init__(
        self,
        pos_margin: float = 0,
        neg_margin: float = DEFAULT_CONTRASTIVE_MARGIN,
        distance: str = "euclidean",
    ) -> None:
        """Initialize the contrastive loss wrapper.

        Args:
            pos_margin: Margin for positive pairs.
            neg_margin: Margin for negative pairs.
            distance: Distance metric (``'euclidean'`` or ``'cosine'``).
        """
        super().__init__()
        distance_obj = _build_distance(distance, allow_dot=False)
        self.loss_fn = losses.ContrastiveLoss(
            pos_margin=pos_margin,
            neg_margin=neg_margin,
            distance=distance_obj,
        )
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
        logging.info(f"ContrastiveLossWrapper: neg_margin={neg_margin}")

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the contrastive loss.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.
            labels: Class labels of shape ``[batch_size]``.

        Returns:
            Scalar contrastive loss tensor.
        """
        result: torch.Tensor = self.loss_fn(embeddings, labels)
        return result


class ArcFaceLossWrapper(nn.Module):
    """ArcFace angular margin loss wrapper for ``pytorch_metric_learning``."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        margin: float = DEFAULT_ARCFACE_MARGIN,
        scale: float = DEFAULT_ARCFACE_SCALE,
    ) -> None:
        """Initialize the ArcFace loss wrapper.

        Args:
            num_classes: Number of target classes.
            embedding_dim: Dimensionality of embeddings.
            margin: Angular margin in radians (values ``< 1``) or degrees.
            scale: Logit scaling factor.
        """
        super().__init__()
        margin_degrees = math.degrees(margin) if margin < 1 else margin
        self.loss_fn = losses.ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=embedding_dim,
            margin=margin_degrees,
            scale=scale,
        )
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin_degrees
        self.scale = scale
        logging.info(
            f"ArcFaceLossWrapper: classes={num_classes}, "
            f"embedding_dim={embedding_dim}, margin={margin_degrees}, scale={scale}"
        )

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the ArcFace loss.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.
            labels: Class labels of shape ``[batch_size]``.

        Returns:
            Scalar ArcFace loss tensor.
        """
        result: torch.Tensor = self.loss_fn(embeddings, labels)
        return result

    def get_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute class logits for inference without labels.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.

        Returns:
            Logit tensor of shape ``[batch_size, num_classes]``.
        """
        embeddings_norm = functional.normalize(embeddings, p=2, dim=1)
        weight = functional.normalize(self.loss_fn.W, p=2, dim=1)
        return functional.linear(embeddings_norm, weight.t()) * self.scale


class NTXentLossWrapper(nn.Module):
    """NT-Xent (InfoNCE) loss wrapper for ``pytorch_metric_learning``."""

    def __init__(self, temperature: float = 0.07) -> None:
        """Initialize the NT-Xent loss wrapper.

        Args:
            temperature: Softmax temperature used by InfoNCE.
        """
        super().__init__()
        self.loss_fn = losses.NTXentLoss(temperature=temperature)
        self.temperature = temperature
        logging.info(f"NTXentLossWrapper: temperature={temperature}")

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the NT-Xent loss.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.
            labels: Class labels of shape ``[batch_size]``.

        Returns:
            Scalar NT-Xent loss tensor.
        """
        result: torch.Tensor = self.loss_fn(embeddings, labels)
        return result


class MultiSimilarityLossWrapper(nn.Module):
    """Multi-similarity loss wrapper for ``pytorch_metric_learning``."""

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 50.0,
        base: float = 0.5,
    ) -> None:
        """Initialize the multi-similarity loss wrapper.

        Args:
            alpha: Positive-pair weighting factor.
            beta: Negative-pair weighting factor.
            base: Similarity base threshold.
        """
        super().__init__()
        self.loss_fn = losses.MultiSimilarityLoss(alpha=alpha, beta=beta, base=base)
        logging.info(f"MultiSimilarityLossWrapper: alpha={alpha}, beta={beta}")

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the multi-similarity loss.

        Args:
            embeddings: Feature embeddings of shape ``[batch_size, embedding_dim]``.
            labels: Class labels of shape ``[batch_size]``.

        Returns:
            Scalar multi-similarity loss tensor.
        """
        result: torch.Tensor = self.loss_fn(embeddings, labels)
        return result


class CLIPLoss(nn.Module):
    """Bidirectional image-text contrastive loss."""

    def __init__(self, reduction: str = "mean") -> None:
        """Initialize CLIP bidirectional contrastive loss.

        Args:
            reduction: Reduction mode for cross-entropy terms.
        """
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits_per_image: torch.Tensor,
        logits_per_text: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the bidirectional CLIP contrastive loss.

        Args:
            logits_per_image: Image-to-text logits ``[batch_size, batch_size]``.
            logits_per_text: Text-to-image logits ``[batch_size, batch_size]``.

        Returns:
            Scalar CLIP loss averaged over both directions.
        """
        batch_size = logits_per_image.shape[0]
        ground_truth = torch.arange(
            batch_size, dtype=torch.long, device=logits_per_image.device
        )
        loss_i2t = functional.cross_entropy(
            logits_per_image, ground_truth, reduction=self.reduction
        )
        loss_t2i = functional.cross_entropy(
            logits_per_text, ground_truth, reduction=self.reduction
        )
        return (loss_i2t + loss_t2i) / 2.0


def create_metric_learning_loss(
    loss_type: str,
    num_classes: int | None = None,
    embedding_dim: int | None = None,
    **kwargs: Any,
) -> nn.Module:
    """Build a metric learning loss module.

    Args:
        loss_type: Supported loss name or alias.
        num_classes: Number of classes (required for ArcFace).
        embedding_dim: Embedding dimension (required for ArcFace).
        **kwargs: Extra keyword arguments forwarded to the loss constructor.

    Returns:
        Configured loss module.

    Raises:
        ValueError: If ``loss_type`` is unsupported or required args are missing.
    """
    loss_type_lower = loss_type.lower()

    if loss_type_lower in ("triplet", "tripletloss"):
        return TripletLossWrapper(
            margin=kwargs.get("margin", DEFAULT_TRIPLET_MARGIN),
            distance=kwargs.get("distance", "euclidean"),
        )

    if loss_type_lower in ("contrastive", "contrastiveloss"):
        return ContrastiveLossWrapper(
            pos_margin=kwargs.get("pos_margin", 0),
            neg_margin=kwargs.get("margin", DEFAULT_CONTRASTIVE_MARGIN),
            distance=kwargs.get("distance", "euclidean"),
        )

    if loss_type_lower in ("arcface", "arcfaceloss"):
        if num_classes is None or embedding_dim is None:
            raise ValueError("num_classes and embedding_dim are required for ArcFace")
        return ArcFaceLossWrapper(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            margin=kwargs.get("margin", DEFAULT_ARCFACE_MARGIN),
            scale=kwargs.get("scale", DEFAULT_ARCFACE_SCALE),
        )

    if loss_type_lower in ("ntxent", "ntxentloss", "infonce"):
        return NTXentLossWrapper(temperature=kwargs.get("temperature", 0.07))

    if loss_type_lower in (
        "multisimilarity",
        "multisimilarityloss",
        "multi_similarity",
    ):
        return MultiSimilarityLossWrapper(
            alpha=kwargs.get("alpha", 2.0),
            beta=kwargs.get("beta", 50.0),
            base=kwargs.get("base", 0.5),
        )

    if loss_type_lower in ("clip", "cliploss"):
        return CLIPLoss()

    raise ValueError(
        f"Unsupported loss type: '{loss_type}'. Choose from: 'triplet', "
        "'contrastive', 'arcface', 'ntxent', 'multisimilarity', 'clip'"
    )


def create_miner(miner_type: str = "all", **kwargs: Any) -> Any:
    """Build a hard-example miner for ``pytorch_metric_learning``.

    Args:
        miner_type: One of ``'all'``, ``'hard'``, ``'semihard'``,
            ``'distance'``, ``'multisimilarity'``.
        **kwargs: Extra keyword arguments forwarded to the miner constructor.

    Returns:
        Configured miner instance, or ``None`` for ``'all'`` or unknown types.
    """
    miner_type_lower = miner_type.lower()

    if miner_type_lower == "all":
        return None
    if miner_type_lower == "hard":
        return miners.BatchHardMiner()
    if miner_type_lower == "semihard":
        margin = kwargs.get("margin", DEFAULT_TRIPLET_MARGIN)
        return miners.TripletMarginMiner(margin=margin, type_of_triplets="semihard")
    if miner_type_lower == "distance":
        cutoff = kwargs.get("cutoff", 0.5)
        return miners.DistanceWeightedMiner(cutoff=cutoff)
    if miner_type_lower == "multisimilarity":
        epsilon = kwargs.get("epsilon", 0.1)
        return miners.MultiSimilarityMiner(epsilon=epsilon)

    logging.warning(
        f"Unrecognized miner type '{miner_type}', falling back to None (all pairs)."
    )
    return None
