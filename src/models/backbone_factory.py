"""Unified vision backbone factory supporting torchvision, HuggingFace, and timm.

Decouples backbone loading from ``MultiViewVisionModel`` so CNNs, Vision
Transformers, DINOv2 foundation models, and native CNN+Transformer hybrids
share a single standardized interface returning both pooled feature vectors
and optional spatial/patch tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.config.defaults import MODEL_CONFIGS, SUPPORTED_MODEL_ATTRIBUTES
from src.utils.logging import get_logger

__all__ = [
    "HF_VISION_ALIASES",
    "BackboneFactoryError",
    "BackboneResult",
    "HFVisionBackbone",
    "TimmVisionBackbone",
    "TorchvisionBackboneWrapper",
    "build_vision_backbone",
    "load_backbone_checkpoint",
    "parse_backbone_spec",
]

logger = get_logger(__name__)

HF_VISION_ALIASES: dict[str, str] = {
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
    "dinov2-large": "facebook/dinov2-large",
    "dinov2-reg-small": "facebook/dinov2-with-registers-small",
    "dinov2-reg-base": "facebook/dinov2-with-registers-base",
}

_VALID_POOLING: frozenset[str] = frozenset({"cls", "mean_patch", "cls_mean"})


class BackboneFactoryError(Exception):
    """Domain-specific exception raised when constructing a vision backbone."""


@dataclass
class BackboneResult:
    """Standardized output returned by :func:`build_vision_backbone`."""

    module: nn.Module
    embedding_dim: int
    provider: str
    model_name: str
    supports_spatial: bool = False


def parse_backbone_spec(model_name: str) -> tuple[str, str]:
    """Parse a backbone specification string into ``(provider, identifier)``.

    Supported formats:
    - ``"tv:<name>"`` or bare ``"<name>"`` -> ``("tv", "<name>")``
    - ``"hf:<repo_id>"`` or alias in :data:`HF_VISION_ALIASES` ->
      ``("hf", "<repo_id>")``
    - ``"timm:<model_name>"`` -> ``("timm", "<model_name>")``

    Args:
        model_name: Backbone specifier string.

    Returns:
        Tuple of ``(provider, resolved_name)``.

    Raises:
        ValueError: If ``model_name`` is empty or uses an unknown prefix.
    """
    raw = model_name.strip()
    if not raw:
        raise ValueError("model_name must be a non-empty string")

    lower = raw.lower()
    if lower in HF_VISION_ALIASES:
        return "hf", HF_VISION_ALIASES[lower]

    if ":" in raw:
        prefix, identifier = raw.split(":", 1)
        provider = prefix.strip().lower()
        name = identifier.strip()
        if not name:
            raise ValueError(f"Empty model identifier in backbone spec '{model_name}'")
        if provider == "hf":
            return "hf", HF_VISION_ALIASES.get(name.lower(), name)
        if provider in ("tv", "torchvision"):
            return "tv", name
        if provider == "timm":
            return "timm", name
        raise ValueError(
            f"Unsupported backbone provider '{provider}' in '{model_name}'. "
            "Expected one of: 'tv', 'hf', 'timm'."
        )

    return "tv", raw


def _extract_last_linear_in_features(layer: nn.Module) -> int | None:
    """Extract ``in_features`` from a linear layer, wrapper, or Sequential."""
    if hasattr(layer, "in_features"):
        raw_in = layer.in_features
        if isinstance(raw_in, int):
            return raw_in
    if hasattr(layer, "head"):
        head = layer.head
        if hasattr(head, "in_features"):
            raw_head_in = head.in_features
            if isinstance(raw_head_in, int):
                return raw_head_in
    if isinstance(layer, nn.Sequential):
        for sub in reversed(list(layer)):
            in_feat = _extract_last_linear_in_features(sub)
            if in_feat is not None:
                return in_feat
    return None


def _strip_torchvision_classifier(
    model: nn.Module,
    model_name: str,
) -> int:
    """Replace only the final classification Linear in a torchvision model.

    Preserves pooling/norm/flatten layers inside ``nn.Sequential`` classifiers
    (such as ``convnext_*`` and ``maxvit_t``) so the output remains 2-D
    ``[B, D]``.

    Args:
        model: Loaded torchvision model.
        model_name: Model name identifier for family lookup.

    Returns:
        Feature embedding dimension ``D``.

    Raises:
        BackboneFactoryError: If the classifier layer or dimension is missing.
    """
    candidates: list[str] = []
    lower_name = model_name.lower()
    for family, cfg in MODEL_CONFIGS.items():
        if family in lower_name and cfg["feature_attr"] not in candidates:
            candidates.append(cfg["feature_attr"])
    for attr in ("fc", "heads", "head", "classifier"):
        if attr in SUPPORTED_MODEL_ATTRIBUTES and attr not in candidates:
            candidates.append(attr)

    for attr_name in candidates:
        if not hasattr(model, attr_name):
            continue
        layer = getattr(model, attr_name)
        emb_dim = _extract_last_linear_in_features(layer)
        if emb_dim is None:
            continue

        if isinstance(layer, nn.Sequential):
            replaced = False
            for idx in range(len(layer) - 1, -1, -1):
                if isinstance(layer[idx], nn.Linear):
                    layer[idx] = nn.Identity()
                    replaced = True
                    break
            if not replaced:
                setattr(model, attr_name, nn.Identity())
        else:
            setattr(model, attr_name, nn.Identity())
        return emb_dim

    raise BackboneFactoryError(
        f"Could not determine embedding dimension or replace classifier for "
        f"torchvision model '{model_name}'."
    )


class TorchvisionBackboneWrapper(nn.Module):
    """Wraps a stripped torchvision backbone with guaranteed 2-D and token outputs."""

    def __init__(self, backbone: nn.Module, embedding_dim: int) -> None:
        """Initialize the torchvision backbone wrapper.

        Args:
            backbone: Torchvision backbone with final Linear replaced.
            embedding_dim: Output feature dimension.
        """
        super().__init__()
        self.backbone = backbone
        self.embedding_dim = int(embedding_dim)

    def _pool_output(self, out: torch.Tensor) -> torch.Tensor:
        """Ensure output tensor has shape ``[B, D]``."""
        if out.ndim == 4:
            return out.mean(dim=(-2, -1))
        if out.ndim == 3:
            return out.mean(dim=1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled feature vectors of shape ``[B, D]``."""
        out: torch.Tensor = self.backbone(x)
        return self._pool_output(out)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial or sequence tokens of shape ``[B, N, D]``.

        Uses ``self.backbone.features(x)`` when available to expose dense
        spatial feature maps for cross-attention hybrid fusion; otherwise falls
        back to a single pooled token ``[B, 1, D]``.
        """
        features_fn = getattr(self.backbone, "features", None)
        if callable(features_fn):
            feat: torch.Tensor = features_fn(x)
            if feat.ndim == 4:
                if feat.shape[1] == self.embedding_dim:
                    return feat.flatten(2).transpose(1, 2)
                if feat.shape[-1] == self.embedding_dim:
                    return feat.flatten(1, 2)
            if feat.ndim == 3 and feat.shape[-1] == self.embedding_dim:
                return feat
        return self.forward(x).unsqueeze(1)


class HFVisionBackbone(nn.Module):
    """Wraps a HuggingFace vision backbone (e.g., DINOv2) with pooling options."""

    def __init__(
        self,
        model: nn.Module,
        embedding_dim: int,
        pooling: str = "cls",
    ) -> None:
        """Initialize the HuggingFace vision backbone wrapper.

        Args:
            model: Loaded HuggingFace vision encoder.
            embedding_dim: Hidden size of the encoder (before ``cls_mean`` concat).
            pooling: One of ``"cls"``, ``"mean_patch"``, or ``"cls_mean"``.

        Raises:
            ValueError: If ``pooling`` is unsupported.
        """
        super().__init__()
        if pooling not in _VALID_POOLING:
            raise ValueError(
                f"Unsupported pooling '{pooling}'. "
                f"Expected one of {sorted(_VALID_POOLING)}."
            )
        self.model = model
        self.hidden_dim = int(embedding_dim)
        self.pooling = pooling
        self.embedding_dim = (
            self.hidden_dim * 2 if pooling == "cls_mean" else self.hidden_dim
        )

    def _get_hidden_states(self, x: torch.Tensor) -> torch.Tensor:
        """Run encoder and return ``last_hidden_state`` of shape ``[B, N, H]``."""
        outputs = self.model(pixel_values=x)
        if (
            hasattr(outputs, "last_hidden_state")
            and outputs.last_hidden_state is not None
        ):
            tokens: torch.Tensor = outputs.last_hidden_state
            return tokens
        if isinstance(outputs, tuple) and len(outputs) > 0:
            first: torch.Tensor = outputs[0]
            return first
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled: torch.Tensor = outputs.pooler_output
            return pooled.unsqueeze(1)
        raise BackboneFactoryError(
            "HuggingFace vision model returned no hidden states or pooler output."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled features of shape ``[B, D]``."""
        tokens = self._get_hidden_states(x)
        if tokens.ndim == 2:
            if self.pooling == "cls_mean":
                return torch.cat([tokens, tokens], dim=-1)
            return tokens
        cls_token = tokens[:, 0]
        if self.pooling == "cls":
            return cls_token
        patch_tokens = tokens[:, 1:] if tokens.shape[1] > 1 else tokens
        mean_patch = patch_tokens.mean(dim=1)
        if self.pooling == "mean_patch":
            return mean_patch
        return torch.cat([cls_token, mean_patch], dim=-1)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Extract sequence/patch tokens of shape ``[B, N, H]``."""
        tokens = self._get_hidden_states(x)
        return tokens.unsqueeze(1) if tokens.ndim == 2 else tokens


class TimmVisionBackbone(nn.Module):
    """Wraps a ``timm`` backbone exposing both pooled vectors and spatial tokens."""

    def __init__(self, model: nn.Module, embedding_dim: int) -> None:
        """Initialize the timm backbone wrapper.

        Args:
            model: Loaded ``timm`` model with ``num_classes=0``.
            embedding_dim: Output feature dimensionality.
        """
        super().__init__()
        self.model = model
        self.embedding_dim = int(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled feature vectors of shape ``[B, D]``."""
        out: torch.Tensor = self.model(x)
        if out.ndim == 4:
            return out.mean(dim=(-2, -1))
        if out.ndim == 3:
            return out.mean(dim=1)
        return out

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial or patch tokens of shape ``[B, N, D]``."""
        forward_features_fn = getattr(self.model, "forward_features", None)
        if callable(forward_features_fn):
            feat: torch.Tensor = forward_features_fn(x)
            if feat.ndim == 4:
                if feat.shape[1] == self.embedding_dim:
                    return feat.flatten(2).transpose(1, 2)
                if feat.shape[-1] == self.embedding_dim:
                    return feat.flatten(1, 2)
            if feat.ndim == 3:
                return feat
        return self.forward(x).unsqueeze(1)


def _normalize_weights_arg(weights: str | None) -> str | None:
    """Map string sentinel values like ``'none'`` to Python ``None``."""
    if weights is None:
        return None
    if isinstance(weights, str) and weights.strip().lower() in ("none", "null", ""):
        return None
    return weights


def build_vision_backbone(
    model_name: str,
    weights: str | None = "DEFAULT",
    pooling: str = "cls",
) -> BackboneResult:
    """Construct a vision backbone across torchvision, HuggingFace, or timm.

    Args:
        model_name: Backbone specifier (e.g., ``"resnet50"``,
            ``"tv:convnext_tiny"``, ``"tv:maxvit_t"``, ``"dinov2-small"``,
            ``"hf:facebook/dinov2-base"``, ``"timm:coatnet_0_rw_224"``).
        weights: Pretrained weights identifier (or ``None`` / ``"none"`` for
            random initialization).
        pooling: Token pooling strategy for HuggingFace ViT/DINOv2 models
            (``"cls"``, ``"mean_patch"``, or ``"cls_mean"``).

    Returns:
        Standardized :class:`BackboneResult`.

    Raises:
        BackboneFactoryError: If loading or wrapping the backbone fails.
    """
    provider, resolved_name = parse_backbone_spec(model_name)
    resolved_weights = _normalize_weights_arg(weights)

    if provider == "tv":
        try:
            raw_model: nn.Module = tv_models.get_model(
                resolved_name, weights=resolved_weights
            )
            emb_dim = _strip_torchvision_classifier(raw_model, resolved_name)
            wrapped = TorchvisionBackboneWrapper(raw_model, emb_dim)
            supports_spatial = hasattr(raw_model, "features")
            logger.info(
                "Loaded torchvision backbone '%s' (dim=%d, spatial=%s)",
                resolved_name,
                emb_dim,
                supports_spatial,
            )
            return BackboneResult(
                module=wrapped,
                embedding_dim=emb_dim,
                provider="tv",
                model_name=resolved_name,
                supports_spatial=supports_spatial,
            )
        except BackboneFactoryError:
            raise
        except Exception as exc:
            raise BackboneFactoryError(
                f"Failed to initialize torchvision backbone '{resolved_name}': {exc}"
            ) from exc

    if provider == "hf":
        try:
            from transformers import AutoModel

            hf_model: nn.Module = AutoModel.from_pretrained(resolved_name)
            cfg = getattr(hf_model, "config", None)
            hidden_dim = int(getattr(cfg, "hidden_size", 0))
            if hidden_dim <= 0:
                raise BackboneFactoryError(
                    f"Could not determine hidden_size for HuggingFace model "
                    f"'{resolved_name}'."
                )
            wrapped_hf = HFVisionBackbone(hf_model, hidden_dim, pooling=pooling)
            logger.info(
                "Loaded HuggingFace backbone '%s' (dim=%d, pooling=%s)",
                resolved_name,
                wrapped_hf.embedding_dim,
                pooling,
            )
            return BackboneResult(
                module=wrapped_hf,
                embedding_dim=wrapped_hf.embedding_dim,
                provider="hf",
                model_name=resolved_name,
                supports_spatial=True,
            )
        except BackboneFactoryError:
            raise
        except Exception as exc:
            raise BackboneFactoryError(
                f"Failed to initialize HuggingFace backbone '{resolved_name}': {exc}"
            ) from exc

    # provider == "timm"
    try:
        import timm

        pretrained = resolved_weights is not None
        timm_model: nn.Module = timm.create_model(
            resolved_name, pretrained=pretrained, num_classes=0
        )
        emb_dim = int(getattr(timm_model, "num_features", 0))
        if emb_dim <= 0:
            raise BackboneFactoryError(
                f"Could not determine num_features for timm model '{resolved_name}'."
            )
        wrapped_timm = TimmVisionBackbone(timm_model, emb_dim)
        supports_spatial = hasattr(timm_model, "forward_features")
        logger.info(
            "Loaded timm backbone '%s' (dim=%d, pretrained=%s, spatial=%s)",
            resolved_name,
            emb_dim,
            pretrained,
            supports_spatial,
        )
        return BackboneResult(
            module=wrapped_timm,
            embedding_dim=emb_dim,
            provider="timm",
            model_name=resolved_name,
            supports_spatial=supports_spatial,
        )
    except ImportError as exc:
        raise BackboneFactoryError(
            "timm is required for 'timm:' backbones. "
            "Install with: uv sync --extra train"
        ) from exc
    except BackboneFactoryError:
        raise
    except Exception as exc:
        raise BackboneFactoryError(
            f"Failed to initialize timm backbone '{resolved_name}': {exc}"
        ) from exc


def load_backbone_checkpoint(
    backbone: nn.Module,
    checkpoint_path: str | Path,
    strict: bool = False,
) -> dict[str, Any]:
    """Load pretrained (e.g., SSL) weights into a vision backbone module.

    Accepts either a structured checkpoint dictionary containing
    ``"backbone_state_dict"`` or a raw PyTorch state dict.

    Args:
        backbone: Target ``nn.Module`` backbone to load weights into.
        checkpoint_path: Path to the ``.pth`` checkpoint file.
        strict: Whether to enforce exact key matching in ``load_state_dict``.

    Returns:
        Metadata dictionary describing the loaded checkpoint and key mismatches.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        BackboneFactoryError: If the checkpoint payload is invalid.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Backbone checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise BackboneFactoryError(
            f"Expected dict checkpoint at '{path}', got {type(ckpt).__name__}."
        )

    raw_state = ckpt.get("backbone_state_dict", ckpt)
    if not isinstance(raw_state, dict):
        raise BackboneFactoryError(
            f"Invalid 'backbone_state_dict' in checkpoint '{path}'."
        )

    incompatible = backbone.load_state_dict(raw_state, strict=strict)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        logger.warning(
            "Loaded backbone checkpoint '%s' with %d missing and %d unexpected keys",
            path,
            len(missing),
            len(unexpected),
        )
    else:
        logger.info("Loaded backbone checkpoint '%s' (all keys matched)", path)

    return {
        "checkpoint_path": str(path),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "ssl_method": ckpt.get("ssl_method"),
    }
