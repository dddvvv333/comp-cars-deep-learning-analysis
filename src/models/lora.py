"""Low-Rank Adaptation (LoRA) utilities with native PyTorch and PEFT backends.

Enables low-VRAM fine-tuning of large Vision Transformer, DINOv2, CLIP, and
SigLIP backbones while keeping the core implementation pure PyTorch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as functional

from src.utils.logging import get_logger

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "LoRALinear",
    "extract_lora_state_dict",
    "inject_lora",
    "merge_lora",
]

logger = get_logger(__name__)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "query",
    "key",
    "value",
    "qkv",
)


class LoRALinear(nn.Module):
    """Drop-in Low-Rank Adaptation wrapper around an ``nn.Linear`` layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        """Initialize the LoRA wrapper around ``base_layer``.

        Args:
            base_layer: Frozen linear layer to adapt.
            r: Low-rank bottleneck dimension (must be ``>= 1``).
            alpha: LoRA scaling factor (effective scale is ``alpha / r``).
            dropout: Dropout probability applied to the LoRA branch input.

        Raises:
            ValueError: If ``r < 1`` or ``dropout`` is out of ``[0, 1)``.
        """
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")

        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.merged = False

        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base_layer.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, self.r, device=device, dtype=dtype)
        )
        self.lora_dropout: nn.Module = (
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _delta_weight(self) -> torch.Tensor:
        """Compute the scaled low-rank weight update ``(B @ A) * scaling``."""
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Fold the learned LoRA update into ``base_layer.weight`` in-place."""
        if self.merged:
            return
        self.base_layer.weight.data.add_(self._delta_weight())
        self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """Subtract a previously merged LoRA update from ``base_layer.weight``."""
        if not self.merged:
            return
        self.base_layer.weight.data.sub_(self._delta_weight())
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply base projection plus optional unmerged LoRA delta."""
        base_out = functional.linear(x, self.base_layer.weight, self.base_layer.bias)
        if self.merged:
            return base_out
        dropped = self.lora_dropout(x)
        delta = functional.linear(
            functional.linear(dropped, self.lora_A),
            self.lora_B,
        )
        return base_out + delta * self.scaling


def _matches_target(name: str, target_modules: Sequence[str]) -> bool:
    """Return True if a dotted module name ends with any target token."""
    leaf = name.rsplit(".", 1)[-1]
    return any(leaf == target or target in name for target in target_modules)


def _replace_with_native_lora(
    module: nn.Module,
    target_modules: Sequence[str],
    r: int,
    alpha: float,
    dropout: float,
    prefix: str = "",
) -> int:
    """Recursively replace matching ``nn.Linear`` layers with ``LoRALinear``."""
    replaced = 0
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear) and _matches_target(full_name, target_modules):
            setattr(
                module,
                child_name,
                LoRALinear(child, r=r, alpha=alpha, dropout=dropout),
            )
            replaced += 1
        else:
            replaced += _replace_with_native_lora(
                child, target_modules, r, alpha, dropout, prefix=full_name
            )
    return replaced


def inject_lora(
    module: nn.Module,
    *,
    target_modules: Sequence[str] | None = None,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    backend: str = "native",
    freeze_non_lora: bool = True,
) -> dict[str, int]:
    """Inject LoRA adapters into matching linear layers of ``module``.

    For ``backend="native"``, ``module`` is modified in-place. For
    ``backend="peft"``, delegates to ``peft.get_peft_model`` and wraps the
    adapted model attributes in-place on ``module`` when possible.

    Args:
        module: Target PyTorch module.
        target_modules: Substrings or leaf names of linear layers to adapt.
        r: Low-rank dimension.
        alpha: LoRA scaling factor.
        dropout: Dropout probability on the LoRA branch.
        backend: Either ``"native"`` or ``"peft"``.
        freeze_non_lora: Freeze non-LoRA parameters in the target module.

    Returns:
        Dictionary containing ``replaced_layers``, ``total_params``,
        ``trainable_params``, and ``frozen_params``.

    Raises:
        ValueError: If ``backend`` is unknown.
    """
    targets = tuple(target_modules) if target_modules else DEFAULT_LORA_TARGETS
    normalized = backend.strip().lower()

    if normalized == "native":
        if freeze_non_lora:
            for param in module.parameters():
                param.requires_grad = False
        replaced = _replace_with_native_lora(
            module, targets, r=r, alpha=alpha, dropout=dropout
        )
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        logger.info(
            "Injected native LoRA into %d layer(s) (r=%d, alpha=%.1f): "
            "%d/%d trainable params",
            replaced,
            r,
            alpha,
            trainable,
            total,
        )
        return {
            "replaced_layers": replaced,
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    if normalized == "peft":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=r,
            lora_alpha=int(alpha),
            lora_dropout=dropout,
            target_modules=list(targets),
            bias="none",
        )
        peft_model = get_peft_model(module, lora_cfg)
        if not freeze_non_lora:
            for param in peft_model.parameters():
                param.requires_grad = True
        total = sum(p.numel() for p in peft_model.parameters())
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        replaced = sum(
            1 for name, _ in peft_model.named_parameters() if "lora_A" in name
        )
        logger.info(
            "Injected PEFT LoRA into %d layer(s) (r=%d, alpha=%.1f): "
            "%d/%d trainable params",
            replaced,
            r,
            alpha,
            trainable,
            total,
        )
        return {
            "replaced_layers": replaced,
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    raise ValueError(
        f"Unsupported LoRA backend '{backend}'. Expected 'native' or 'peft'."
    )


def merge_lora(module: nn.Module) -> int:
    """Merge all native :class:`LoRALinear` adapters inside ``module``."""
    merged_count = 0
    for submodule in module.modules():
        if isinstance(submodule, LoRALinear) and not submodule.merged:
            submodule.merge_weights()
            merged_count += 1
    return merged_count


def extract_lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return a state dictionary containing only LoRA adapter parameters."""
    return {
        name: param.detach().cpu().clone()
        for name, param in module.named_parameters()
        if "lora_A" in name or "lora_B" in name or "lora_" in name
    }
