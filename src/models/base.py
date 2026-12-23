"""Shared validation and training helpers for multi-view models."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from src.utils.logging import get_logger

__all__ = ["resolve_amp_dtype", "setup_amp_scaler", "validate_common_model_params"]


logger = get_logger(__name__)


def validate_common_model_params(
    name: str,
    device: torch.device | None,
    dataset_dict: dict[str, Any] | None,
    batch_size: int,
    allow_none_device: bool = False,
) -> None:
    """Validate constructor arguments shared across model wrappers.

    Args:
        name: Descriptive model name.
        device: Compute device or ``None`` when allowed.
        dataset_dict: Dictionary containing train, val, and test DataLoaders.
        batch_size: Batch size for DataLoaders.
        allow_none_device: Whether ``device`` may be ``None``.

    Raises:
        ValueError: If any argument is invalid or missing.
    """
    if not name or not isinstance(name, str):
        raise ValueError("name must be a non-empty string")

    if device is None:
        if not allow_none_device:
            raise ValueError("device must be a torch.device instance")
    elif not isinstance(device, torch.device):
        raise ValueError("device must be a torch.device instance or None")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    if dataset_dict is None:
        raise ValueError("dataset_dict cannot be None")

    for key in ("train_loader", "val_loader", "test_loader"):
        loader = dataset_dict.get(key)
        if loader is None:
            raise ValueError(
                "dataset_dict must contain 'train_loader', 'val_loader', "
                "and 'test_loader'"
            )
        if not isinstance(loader, DataLoader):
            raise ValueError(f"{key} must be a DataLoader instance")


def resolve_amp_dtype(
    device: torch.device,
    amp_dtype: str = "float16",
) -> torch.dtype:
    """Resolve the PyTorch autocast dtype for the given device and config.

    Args:
        device: Target compute device.
        amp_dtype: One of ``"float16"``, ``"bfloat16"``, or ``"auto"``.

    Returns:
        Corresponding ``torch.dtype``.

    Raises:
        ValueError: If ``amp_dtype`` is unsupported.
    """
    normalized = amp_dtype.strip().lower()
    if normalized == "float16":
        return torch.float16
    if normalized == "bfloat16":
        return torch.bfloat16
    if normalized == "auto":
        if (
            device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        ):
            return torch.bfloat16
        return torch.float16
    raise ValueError(
        f"Unsupported amp_dtype '{amp_dtype}'. "
        "Expected one of: 'float16', 'bfloat16', 'auto'."
    )


def setup_amp_scaler(
    device: torch.device,
    use_amp: bool,
    amp_dtype: str = "float16",
) -> tuple[bool, torch.amp.GradScaler | None]:
    """Configure Automatic Mixed Precision scaler for the target device.

    Args:
        device: Target compute device.
        use_amp: Whether AMP was requested by the caller.
        amp_dtype: Target autocast dtype (``"float16"``, ``"bfloat16"``, or
            ``"auto"``). BF16 does not require a ``GradScaler``.

    Returns:
        Tuple of ``(enabled_use_amp, scaler_or_none)``.
    """
    resolved_dtype = resolve_amp_dtype(device, amp_dtype)
    if use_amp and device.type == "cuda":
        if resolved_dtype == torch.bfloat16:
            logger.info("Automatic Mixed Precision enabled (bfloat16, no GradScaler)")
            return True, None
        logger.info("Automatic Mixed Precision enabled (float16)")
        return True, torch.amp.GradScaler("cuda")
    if use_amp:
        logger.warning("AMP requested but no GPU available; disabling AMP")
        return False, None
    return False, None
