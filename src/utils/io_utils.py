"""Shared I/O and array conversion utilities for the CompCars project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["load_embedding_array", "to_numpy"]


def to_numpy(data: Any, dtype: Any) -> np.ndarray:
    """Convert a tensor or array-like object to a NumPy array.

    Args:
        data: Input PyTorch tensor or array-like object.
        dtype: Target NumPy dtype for the resulting array.

    Returns:
        NumPy array cast to ``dtype``.
    """
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "numpy"):
        return np.asarray(data.numpy(), dtype=dtype)
    return np.asarray(data, dtype=dtype)


def load_embedding_array(path: str | Path, dtype: Any = np.float32) -> np.ndarray:
    """Load a 2-D embedding matrix from a ``.npy`` or ``.pt``/``.pth`` file.

    Keeps PyTorch as a lazy local import so Stage 2 CPU workflows reading
    ``.npy`` files do not need to load CUDA/PyTorch unless reading legacy
    ``.pt`` tensors.

    Args:
        path: Path to the embedding file.
        dtype: Target NumPy dtype for the returned array.

    Returns:
        2-D NumPy embedding array of shape ``(N, D)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file format is unsupported or the array is not 2-D.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".npy":
        raw: Any = np.load(file_path)
    elif suffix in (".pt", ".pth"):
        import torch

        raw = torch.load(file_path, map_location="cpu", weights_only=True)
    else:
        raise ValueError(f"Unsupported embedding file format: {file_path.suffix}")

    array = to_numpy(raw, dtype)
    if array.ndim != 2:
        raise ValueError(
            f"Expected 2-D embedding array in {file_path}, got shape {array.shape}"
        )
    return array
