"""Shared I/O and array conversion utilities for the CompCars project."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["archive_directory_to_zip", "to_numpy"]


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


def archive_directory_to_zip(
    source_dir: Path,
    zip_path: Path,
    cleanup: bool = True,
) -> Path:
    """Compress all files in a directory into a ZIP archive.

    Archive entries are stored relative to ``source_dir.parent`` so the
    top-level folder name is preserved.

    Args:
        source_dir: Directory whose contents will be archived.
        zip_path: Destination path for the ZIP archive.
        cleanup: Whether to delete ``source_dir`` after creating the archive.

    Returns:
        Path to the created ZIP archive.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file_path in source_dir.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(source_dir.parent)
                zipf.write(file_path, arcname)

    if cleanup and source_dir.exists():
        shutil.rmtree(source_dir)

    return zip_path
