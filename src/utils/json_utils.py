"""JSON serialization utilities for NumPy and PyTorch types."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "NumpyJSONEncoder",
    "convert_numpy_keys",
    "safe_json_dump",
    "safe_json_dumps",
]


def convert_numpy_keys(obj: Any) -> Any:
    """Recursively convert NumPy integer dictionary keys to Python strings.

    Args:
        obj: Object to convert.

    Returns:
        Copy of ``obj`` with NumPy integer keys replaced by ``str``.
    """
    if isinstance(obj, dict):
        return {
            (
                str(k)
                if isinstance(k, (np.integer, np.int64, np.int32, np.int16, np.int8))
                else k
            ): convert_numpy_keys(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [convert_numpy_keys(item) for item in obj]
    return obj


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NumPy and PyTorch types."""

    def default(self, obj: Any) -> Any:
        """Convert NumPy and PyTorch objects into JSON-serializable values.

        Args:
            obj: Object to serialize.

        Returns:
            JSON-serializable representation of ``obj``.
        """
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
            if obj.numel() <= 1000:
                return obj.detach().cpu().numpy().tolist()
            return str(obj.shape)
        if hasattr(obj, "item"):
            return obj.item()
        return super().default(obj)


def safe_json_dump(obj: Any, file_path: str | Path, indent: int = 2) -> None:
    """Write ``obj`` to a JSON file while handling NumPy and PyTorch types.

    Args:
        obj: Object to serialize.
        file_path: Destination file path.
        indent: JSON indentation width.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(convert_numpy_keys(obj), f, indent=indent, cls=NumpyJSONEncoder)


def safe_json_dumps(obj: Any, indent: int = 2) -> str:
    """Serialize ``obj`` to a JSON string while handling NumPy and PyTorch types.

    Args:
        obj: Object to serialize.
        indent: JSON indentation width.

    Returns:
        JSON-encoded string.
    """
    return json.dumps(convert_numpy_keys(obj), indent=indent, cls=NumpyJSONEncoder)
