"""Shared helpers for scripts across analysis, extraction, and pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.reporting.extraction import (
    compute_duration_minutes,
    extract_class_overlap_metrics,
    extract_cluster_quality_metrics,
)
from src.utils.logging import get_logger

__all__ = [
    "REPO_ROOT",
    "analyze_cluster_quality",
    "calculate_duration_minutes",
    "extract_class_overlap_info",
    "load_json_safe",
    "resolve_repo_path",
]

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
logger = get_logger(__name__)


def resolve_repo_path(path_value: str | Path) -> Path:
    """Resolve a path relative to repository root unless absolute.

    Args:
        path_value: Input filesystem path.

    Returns:
        Resolved ``Path`` object.
    """
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_json_safe(filepath: Path) -> dict[str, Any] | None:
    """Load a JSON file safely, returning ``None`` on any error.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Parsed dictionary, or ``None`` if the file is missing or unreadable.
    """
    try:
        if not filepath.exists():
            return None
        with open(filepath, encoding="utf-8") as file_handle:
            data: dict[str, Any] = json.load(file_handle)
            return data
    except Exception as exc:
        logger.error(f"Error loading {filepath}: {exc}")
        return None


def calculate_duration_minutes(
    start_time_str: str | None,
    end_time_str: str | None,
) -> float | None:
    """Calculate the duration in minutes between two ISO timestamps."""
    return compute_duration_minutes(start_time_str, end_time_str)


def analyze_cluster_quality(
    cluster_analysis: dict[str, Any],
    summary_only: bool = False,
) -> dict[str, Any]:
    """Compute summary quality metrics from a cluster analysis dictionary."""
    return extract_cluster_quality_metrics(cluster_analysis, summary_only=summary_only)


def extract_class_overlap_info(
    class_cluster_overlap: list[dict[str, Any]],
    summary_only: bool = False,
) -> dict[str, Any]:
    """Extract overlap metrics for classes appearing in multiple clusters."""
    return extract_class_overlap_metrics(
        class_cluster_overlap, summary_only=summary_only
    )
