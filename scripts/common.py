"""Shared helpers for scripts across analysis, extraction, and pipelines."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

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
    """Calculate the duration in minutes between two ISO timestamps.

    Args:
        start_time_str: Start timestamp in ISO format.
        end_time_str: End timestamp in ISO format.

    Returns:
        Duration in minutes, or ``None`` if timestamps are missing or invalid.
    """
    if not start_time_str or not end_time_str:
        return None
    try:
        start_dt = datetime.fromisoformat(start_time_str)
        end_dt = datetime.fromisoformat(end_time_str)
        return (end_dt - start_dt).total_seconds() / 60.0
    except Exception:
        return None


def analyze_cluster_quality(
    cluster_analysis: dict[str, Any],
    summary_only: bool = False,
) -> dict[str, Any]:
    """Compute summary quality metrics from a cluster analysis dictionary.

    Args:
        cluster_analysis: Per-cluster analysis mapping from results JSON.
        summary_only: When ``True``, return only the 4-key count summary.

    Returns:
        Dictionary with aggregate cluster quality statistics.
    """
    if not cluster_analysis:
        return {}

    total_clusters = len(cluster_analysis)
    pure_clusters = []
    mixed_clusters = []
    dominant_clusters = []
    cluster_sizes = []
    models_per_mixed_cluster = []

    for cluster_id, cluster_info in cluster_analysis.items():
        cluster_sizes.append(cluster_info["size"])
        if cluster_info.get("is_pure", False):
            pure_clusters.append(cluster_id)
        if cluster_info.get("is_mixed", False):
            mixed_clusters.append(cluster_id)
            models_per_mixed_cluster.append(cluster_info["n_unique_models"])
        if cluster_info.get("is_dominant", False):
            dominant_clusters.append(cluster_id)

    n_pure = len(pure_clusters)
    n_mixed = len(mixed_clusters)
    pure_percentage = (n_pure / total_clusters * 100) if total_clusters > 0 else 0

    if summary_only:
        return {
            "n_clusters": total_clusters,
            "n_pure_clusters": n_pure,
            "n_mixed_clusters": n_mixed,
            "pure_percentage": pure_percentage,
        }

    n_dominant = len(dominant_clusters)
    mixed_percentage = (n_mixed / total_clusters * 100) if total_clusters > 0 else 0
    dominant_percentage = (
        (n_dominant / total_clusters * 100) if total_clusters > 0 else 0
    )

    return {
        "n_clusters": total_clusters,
        "n_pure_clusters": n_pure,
        "n_mixed_clusters": n_mixed,
        "n_dominant_clusters": n_dominant,
        "pure_percentage": pure_percentage,
        "mixed_percentage": mixed_percentage,
        "dominant_percentage": dominant_percentage,
        "avg_models_per_mixed_cluster": (
            float(np.mean(models_per_mixed_cluster)) if models_per_mixed_cluster else 0
        ),
        "avg_cluster_size": float(np.mean(cluster_sizes)) if cluster_sizes else 0,
        "median_cluster_size": (
            float(np.median(cluster_sizes)) if cluster_sizes else 0
        ),
        "min_cluster_size": int(np.min(cluster_sizes)) if cluster_sizes else 0,
        "max_cluster_size": int(np.max(cluster_sizes)) if cluster_sizes else 0,
    }


def extract_class_overlap_info(
    class_cluster_overlap: list[dict[str, Any]],
    summary_only: bool = False,
) -> dict[str, Any]:
    """Extract overlap metrics for classes appearing in multiple clusters.

    Args:
        class_cluster_overlap: List of class-cluster overlap records.
        summary_only: When ``True``, return only ``n_overlapping_classes``.

    Returns:
        Dictionary with class overlap statistics.
    """
    if summary_only:
        return {
            "n_overlapping_classes": (
                len(class_cluster_overlap) if class_cluster_overlap else 0
            )
        }

    if not class_cluster_overlap:
        return {
            "n_overlapping_classes": 0,
            "avg_clusters_per_class": 0,
            "max_clusters_per_class": 0,
            "overlapping_class_names": [],
        }

    clusters_per_class = [item["n_clusters"] for item in class_cluster_overlap]
    sorted_classes = sorted(
        class_cluster_overlap,
        key=lambda x: x["n_clusters"],
        reverse=True,
    )
    top_classes = [
        f"{item['class_name']}({item['n_clusters']})" for item in sorted_classes[:10]
    ]

    return {
        "n_overlapping_classes": len(class_cluster_overlap),
        "avg_clusters_per_overlapping_class": (
            float(np.mean(clusters_per_class)) if clusters_per_class else 0
        ),
        "max_clusters_per_overlapping_class": (
            int(np.max(clusters_per_class)) if clusters_per_class else 0
        ),
        "top_overlapping_classes": "; ".join(top_classes),
    }
