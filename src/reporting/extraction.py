"""Shared result extraction and aggregation primitives for reporting scripts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_CONFIG_KEY_PARAMS",
    "compute_duration_minutes",
    "create_config_key",
    "extract_class_overlap_metrics",
    "extract_cluster_quality_metrics",
]

DEFAULT_CONFIG_KEY_PARAMS: tuple[str, ...] = (
    "views",
    "model_name",
    "objective",
    "finetune_criterion",
)


def create_config_key(
    config_dict: Mapping[str, Any],
    key_params: Sequence[str] = DEFAULT_CONFIG_KEY_PARAMS,
) -> str:
    """Create a deterministic MD5 key from selected experiment config fields.

    Args:
        config_dict: Experiment configuration dictionary.
        key_params: Ordered field names included in the hash key.

    Returns:
        Hexadecimal MD5 digest identifying the configuration.
    """
    key_values: list[str] = []
    for param in key_params:
        value = config_dict.get(param)
        if value is not None:
            if isinstance(value, list):
                value = "_".join(map(str, value))
            key_values.append(f"{param}:{value}")
    config_str = "|".join(sorted(key_values))
    return hashlib.md5(config_str.encode()).hexdigest()


def compute_duration_minutes(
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


def extract_cluster_quality_metrics(
    cluster_analysis: Mapping[str, Any],
    *,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Compute aggregate quality metrics from a per-cluster analysis mapping.

    Args:
        cluster_analysis: Per-cluster analysis mapping from results JSON.
        summary_only: When ``True``, return only the 4-key count summary.

    Returns:
        Dictionary with aggregate cluster quality statistics.
    """
    if not cluster_analysis:
        return {}

    total_clusters = len(cluster_analysis)
    pure_clusters: list[Any] = []
    mixed_clusters: list[Any] = []
    dominant_clusters: list[Any] = []
    cluster_sizes: list[Any] = []
    models_per_mixed_cluster: list[Any] = []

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
    pure_percentage = (n_pure / total_clusters * 100) if total_clusters > 0 else 0.0

    if summary_only:
        return {
            "n_clusters": total_clusters,
            "n_pure_clusters": n_pure,
            "n_mixed_clusters": n_mixed,
            "pure_percentage": pure_percentage,
        }

    n_dominant = len(dominant_clusters)
    mixed_percentage = (n_mixed / total_clusters * 100) if total_clusters > 0 else 0.0
    dominant_percentage = (
        (n_dominant / total_clusters * 100) if total_clusters > 0 else 0.0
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


def extract_class_overlap_metrics(
    class_cluster_overlap: Sequence[Mapping[str, Any]],
    *,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Extract overlap metrics for classes appearing in multiple clusters.

    Args:
        class_cluster_overlap: Sequence of class-cluster overlap records.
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
