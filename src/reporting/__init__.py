"""Unified experiment reporting, metric aggregation, and similarity retrieval."""

from __future__ import annotations

from .experiments import (
    ExperimentSummary,
    build_comparison_table,
    discover_experiments,
    export_report,
    load_metrics_jsonl,
    render_markdown_report,
)
from .extraction import (
    DEFAULT_CONFIG_KEY_PARAMS,
    compute_duration_minutes,
    create_config_key,
    extract_class_overlap_metrics,
    extract_cluster_quality_metrics,
)
from .plotting import (
    annotate_bars,
    apply_publication_style,
    normalize_recall_pct,
    save_figure,
)
from .retrieval import EmbeddingIndex, RetrievalMatch

__all__ = [
    "DEFAULT_CONFIG_KEY_PARAMS",
    "EmbeddingIndex",
    "ExperimentSummary",
    "RetrievalMatch",
    "annotate_bars",
    "apply_publication_style",
    "build_comparison_table",
    "compute_duration_minutes",
    "create_config_key",
    "discover_experiments",
    "export_report",
    "extract_class_overlap_metrics",
    "extract_cluster_quality_metrics",
    "load_metrics_jsonl",
    "normalize_recall_pct",
    "render_markdown_report",
    "save_figure",
]

__version__ = "3.2.0"
__author__ = "Diego Vega"
