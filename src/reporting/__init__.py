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
from .retrieval import EmbeddingIndex, RetrievalMatch

__all__ = [
    "EmbeddingIndex",
    "ExperimentSummary",
    "RetrievalMatch",
    "build_comparison_table",
    "discover_experiments",
    "export_report",
    "load_metrics_jsonl",
    "render_markdown_report",
]

__version__ = "3.0.0"
__author__ = "Diego Vega"
