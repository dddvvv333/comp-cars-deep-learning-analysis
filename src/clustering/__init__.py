"""Clustering and dimensionality-reduction package for Stage 2 (CPU) analysis.

Exports dimensionality reduction, clustering optimization, purity metrics, and
cluster visualization tools.
"""

from __future__ import annotations

import logging

from .cluster_visualizer import ClusterVisualizer
from .clustering_analyzer import ClusteringAnalyzer, fast_purity_calculation
from .dimensionality_reducer import DimensionalityReducer

__all__ = [
    "ClusterVisualizer",
    "ClusteringAnalyzer",
    "DimensionalityReducer",
    "fast_purity_calculation",
]

__version__ = "2.0.0"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
