"""Utility package for the CompCars project.

Exports clustering, dimensionality reduction, visualization, JSON, and I/O
utilities.
"""

from __future__ import annotations

import logging

from .cluster_visualizer import ClusterVisualizer
from .clustering_analyzer import ClusteringAnalyzer, fast_purity_calculation
from .dimensionality_reducer import DimensionalityReducer
from .io_utils import archive_directory_to_zip, to_numpy
from .json_utils import (
    NumpyJSONEncoder,
    convert_numpy_keys,
    safe_json_dump,
    safe_json_dumps,
)

__all__ = [
    "ClusterVisualizer",
    "ClusteringAnalyzer",
    "DimensionalityReducer",
    "NumpyJSONEncoder",
    "archive_directory_to_zip",
    "convert_numpy_keys",
    "fast_purity_calculation",
    "safe_json_dump",
    "safe_json_dumps",
    "to_numpy",
]

__version__ = "1.0.1"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
