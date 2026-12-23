"""Utility package for the CompCars project.

Exports pure I/O, array conversion, JSON serialization, and logging helpers.
"""

from __future__ import annotations

from .io_utils import load_embedding_array, to_numpy
from .json_utils import (
    NumpyJSONEncoder,
    convert_numpy_keys,
    safe_json_dump,
    safe_json_dumps,
)
from .logging import (
    ConsoleFormatter,
    JsonFormatter,
    MetricLogger,
    add_logging_arguments,
    bind_log_context,
    configure_logging,
    configure_logging_from_args,
    experiment_log_files,
    get_log_context,
    get_logger,
    log_context,
    log_metrics,
    parse_log_level,
    reset_log_context,
)

__all__ = [
    "ConsoleFormatter",
    "JsonFormatter",
    "MetricLogger",
    "NumpyJSONEncoder",
    "add_logging_arguments",
    "bind_log_context",
    "configure_logging",
    "configure_logging_from_args",
    "convert_numpy_keys",
    "experiment_log_files",
    "get_log_context",
    "get_logger",
    "load_embedding_array",
    "log_context",
    "log_metrics",
    "parse_log_level",
    "reset_log_context",
    "safe_json_dump",
    "safe_json_dumps",
    "to_numpy",
]

__version__ = "2.1.0"
__author__ = "Diego Vega"
