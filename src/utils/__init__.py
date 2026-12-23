"""Utility package for the CompCars project.

Exports pure I/O, array conversion, JSON serialization, logging, and GCS
runtime helpers.
"""

from __future__ import annotations

from .gcs import (
    gcs_uri_to_fuse_path,
    is_gcs_uri,
    parse_gcs_uri,
    resolve_vertex_ai_env,
    stage_dataset_to_local,
    sync_from_gcs,
    sync_to_gcs,
)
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
from .reproducibility import (
    collect_run_metadata,
    make_dataloader_worker_init_fn,
    make_torch_generator,
    seed_everything,
)

__all__ = [
    "ConsoleFormatter",
    "JsonFormatter",
    "MetricLogger",
    "NumpyJSONEncoder",
    "add_logging_arguments",
    "bind_log_context",
    "collect_run_metadata",
    "configure_logging",
    "configure_logging_from_args",
    "convert_numpy_keys",
    "experiment_log_files",
    "gcs_uri_to_fuse_path",
    "get_log_context",
    "get_logger",
    "is_gcs_uri",
    "load_embedding_array",
    "log_context",
    "log_metrics",
    "make_dataloader_worker_init_fn",
    "make_torch_generator",
    "parse_gcs_uri",
    "parse_log_level",
    "reset_log_context",
    "resolve_vertex_ai_env",
    "safe_json_dump",
    "safe_json_dumps",
    "seed_everything",
    "stage_dataset_to_local",
    "sync_from_gcs",
    "sync_to_gcs",
    "to_numpy",
]

__version__ = "3.1.0"
__author__ = "Diego Vega"
