"""Structured logging and ML metrics utilities for the CompCars project.

Provides a zero-dependency (stdlib-only + existing project JSON encoder) logging
layer tailored for both local development and containerized/GCP deployments
(Cloud Logging & Vertex AI):

- Console formatter with optional contextvars and structured extra fields.
- GCP Cloud Logging-compatible JSON formatter (``timestamp``, ``severity``,
  ``message``, ``logger``, ``module``, ``line``, context, extras, exceptions).
- Context propagation via :mod:`contextvars` (e.g., ``stage``, ``experiment``,
  ``mode``) attached automatically to every emitted record.
- Environment/CLI configuration (``LOG_LEVEL``, ``LOG_FORMAT``, ``LOG_FILE``,
  ``--log-level``, ``--log-format``, ``--log-file``).
- Scoped per-experiment log files (``run.log`` and ``events.jsonl``).
- Structured ML metric logging via :func:`log_metrics` and :class:`MetricLogger`
  (emitting JSONL records to ``metrics.jsonl`` and structured log events).

This module deliberately avoids importing ``torch`` so Stage 2 CPU workflows
remain lightweight.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import logging
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from src.config.defaults import (
    DEFAULT_LOG_FORMAT,
    DEFAULT_LOG_LEVEL,
    LOG_FORMAT_OPTIONS,
    NOISY_LOGGERS,
)
from src.utils.json_utils import NumpyJSONEncoder, convert_numpy_keys

__all__ = [
    "ConsoleFormatter",
    "JsonFormatter",
    "MetricLogger",
    "add_logging_arguments",
    "bind_log_context",
    "configure_logging",
    "configure_logging_from_args",
    "experiment_log_files",
    "get_log_context",
    "get_logger",
    "log_context",
    "log_metrics",
    "parse_log_level",
    "reset_log_context",
]

_LOG_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "compcars_log_context", default=None
)
_ACTIVE_METRIC_LOGGER: contextvars.ContextVar[MetricLogger | None] = (
    contextvars.ContextVar("compcars_active_metric_logger", default=None)
)

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class _SafeLogJSONEncoder(NumpyJSONEncoder):
    """JSON encoder extending ``NumpyJSONEncoder`` with ``str()`` fallback."""

    def default(self, obj: Any) -> Any:
        """Serialize object using ``NumpyJSONEncoder`` or fall back to ``str()``."""
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _extract_extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    """Extract custom ``extra=...`` fields attached to a ``LogRecord``."""
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
    }


def _format_inline_value(value: Any) -> str:
    """Format a structured value compactly for console display."""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{k}={_format_inline_value(v)}" for k, v in value.items())
        return f"{{{inner}}}"
    return str(value)


def get_log_context() -> dict[str, Any]:
    """Return a shallow copy of the currently bound logging context."""
    current = _LOG_CONTEXT.get()
    return dict(current) if current else {}


def bind_log_context(**fields: Any) -> contextvars.Token[dict[str, Any] | None]:
    """Merge non-``None`` key/value pairs into the current logging context.

    Args:
        **fields: Context fields to bind (``None`` values are ignored).

    Returns:
        Token suitable for :func:`reset_log_context`.
    """
    current = get_log_context()
    for key, value in fields.items():
        if value is not None:
            current[key] = value
    return _LOG_CONTEXT.set(current)


def reset_log_context(token: contextvars.Token[dict[str, Any] | None]) -> None:
    """Restore the logging context to its state before ``bind_log_context``."""
    _LOG_CONTEXT.reset(token)


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Temporarily bind context fields for all logs emitted inside the block.

    Args:
        **fields: Context fields to attach while the context manager is active.
    """
    token = bind_log_context(**fields)
    try:
        yield
    finally:
        reset_log_context(token)


class ConsoleFormatter(logging.Formatter):
    """Human-readable console formatter with context and structured extras."""

    def format(self, record: logging.LogRecord) -> str:
        """Format ``record`` as a single aligned line plus optional traceback."""
        timestamp = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        header = f"{timestamp} | {record.levelname:<8} | {record.name}"

        fields: dict[str, Any] = get_log_context()
        extras = _extract_extra_fields(record)
        fields.update(extras)

        message = record.getMessage()
        if fields:
            tags = " ".join(
                f"{key}={_format_inline_value(value)}" for key, value in fields.items()
            )
            line = f"{header} | [{tags}] {message}"
        else:
            line = f"{header} | {message}"

        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


class JsonFormatter(logging.Formatter):
    """GCP Cloud Logging-compatible structured JSON-lines formatter."""

    def format(self, record: logging.LogRecord) -> str:
        """Format ``record`` as a single compact JSON object."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "module": record.module,
            "line": record.lineno,
        }

        ctx = get_log_context()
        if ctx:
            payload.update(ctx)

        extras = _extract_extra_fields(record)
        if extras:
            payload.update(extras)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)

        return json.dumps(
            convert_numpy_keys(payload),
            cls=_SafeLogJSONEncoder,
            separators=(",", ":"),
        )


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped standard library logger."""
    return logging.getLogger(name)


def parse_log_level(level: str | int) -> int:
    """Parse and validate a logging level name or integer value.

    Args:
        level: Level name (e.g., ``"INFO"``, ``"debug"``) or numeric level.

    Returns:
        Numeric ``logging`` level constant.

    Raises:
        ValueError: If ``level`` is not a recognized logging level.
    """
    if isinstance(level, bool):
        raise ValueError(f"Invalid log level: {level!r}")
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        normalized = level.strip().upper()
        mapping = logging.getLevelNamesMapping()
        if normalized in mapping:
            return mapping[normalized]
    raise ValueError(
        f"Invalid log level {level!r}. "
        "Expected one of: DEBUG, INFO, WARNING, ERROR, CRITICAL (or an int)."
    )


def _create_formatter(log_format: str) -> logging.Formatter:
    """Instantiate the formatter for ``log_format``."""
    if log_format == "json":
        return JsonFormatter()
    return ConsoleFormatter()


def _create_file_handler(
    path: str | Path,
    formatter: logging.Formatter,
    level: int,
) -> logging.FileHandler:
    """Create a UTF-8 file handler, creating parent directories if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(file_path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(formatter)
    return handler


def configure_logging(
    level: str | int | None = None,
    log_format: str | None = None,
    log_file: str | Path | None = None,
    json_log_file: str | Path | None = None,
    silence_third_party: bool = True,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the root logger for console or GCP JSON structured logging.

    Precedence for ``level``, ``log_format``, and ``log_file`` is:
    explicit argument -> environment variable (``LOG_LEVEL``, ``LOG_FORMAT``,
    ``LOG_FILE``) -> project default.

    Args:
        level: Log level name or int.
        log_format: Either ``"console"`` or ``"json"``.
        log_file: Optional path to a human-readable text log file.
        json_log_file: Optional path to a JSON-lines log file.
        silence_third_party: When ``True``, cap noisy third-party loggers at
            ``WARNING``.
        stream: Optional output stream for the console handler (defaults to
            ``sys.stderr``).

    Returns:
        Configured root logger.

    Raises:
        ValueError: If ``level`` or ``log_format`` is invalid.
    """
    resolved_level_raw: str | int = (
        level if level is not None else os.environ.get("LOG_LEVEL", DEFAULT_LOG_LEVEL)
    )
    numeric_level = parse_log_level(resolved_level_raw)

    resolved_format = (
        (
            log_format
            if log_format is not None
            else os.environ.get("LOG_FORMAT", DEFAULT_LOG_FORMAT)
        )
        .strip()
        .lower()
    )
    if resolved_format not in LOG_FORMAT_OPTIONS:
        valid = ", ".join(sorted(LOG_FORMAT_OPTIONS))
        raise ValueError(
            f"Invalid log format {resolved_format!r}. Expected one of: {valid}."
        )

    env_log_file = os.environ.get("LOG_FILE")
    resolved_log_file = log_file if log_file is not None else env_log_file

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
        with contextlib.suppress(Exception):
            existing.close()

    root.setLevel(numeric_level)

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(_create_formatter(resolved_format))
    root.addHandler(stream_handler)

    if resolved_log_file:
        root.addHandler(
            _create_file_handler(resolved_log_file, ConsoleFormatter(), numeric_level)
        )

    if json_log_file:
        root.addHandler(
            _create_file_handler(json_log_file, JsonFormatter(), numeric_level)
        )

    if silence_third_party:
        for logger_name in NOISY_LOGGERS:
            logging.getLogger(logger_name).setLevel(logging.WARNING)

    return root


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    """Add standard logging CLI flags to an ``ArgumentParser``."""
    group = parser.add_argument_group("logging")
    group.add_argument(
        "--log-level",
        default=None,
        help="Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL). Env: LOG_LEVEL.",
    )
    group.add_argument(
        "--log-format",
        choices=tuple(sorted(LOG_FORMAT_OPTIONS)),
        default=None,
        help="Log output format ('console' or 'json'). Env: LOG_FORMAT.",
    )
    group.add_argument(
        "--log-file",
        default=None,
        help="Optional path to write console-formatted logs. Env: LOG_FILE.",
    )


def configure_logging_from_args(args: argparse.Namespace) -> logging.Logger:
    """Configure logging using arguments added by :func:`add_logging_arguments`."""
    return configure_logging(
        level=getattr(args, "log_level", None),
        log_format=getattr(args, "log_format", None),
        log_file=getattr(args, "log_file", None),
    )


@contextlib.contextmanager
def experiment_log_files(
    experiment_dir: str | Path,
    *,
    run_log_name: str = "run.log",
    events_log_name: str = "events.jsonl",
    level: int | None = None,
) -> Iterator[dict[str, Path]]:
    """Attach per-experiment ``run.log`` and ``events.jsonl`` handlers.

    Automatically flushes, removes, and closes both handlers on exit (even if an
    exception is raised) to avoid leaking file descriptors across batch runs.

    Args:
        experiment_dir: Directory where log files will be created.
        run_log_name: Filename for human-readable console-format logs.
        events_log_name: Filename for structured JSON-lines logs.
        level: Optional minimum level for the experiment log files (defaults to
            ``logging.INFO`` when root is unset or stricter than ``INFO``).

    Yields:
        Dictionary with ``"run_log"`` and ``"events_log"`` ``Path`` entries.
    """
    exp_dir = Path(experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = exp_dir / run_log_name
    events_log_path = exp_dir / events_log_name

    root = logging.getLogger()
    orig_level = root.level
    if level is not None:
        handler_level = level
    elif orig_level in (
        logging.NOTSET,
        logging.WARNING,
        logging.ERROR,
        logging.CRITICAL,
    ):
        handler_level = logging.INFO
    else:
        handler_level = orig_level

    run_handler = _create_file_handler(run_log_path, ConsoleFormatter(), handler_level)
    events_handler = _create_file_handler(
        events_log_path, JsonFormatter(), handler_level
    )

    if orig_level == logging.NOTSET or orig_level > handler_level:
        root.setLevel(handler_level)
    root.addHandler(run_handler)
    root.addHandler(events_handler)
    try:
        yield {"run_log": run_log_path, "events_log": events_log_path}
    finally:
        for handler in (run_handler, events_handler):
            with contextlib.suppress(Exception):
                handler.flush()
            root.removeHandler(handler)
            with contextlib.suppress(Exception):
                handler.close()
        root.setLevel(orig_level)


def _format_metrics_message(
    metrics: Mapping[str, Any],
    *,
    epoch: int | None = None,
    step: int | None = None,
    phase: str | None = None,
    prefix: str = "",
) -> str:
    """Build a readable summary string for structured metric logs."""
    header_parts: list[str] = []
    if prefix:
        header_parts.append(prefix)
    if phase:
        header_parts.append(f"[{phase}]")
    if epoch is not None:
        header_parts.append(f"epoch={epoch}")
    if step is not None:
        header_parts.append(f"step={step}")

    metric_parts = [f"{k}={_format_inline_value(v)}" for k, v in metrics.items()]
    header = " ".join(header_parts) if header_parts else "metrics"
    return f"{header}: {', '.join(metric_parts)}" if metric_parts else header


def log_metrics(
    metrics: Mapping[str, Any],
    *,
    step: int | None = None,
    epoch: int | None = None,
    phase: str | None = None,
    prefix: str = "",
    logger: logging.Logger | None = None,
    _emit_to_active: bool = True,
) -> dict[str, Any]:
    """Emit structured ML metrics through the logging subsystem.

    When a :class:`MetricLogger` context manager is active, also appends the
    emitted record to its ``metrics.jsonl`` file automatically.

    Args:
        metrics: Mapping of metric names to numeric/serializable values.
        step: Optional global step counter.
        epoch: Optional 1-indexed epoch number.
        phase: Optional phase identifier (e.g., ``"train"``, ``"reduction/umap"``).
        prefix: Optional human-readable message prefix.
        logger: Optional target logger (defaults to ``src.utils.logging`` logger).
        _emit_to_active: Internal guard preventing duplicate writes when called
            from :meth:`MetricLogger.log_metrics`.

    Returns:
        Structured record dictionary emitted to the logger.
    """
    target_logger = logger if logger is not None else get_logger(__name__)
    metrics_dict = dict(metrics)
    extra: dict[str, Any] = {
        "event": "metric",
        "metrics": metrics_dict,
    }
    if step is not None:
        extra["step"] = step
    if epoch is not None:
        extra["epoch"] = epoch
    if phase is not None:
        extra["phase"] = phase

    message = _format_metrics_message(
        metrics_dict, epoch=epoch, step=step, phase=phase, prefix=prefix
    )
    target_logger.info(message, extra=extra)
    record = {
        "timestamp": _utc_now_iso(),
        **get_log_context(),
        **extra,
    }
    if _emit_to_active:
        active = _ACTIVE_METRIC_LOGGER.get()
        if active is not None:
            active._append_jsonl(record)
            active._write_tensorboard_scalars(record)
            active._write_mlflow_metrics(record)
    return record


def _flatten_mlflow_params(
    params: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, str]:
    """Flatten nested parameter dicts into MLflow-compatible string values."""
    flattened: dict[str, str] = {}
    for key, value in params.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_mlflow_params(value, prefix=full_key))
        else:
            raw = (
                json.dumps(value, cls=_SafeLogJSONEncoder)
                if isinstance(value, (list, tuple))
                else str(value)
            )
            flattened[full_key] = raw[:500]
    return flattened


class MetricLogger:
    """Structured ML logger writing JSONL, optional TensorBoard, and MLflow.

    Can be used as a context manager to automatically capture module-level
    :func:`log_metrics` calls emitted inside the block.
    """

    def __init__(
        self,
        metrics_path: str | Path | None = None,
        *,
        logger: logging.Logger | None = None,
        tensorboard_dir: str | Path | None = None,
        mlflow_tracking_uri: str | Path | None = None,
        mlflow_experiment_name: str | None = None,
        mlflow_run_name: str | None = None,
        mlflow_nested: bool = False,
        mlflow_tags: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the metric logger.

        Args:
            metrics_path: Optional path to append structured JSONL records.
            logger: Optional logger used to emit events to standard handlers.
            tensorboard_dir: Optional directory for TensorBoard event files
                (defaults to ``AIP_TENSORBOARD_LOG_DIR`` env var when unset).
            mlflow_tracking_uri: Optional MLflow tracking URI (defaults to
                ``MLFLOW_TRACKING_URI`` env var when unset).
            mlflow_experiment_name: Optional MLflow experiment name (defaults
                to ``MLFLOW_EXPERIMENT_NAME`` or ``"compcars"``).
            mlflow_run_name: Optional MLflow run name.
            mlflow_nested: Whether to open a nested MLflow child run (useful
                for Optuna HPO trials).
            mlflow_tags: Optional tags attached to the MLflow run.
        """
        self.metrics_path = Path(metrics_path) if metrics_path is not None else None
        self._logger = logger if logger is not None else get_logger(__name__)
        raw_tb_dir = (
            tensorboard_dir
            if tensorboard_dir is not None
            else os.environ.get("AIP_TENSORBOARD_LOG_DIR")
        )
        self.tensorboard_dir = Path(raw_tb_dir) if raw_tb_dir else None
        self._tb_writer: Any = None
        self._tb_unavailable = False

        raw_mlflow_uri = (
            str(mlflow_tracking_uri)
            if mlflow_tracking_uri is not None
            else os.environ.get("MLFLOW_TRACKING_URI")
        )
        self.mlflow_tracking_uri: str | None = (
            raw_mlflow_uri.strip()
            if raw_mlflow_uri and raw_mlflow_uri.strip()
            else None
        )
        self.mlflow_experiment_name: str = (
            mlflow_experiment_name
            if mlflow_experiment_name is not None
            else os.environ.get("MLFLOW_EXPERIMENT_NAME", "compcars")
        )
        self.mlflow_run_name = mlflow_run_name
        self.mlflow_nested = bool(mlflow_nested)
        self.mlflow_tags = (
            {str(k): str(v) for k, v in mlflow_tags.items()}
            if mlflow_tags is not None
            else {}
        )
        self._mlflow_module: Any = None
        self._mlflow_run: Any = None
        self._mlflow_unavailable = False
        self._ctx_tokens: list[contextvars.Token[MetricLogger | None]] = []

    def _get_tb_writer(self) -> Any:
        """Lazily construct a TensorBoard ``SummaryWriter`` if available."""
        if self.tensorboard_dir is None or self._tb_unavailable:
            return None
        if self._tb_writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
            except Exception as exc:
                self._tb_unavailable = True
                self._logger.debug(
                    "TensorBoard logging disabled (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                return None
        return self._tb_writer

    def _write_tensorboard_scalars(self, record: Mapping[str, Any]) -> None:
        """Emit numeric metric entries from ``record`` to TensorBoard."""
        writer = self._get_tb_writer()
        if writer is None:
            return
        metrics = record.get("metrics")
        if not isinstance(metrics, Mapping):
            return
        phase = record.get("phase")
        global_step = record.get("step")
        if global_step is None:
            global_step = record.get("epoch", 0)
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            tag = f"{phase}/{key}" if phase else str(key)
            writer.add_scalar(tag, float(value), int(global_step))

    def log_embeddings(
        self,
        embeddings: Any,
        *,
        metadata: Sequence[Any] | None = None,
        tag: str = "embeddings",
        global_step: int = 0,
    ) -> bool:
        """Write an embedding matrix to TensorBoard's Embedding Projector.

        Args:
            embeddings: 2-D tensor or array-like of shape ``(N, D)``.
            metadata: Optional per-sample label strings aligned with rows.
            tag: TensorBoard projector tag name.
            global_step: Step index associated with the embedding snapshot.

        Returns:
            ``True`` when written to TensorBoard, ``False`` if unavailable or
            if logging fails.
        """
        writer = self._get_tb_writer()
        if writer is None:
            return False
        try:
            import numpy as np

            raw = (
                embeddings.detach().cpu().numpy()
                if hasattr(embeddings, "detach")
                else embeddings
            )
            mat = np.asarray(raw, dtype=np.float32)
            if mat.ndim != 2 or mat.shape[0] == 0:
                self._logger.debug(
                    "Skipping TensorBoard embedding log: "
                    "expected 2-D non-empty array, got %s",
                    mat.shape,
                )
                return False
            meta_list = (
                [str(item) for item in metadata] if metadata is not None else None
            )
            writer.add_embedding(
                mat,
                metadata=meta_list,
                tag=tag,
                global_step=int(global_step),
            )
            return True
        except Exception as exc:
            self._logger.debug(
                "TensorBoard embedding logging skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return False

    def _ensure_mlflow_run(self) -> Any:
        """Lazily initialize an MLflow run when ``mlflow_tracking_uri`` is set."""
        if self.mlflow_tracking_uri is None or self._mlflow_unavailable:
            return None
        if self._mlflow_run is not None:
            return self._mlflow_module
        try:
            import mlflow

            if not self.mlflow_nested and mlflow.active_run() is not None:
                with contextlib.suppress(Exception):
                    mlflow.end_run()
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            if self.mlflow_tracking_uri.startswith("sqlite:///"):
                db_path = Path(self.mlflow_tracking_uri.removeprefix("sqlite:///"))
                existing_exp = mlflow.get_experiment_by_name(
                    self.mlflow_experiment_name
                )
                if existing_exp is None:
                    artifact_dir = (db_path.parent / "mlartifacts").resolve()
                    artifact_dir.mkdir(parents=True, exist_ok=True)
                    mlflow.create_experiment(
                        self.mlflow_experiment_name,
                        artifact_location=artifact_dir.as_uri(),
                    )
            mlflow.set_experiment(self.mlflow_experiment_name)
            run_name = self.mlflow_run_name or get_log_context().get("experiment")
            self._mlflow_run = mlflow.start_run(
                run_name=str(run_name) if run_name else None,
                nested=self.mlflow_nested,
                tags=self.mlflow_tags or None,
            )
            self._mlflow_module = mlflow
            return mlflow
        except Exception as exc:
            self._mlflow_unavailable = True
            self._logger.debug(
                "MLflow logging disabled (%s): %s",
                type(exc).__name__,
                exc,
            )
            return None

    def _write_mlflow_metrics(self, record: Mapping[str, Any]) -> None:
        """Emit numeric metric entries from ``record`` to MLflow."""
        mlflow = self._ensure_mlflow_run()
        if mlflow is None:
            return
        metrics = record.get("metrics") or record.get("summary")
        if not isinstance(metrics, Mapping):
            return
        phase = record.get("phase")
        global_step = record.get("step")
        if global_step is None:
            global_step = record.get("epoch", 0)
        numeric_metrics: dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            tag = f"{phase}/{key}" if phase else str(key)
            numeric_metrics[tag.replace("@", "_at_")] = float(value)
        if numeric_metrics:
            try:
                mlflow.log_metrics(numeric_metrics, step=int(global_step))
            except Exception as exc:
                self._logger.debug(
                    "MLflow metric logging skipped (%s): %s",
                    type(exc).__name__,
                    exc,
                )

    def _write_mlflow_params(self, params: Mapping[str, Any]) -> None:
        """Emit flattened hyperparameters to MLflow."""
        mlflow = self._ensure_mlflow_run()
        if mlflow is None:
            return
        flat = _flatten_mlflow_params(params)
        if not flat:
            return
        try:
            mlflow.log_params(flat)
        except Exception as exc:
            self._logger.debug(
                "MLflow param logging skipped (%s): %s",
                type(exc).__name__,
                exc,
            )

    def log_artifact(
        self,
        local_path: str | Path,
        *,
        artifact_path: str | None = None,
    ) -> bool:
        """Register a local file or directory as an MLflow artifact.

        Args:
            local_path: File or directory path to upload.
            artifact_path: Optional subdirectory inside the MLflow run.

        Returns:
            ``True`` when logged to MLflow, ``False`` otherwise.
        """
        mlflow = self._ensure_mlflow_run()
        if mlflow is None:
            return False
        path = Path(local_path)
        if not path.exists():
            return False
        try:
            if path.is_dir():
                mlflow.log_artifacts(str(path), artifact_path=artifact_path)
            else:
                mlflow.log_artifact(str(path), artifact_path=artifact_path)
            return True
        except Exception as exc:
            self._logger.debug(
                "MLflow artifact logging skipped (%s): %s",
                type(exc).__name__,
                exc,
            )
            return False

    def close(self) -> None:
        """Flush and close optional TensorBoard and MLflow sinks."""
        if self._tb_writer is not None:
            with contextlib.suppress(Exception):
                self._tb_writer.flush()
            with contextlib.suppress(Exception):
                self._tb_writer.close()
            self._tb_writer = None
        if self._mlflow_run is not None and self._mlflow_module is not None:
            with contextlib.suppress(Exception):
                self._mlflow_module.end_run()
            self._mlflow_run = None
            self._mlflow_module = None

    def __enter__(self) -> MetricLogger:
        """Activate this metric logger for nested :func:`log_metrics` calls."""
        self._ctx_tokens.append(_ACTIVE_METRIC_LOGGER.set(self))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Flush optional sinks and restore the previously active logger."""
        self.close()
        if self._ctx_tokens:
            _ACTIVE_METRIC_LOGGER.reset(self._ctx_tokens.pop())

    def _append_jsonl(self, payload: dict[str, Any]) -> None:
        """Append a single JSON object line to ``self.metrics_path``."""
        if self.metrics_path is None:
            return
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            convert_numpy_keys(payload),
            cls=_SafeLogJSONEncoder,
            separators=(",", ":"),
        )
        with open(self.metrics_path, "a", encoding="utf-8") as file_handle:
            file_handle.write(f"{line}\n")

    def log_metrics(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int | None = None,
        epoch: int | None = None,
        phase: str | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Log a metric event to both the logger and ``metrics.jsonl``."""
        record = log_metrics(
            metrics,
            step=step,
            epoch=epoch,
            phase=phase,
            prefix=prefix,
            logger=self._logger,
            _emit_to_active=False,
        )
        self._append_jsonl(record)
        self._write_tensorboard_scalars(record)
        self._write_mlflow_metrics(record)
        return record

    def log_hyperparams(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Log experiment hyperparameters to logger, JSONL, and optional MLflow."""
        params_dict = dict(params)
        extra: dict[str, Any] = {
            "event": "hyperparams",
            "hyperparams": params_dict,
        }
        self._logger.info(
            "Recorded hyperparameters (%d keys)",
            len(params_dict),
            extra=extra,
        )
        record = {
            "timestamp": _utc_now_iso(),
            **get_log_context(),
            **extra,
        }
        self._append_jsonl(record)
        self._write_mlflow_params(params_dict)
        return record

    def log_summary(self, summary: Mapping[str, Any]) -> dict[str, Any]:
        """Log final experiment summary metrics to logger, JSONL, and MLflow."""
        summary_dict = dict(summary)
        extra: dict[str, Any] = {
            "event": "summary",
            "summary": summary_dict,
        }
        message = _format_metrics_message(summary_dict, prefix="summary")
        self._logger.info(message, extra=extra)
        record = {
            "timestamp": _utc_now_iso(),
            **get_log_context(),
            **extra,
        }
        self._append_jsonl(record)
        self._write_mlflow_metrics(record)
        return record
