"""Unit tests for ``src.utils.logging``."""

from __future__ import annotations

import argparse
import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from src.config.defaults import NOISY_LOGGERS
from src.utils.logging import (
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


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
    """Snapshot and restore root logger and third-party logger levels."""
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    orig_third_party = {name: logging.getLogger(name).level for name in NOISY_LOGGERS}
    yield
    for handler in list(root.handlers):
        root.removeHandler(handler)
        if handler not in orig_handlers:
            handler.close()
    for handler in orig_handlers:
        root.addHandler(handler)
    root.setLevel(orig_level)
    for name, level in orig_third_party.items():
        logging.getLogger(name).setLevel(level)


def _make_record(
    message: str = "hello",
    *,
    level: int = logging.INFO,
    name: str = "src.test",
    extra: dict[str, object] | None = None,
    exc_info: bool = False,
) -> logging.LogRecord:
    """Create a ``LogRecord`` with optional extras and exception info."""
    record_exc = None
    if exc_info:
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            import sys

            record_exc = sys.exc_info()

    record = logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=42,
        msg=message,
        args=(),
        exc_info=record_exc,
    )
    if extra:
        for key, value in extra.items():
            setattr(record, key, value)
    return record


class TestLogLevelsAndContext:
    """Verify level parsing and ``contextvars`` propagation."""

    @pytest.mark.unit
    def test_parse_log_level(self) -> None:
        """Accepts valid names (case-insensitive) and ints; rejects invalid input."""
        assert parse_log_level("info") == logging.INFO
        assert parse_log_level("DEBUG") == logging.DEBUG
        assert parse_log_level(" warning ") == logging.WARNING
        assert parse_log_level(logging.ERROR) == logging.ERROR

        with pytest.raises(ValueError, match="Invalid log level"):
            parse_log_level("VERBOSE")
        with pytest.raises(ValueError, match="Invalid log level"):
            parse_log_level(True)

    @pytest.mark.unit
    def test_bind_reset_and_nested_log_context(self) -> None:
        """Nested context blocks merge, ignore ``None``, and restore on exception."""
        assert get_log_context() == {}
        token = bind_log_context(stage="training", ignored=None)
        try:
            assert get_log_context() == {"stage": "training"}
            with log_context(experiment="exp1", mode="full"):
                assert get_log_context() == {
                    "stage": "training",
                    "experiment": "exp1",
                    "mode": "full",
                }
            assert get_log_context() == {"stage": "training"}

            with (
                pytest.raises(RuntimeError, match="ctx-err"),
                log_context(experiment="exp_fail"),
            ):
                assert get_log_context()["experiment"] == "exp_fail"
                raise RuntimeError("ctx-err")
            assert get_log_context() == {"stage": "training"}
        finally:
            reset_log_context(token)
        assert get_log_context() == {}


class TestFormatters:
    """Verify console and GCP Cloud Logging JSON formatters."""

    @pytest.mark.unit
    def test_console_formatter_plain_context_and_exception(self) -> None:
        """Formats plain lines, inline context/extras, and tracebacks."""
        fmt = ConsoleFormatter()
        plain = fmt.format(_make_record("plain msg"))
        assert "| INFO     | src.test | plain msg" in plain
        assert "[" not in plain

        with log_context(stage="clustering"):
            rich = fmt.format(
                _make_record(
                    "scored",
                    extra={"metrics": {"ari": np.float32(0.81234)}, "epoch": 2},
                )
            )
        assert "stage=clustering" in rich
        assert "epoch=2" in rich
        assert "metrics={ari=0.81234" in rich or "ari=" in rich

        with_exc = fmt.format(
            _make_record("failed", level=logging.ERROR, exc_info=True)
        )
        assert "RuntimeError: boom" in with_exc

        rec = _make_record("with stack")
        rec.stack_info = "Stack (most recent call last):"
        assert "Stack (most recent call last):" in fmt.format(rec)

    @pytest.mark.unit
    def test_json_formatter_gcp_fields_and_numpy(self) -> None:
        """Emits GCP Cloud Logging JSON fields and encodes NumPy/Path/exceptions."""
        fmt = JsonFormatter()
        with log_context(stage="training", experiment="clip_run"):
            raw = fmt.format(
                _make_record(
                    "epoch done",
                    extra={
                        "event": "metric",
                        "score": np.float64(0.95),
                        "count": np.int64(12),
                        "arr": np.array([1, 2]),
                        "path": Path("/tmp/out"),
                    },
                    exc_info=True,
                )
            )
        data = json.loads(raw)
        for key in ("timestamp", "severity", "message", "logger", "module", "line"):
            assert key in data
        assert data["severity"] == "INFO"
        assert data["message"] == "epoch done"
        assert data["stage"] == "training"
        assert data["experiment"] == "clip_run"
        assert data["event"] == "metric"
        assert data["score"] == pytest.approx(0.95)
        assert data["count"] == 12
        assert data["arr"] == [1, 2]
        assert data["path"] == "/tmp/out"
        assert "RuntimeError: boom" in data["exception"]

        rec = _make_record("stack json")
        rec.stack_info = "Stack frame"
        assert json.loads(fmt.format(rec))["stack_info"] == "Stack frame"


class TestConfigureAndFiles:
    """Verify global logging configuration, CLI flags, and experiment log files."""

    @pytest.mark.unit
    def test_configure_logging_env_overrides_and_idempotence(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Respects env vars, explicit overrides, file handlers, and silencing."""
        log_file = tmp_path / "logs" / "app.log"
        json_file = tmp_path / "logs" / "app.jsonl"
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("LOG_FORMAT", "json")
        monkeypatch.setenv("LOG_FILE", str(log_file))

        stream = io.StringIO()
        root = configure_logging(stream=stream, json_log_file=json_file)
        assert root.level == logging.DEBUG
        assert len(root.handlers) == 3

        test_logger = get_logger("src.sample")
        test_logger.debug("debug line")

        assert json.loads(stream.getvalue().strip())["severity"] == "DEBUG"
        assert "debug line" in log_file.read_text(encoding="utf-8")
        assert json.loads(json_file.read_text(encoding="utf-8").strip())["message"] == (
            "debug line"
        )
        for name in NOISY_LOGGERS:
            assert logging.getLogger(name).level == logging.WARNING

        # Reconfiguring replaces handlers without duplicating them
        stream2 = io.StringIO()
        root2 = configure_logging(
            level="INFO",
            log_format="console",
            log_file="",
            silence_third_party=False,
            stream=stream2,
        )
        assert len(root2.handlers) == 1
        assert root2.level == logging.INFO

        with pytest.raises(ValueError, match="Invalid log format"):
            configure_logging(log_format="xml")

    @pytest.mark.unit
    def test_cli_arguments_helper(self, tmp_path: Path) -> None:
        """``add_logging_arguments`` wires directly into ``configure_logging``."""
        parser = argparse.ArgumentParser()
        add_logging_arguments(parser)
        log_file = tmp_path / "cli.log"
        args = parser.parse_args(
            [
                "--log-level",
                "WARNING",
                "--log-format",
                "json",
                "--log-file",
                str(log_file),
            ]
        )
        root = configure_logging_from_args(args)
        assert root.level == logging.WARNING
        get_logger("src.cli").warning("cli warning")
        assert "cli warning" in log_file.read_text(encoding="utf-8")

    @pytest.mark.unit
    def test_experiment_log_files_cleanup_on_exit_and_error(
        self, tmp_path: Path
    ) -> None:
        """Writes ``run.log`` + ``events.jsonl`` and detaches handlers cleanly."""
        root = configure_logging(stream=io.StringIO())
        baseline_count = len(root.handlers)

        exp_dir = tmp_path / "exp_ok"
        with (
            log_context(stage="training", experiment="ok"),
            experiment_log_files(exp_dir) as paths,
        ):
            assert len(root.handlers) == baseline_count + 2
            get_logger("src.exp").info("inside experiment")

        assert len(root.handlers) == baseline_count
        assert "inside experiment" in paths["run_log"].read_text(encoding="utf-8")
        event = json.loads(paths["events_log"].read_text(encoding="utf-8").strip())
        assert event["stage"] == "training"
        assert event["experiment"] == "ok"
        assert event["message"] == "inside experiment"

        err_dir = tmp_path / "exp_err"
        with (
            pytest.raises(ValueError, match="boom"),
            experiment_log_files(err_dir),
        ):
            get_logger("src.exp").error("before crash")
            raise ValueError("boom")
        assert len(root.handlers) == baseline_count
        assert "before crash" in (err_dir / "run.log").read_text(encoding="utf-8")


class TestMetricLogger:
    """Verify structured ML metrics logging."""

    @pytest.mark.unit
    def test_log_metrics_and_metric_logger_jsonl(self, tmp_path: Path) -> None:
        """Emits structured metric, hyperparam, and summary events to JSONL."""
        stream = io.StringIO()
        configure_logging(log_format="json", stream=stream)
        metrics_path = tmp_path / "metrics.jsonl"

        emitted = log_metrics(
            {"loss": 0.5}, step=10, epoch=1, phase="train", prefix="E1"
        )
        assert emitted["event"] == "metric"
        assert emitted["step"] == 10
        assert emitted["epoch"] == 1
        assert emitted["phase"] == "train"

        ml = MetricLogger(metrics_path, logger=get_logger("src.metrics"))
        with log_context(stage="training", experiment="demo"):
            ml.log_hyperparams({"lr": 1e-4, "path": Path("cfg.yaml")})
            ml.log_metrics(
                {"train_loss": np.float32(0.42), "val_acc": 88.5},
                epoch=2,
                step=20,
                phase="train",
            )
            ml.log_summary({"best_acc": 90.1})

        lines = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
        ]
        assert [row["event"] for row in lines] == ["hyperparams", "metric", "summary"]
        assert lines[0]["hyperparams"]["path"] == "cfg.yaml"
        assert lines[1]["metrics"]["train_loss"] == pytest.approx(0.42, rel=1e-5)
        assert lines[1]["experiment"] == "demo"
        assert lines[2]["summary"]["best_acc"] == pytest.approx(90.1)

        # MetricLogger without a file path still logs cleanly
        MetricLogger().log_metrics({"x": 1.0})

    @pytest.mark.unit
    def test_metric_logger_tensorboard_sink_and_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Emits scalars to SummaryWriter when available and degrades gracefully."""
        import sys
        import types

        scalars: list[tuple[str, float, int]] = []
        closed = {"flushed": False, "closed": False}

        class _FakeWriter:
            def __init__(self, log_dir: str) -> None:
                self.log_dir = log_dir

            def add_scalar(self, tag: str, value: float, step: int) -> None:
                scalars.append((tag, value, step))

            def flush(self) -> None:
                closed["flushed"] = True

            def close(self) -> None:
                closed["closed"] = True

        fake_tb = types.SimpleNamespace(SummaryWriter=_FakeWriter)
        monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_tb)

        tb_dir = tmp_path / "tb"
        with MetricLogger(tmp_path / "m.jsonl", tensorboard_dir=tb_dir) as ml:
            ml.log_metrics({"loss": 0.5, "skip_bool": True}, epoch=3, phase="train")
            log_metrics({"val_loss": 0.4}, step=9, phase="val")

        assert ("train/loss", 0.5, 3) in scalars
        assert ("val/val_loss", 0.4, 9) in scalars
        assert all("skip_bool" not in tag for tag, _, _ in scalars)
        assert closed["flushed"] is True
        assert closed["closed"] is True

        # Graceful fallback when SummaryWriter import fails
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise ImportError("no tensorboard")

        monkeypatch.setitem(
            sys.modules,
            "torch.utils.tensorboard",
            types.SimpleNamespace(SummaryWriter=_boom),
        )
        with MetricLogger(tensorboard_dir=tmp_path / "tb2") as ml2:
            ml2.log_metrics({"loss": 0.1}, epoch=1)
        assert ml2._tb_unavailable is True
