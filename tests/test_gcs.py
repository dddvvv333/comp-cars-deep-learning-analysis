"""Unit tests for src.utils.gcs runtime helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.utils.gcs import (
    _main,
    build_gcs_rsync_command,
    gcs_uri_to_fuse_path,
    is_gcs_uri,
    parse_gcs_uri,
    resolve_vertex_ai_env,
    sync_from_gcs,
    sync_to_gcs,
)


class TestGcsUriHelpers:
    """Tests for URI inspection, parsing, and FUSE path mapping."""

    def test_is_gcs_uri(self) -> None:
        """Detects gs:// URIs and rejects local paths."""
        assert is_gcs_uri("gs://my-bucket") is True
        assert is_gcs_uri("gs://my-bucket/path/to/dir") is True
        assert is_gcs_uri("/workspace/data") is False
        assert is_gcs_uri(Path("/workspace/data")) is False

    def test_parse_gcs_uri_valid(self) -> None:
        """Splits bucket name and stripped object prefix."""
        assert parse_gcs_uri("gs://my-bucket") == ("my-bucket", "")
        assert parse_gcs_uri("gs://my-bucket/") == ("my-bucket", "")
        assert parse_gcs_uri("gs://my-bucket/a/b/c/") == ("my-bucket", "a/b/c")

    @pytest.mark.parametrize(
        "bad_uri",
        ["", "/local/path", "s3://bucket/key", "gs://", "gs:///leading-slash"],
    )
    def test_parse_gcs_uri_invalid(self, bad_uri: str) -> None:
        """Raises ValueError for malformed GCS URIs."""
        with pytest.raises(ValueError):
            parse_gcs_uri(bad_uri)

    def test_gcs_uri_to_fuse_path(self) -> None:
        """Maps GCS URIs to /gcs/<bucket>/<prefix> mount paths."""
        assert gcs_uri_to_fuse_path("gs://data-bucket") == Path("/gcs/data-bucket")
        assert gcs_uri_to_fuse_path("gs://data-bucket/compcars/dataset.csv") == Path(
            "/gcs/data-bucket/compcars/dataset.csv"
        )
        assert gcs_uri_to_fuse_path(
            "gs://data-bucket/sub", mount_root="/mnt/gcs"
        ) == Path("/mnt/gcs/data-bucket/sub")


class TestVertexAiEnv:
    """Tests for reading standard Vertex AI environment variables."""

    def test_resolve_vertex_ai_env(self) -> None:
        """Returns configured Vertex AI vars and None for missing/empty ones."""
        env = {
            "AIP_MODEL_DIR": "gs://bucket/model",
            "AIP_CHECKPOINT_DIR": "",
            "CLOUD_ML_JOB_ID": "job-123",
        }
        resolved = resolve_vertex_ai_env(env)
        assert resolved["AIP_MODEL_DIR"] == "gs://bucket/model"
        assert resolved["AIP_CHECKPOINT_DIR"] is None
        assert resolved["CLOUD_ML_JOB_ID"] == "job-123"
        assert resolved["AIP_TENSORBOARD_LOG_DIR"] is None
        assert resolved["AIP_TRAINING_DATA_URI"] is None
        assert resolved["AIP_CLUSTER_SPEC"] is None


class TestGcsRsyncAndSync:
    """Tests for rsync command construction and sync wrappers."""

    def test_build_command_prefers_gcloud(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prefers gcloud storage rsync when gcloud is present."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else "/usr/bin/gsutil",
        )
        cmd = build_gcs_rsync_command(
            "gs://bucket/in", "/tmp/out", delete_unmatched=True
        )
        assert cmd == [
            "gcloud",
            "storage",
            "rsync",
            "-r",
            "--delete-unmatched-destination-objects",
            "gs://bucket/in",
            "/tmp/out",
        ]

    def test_build_command_falls_back_to_gsutil(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Falls back to gsutil when gcloud is missing."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gsutil" if name == "gsutil" else None,
        )
        cmd = build_gcs_rsync_command(
            "/tmp/in", "gs://bucket/out", delete_unmatched=True
        )
        assert cmd == ["gsutil", "-m", "rsync", "-r", "-d", "/tmp/in", "gs://bucket/out"]

    def test_build_command_missing_clis_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Raises RuntimeError when neither gcloud nor gsutil is installed."""
        monkeypatch.setattr("src.utils.gcs.shutil.which", lambda _name: None)
        with pytest.raises(RuntimeError, match="gcloud"):
            build_gcs_rsync_command("gs://bucket/in", "/tmp/out")

    def test_sync_from_gcs_dry_run_does_not_create_or_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dry-run returns the command without creating directories or executing."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        )
        mock_run = MagicMock()
        monkeypatch.setattr("src.utils.gcs.subprocess.run", mock_run)

        target = tmp_path / "downloaded"
        cmd = sync_from_gcs("gs://bucket/data", target, dry_run=True)

        assert cmd[0:4] == ["gcloud", "storage", "rsync", "-r"]
        assert not target.exists()
        mock_run.assert_not_called()

    def test_sync_from_gcs_executes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Creates destination directory and invokes subprocess.run."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        )
        mock_run = MagicMock()
        monkeypatch.setattr("src.utils.gcs.subprocess.run", mock_run)

        target = tmp_path / "downloaded"
        cmd = sync_from_gcs("gs://bucket/data", target)

        assert target.is_dir()
        mock_run.assert_called_once_with(cmd, check=True)

    def test_sync_to_gcs_missing_dir_raises(self, tmp_path: Path) -> None:
        """Raises FileNotFoundError when local source directory is absent."""
        with pytest.raises(FileNotFoundError):
            sync_to_gcs(tmp_path / "does-not-exist", "gs://bucket/out")

    def test_sync_to_gcs_dry_run_and_execute(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Supports dry-run and real upload execution."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        )
        mock_run = MagicMock()
        monkeypatch.setattr("src.utils.gcs.subprocess.run", mock_run)

        src_dir = tmp_path / "outputs"
        src_dir.mkdir()

        cmd_dry = sync_to_gcs(src_dir, "gs://bucket/out", dry_run=True)
        assert cmd_dry[-2:] == [str(src_dir), "gs://bucket/out"]
        mock_run.assert_not_called()

        cmd_real = sync_to_gcs(src_dir, "gs://bucket/out")
        mock_run.assert_called_once_with(cmd_real, check=True)

    def test_sync_propagates_subprocess_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Propagates CalledProcessError when rsync fails."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        )

        def _fail(*_args: object, **_kwargs: object) -> None:
            raise subprocess.CalledProcessError(1, "gcloud")

        monkeypatch.setattr("src.utils.gcs.subprocess.run", _fail)
        with pytest.raises(subprocess.CalledProcessError):
            sync_from_gcs("gs://bucket/data", tmp_path / "dest")

    def test_cli_main_download_and_upload_dry_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Invokes CLI download and upload subcommands cleanly in dry-run mode."""
        monkeypatch.setattr(
            "src.utils.gcs.shutil.which",
            lambda name: "/usr/bin/gcloud" if name == "gcloud" else None,
        )
        src_dir = tmp_path / "out"
        src_dir.mkdir()

        assert (
            _main(
                [
                    "download",
                    "gs://bucket/data",
                    str(tmp_path / "dl"),
                    "--dry-run",
                ]
            )
            == 0
        )
        assert _main(["upload", str(src_dir), "gs://bucket/out", "--dry-run"]) == 0
