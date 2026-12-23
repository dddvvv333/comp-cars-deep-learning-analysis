"""Google Cloud Storage and Vertex AI runtime helpers.

Provides lightweight, zero-dependency utilities for parsing GCS URIs, mapping
URIs to Vertex AI Cloud Storage FUSE mount paths (``/gcs/...``), reading
standard Vertex AI environment variables, and syncing directories to or from
GCS via ``gcloud storage rsync`` (with ``gsutil`` fallback).

Can also be invoked as a module from container entrypoints::

    python -m src.utils.gcs download gs://bucket/data /workspace/data
    python -m src.utils.gcs upload /workspace/output gs://bucket/output
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from .logging import add_logging_arguments, configure_logging_from_args, get_logger

logger = get_logger(__name__)

GCS_PREFIX = "gs://"
DEFAULT_GCS_FUSE_ROOT = Path("/gcs")

VERTEX_AI_ENV_KEYS: tuple[str, ...] = (
    "AIP_MODEL_DIR",
    "AIP_CHECKPOINT_DIR",
    "AIP_TENSORBOARD_LOG_DIR",
    "AIP_TRAINING_DATA_URI",
    "CLOUD_ML_JOB_ID",
    "AIP_CLUSTER_SPEC",
)


def is_gcs_uri(path: str | Path) -> bool:
    """Return whether ``path`` is a Google Cloud Storage URI (``gs://...``).

    Args:
        path: Local path or URI string to check.

    Returns:
        ``True`` if the string representation starts with ``gs://``.
    """
    return str(path).startswith(GCS_PREFIX)


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Split a GCS URI into ``(bucket, object_path)``.

    Args:
        uri: GCS URI such as ``gs://my-bucket/path/to/dir``.

    Returns:
        Tuple of ``(bucket_name, object_prefix)`` where ``object_prefix`` has
        no leading or trailing slashes (empty string for bucket root).

    Raises:
        ValueError: If ``uri`` does not start with ``gs://`` or has an empty
            bucket name.
    """
    if not is_gcs_uri(uri):
        raise ValueError(f"Expected a GCS URI starting with '{GCS_PREFIX}', got: {uri}")

    remainder = uri[len(GCS_PREFIX) :]
    bucket, _, obj_path = remainder.partition("/")
    if not bucket:
        raise ValueError(f"GCS URI is missing a bucket name: {uri}")

    return bucket, obj_path.strip("/")


def gcs_uri_to_fuse_path(
    uri: str,
    mount_root: str | Path = DEFAULT_GCS_FUSE_ROOT,
) -> Path:
    """Map a GCS URI to its local Cloud Storage FUSE mount path.

    Vertex AI Custom Jobs mount buckets at ``/gcs/<bucket>/<prefix>``.

    Args:
        uri: GCS URI such as ``gs://my-bucket/datasets/compcars``.
        mount_root: Base directory where GCS buckets are mounted via FUSE.

    Returns:
        Local filesystem :class:`~pathlib.Path` under ``mount_root``.

    Raises:
        ValueError: If ``uri`` is not a valid GCS URI.
    """
    bucket, obj_path = parse_gcs_uri(uri)
    base = Path(mount_root) / bucket
    return base / obj_path if obj_path else base


def resolve_vertex_ai_env(
    env: Mapping[str, str] | None = None,
) -> dict[str, str | None]:
    """Read standard Vertex AI runtime environment variables.

    Args:
        env: Optional environment mapping (defaults to ``os.environ``).

    Returns:
        Mapping of standard Vertex AI environment variable names to their
        configured values (or ``None`` if unset).
    """
    source = os.environ if env is None else env
    return {key: source.get(key) or None for key in VERTEX_AI_ENV_KEYS}


def build_gcs_rsync_command(
    source: str,
    destination: str,
    *,
    delete_unmatched: bool = False,
) -> list[str]:
    """Build a directory sync command using ``gcloud storage`` or ``gsutil``.

    Prefers ``gcloud storage rsync`` and falls back to ``gsutil -m rsync``.

    Args:
        source: Source local path or ``gs://`` URI.
        destination: Destination local path or ``gs://`` URI.
        delete_unmatched: If ``True``, delete destination objects missing from
            ``source``.

    Returns:
        Command argument list ready for :func:`subprocess.run`.

    Raises:
        RuntimeError: If neither ``gcloud`` nor ``gsutil`` is available on
            ``PATH``.
    """
    if shutil.which("gcloud") is not None:
        cmd = ["gcloud", "storage", "rsync", "-r"]
        if delete_unmatched:
            cmd.append("--delete-unmatched-destination-objects")
        cmd.extend([source, destination])
        return cmd

    if shutil.which("gsutil") is not None:
        cmd = ["gsutil", "-m", "rsync", "-r"]
        if delete_unmatched:
            cmd.append("-d")
        cmd.extend([source, destination])
        return cmd

    raise RuntimeError(
        "Neither 'gcloud' nor 'gsutil' CLI is available on PATH. "
        "Install the Google Cloud SDK or use /gcs/ FUSE mounts on Vertex AI."
    )


def _sync_from_gcs_python(
    gcs_uri: str,
    local_dir: Path,
    *,
    delete_unmatched: bool = False,
) -> list[str]:
    """Download a GCS prefix using the optional ``google-cloud-storage`` SDK."""
    from google.cloud import storage  # type: ignore[import-not-found]

    bucket_name, prefix = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    normalized_prefix = f"{prefix}/" if prefix else ""

    downloaded_rel: set[Path] = set()
    for blob in client.list_blobs(bucket, prefix=normalized_prefix):
        if blob.name.endswith("/"):
            continue
        rel_name = (
            blob.name[len(normalized_prefix) :]
            if normalized_prefix and blob.name.startswith(normalized_prefix)
            else blob.name
        )
        rel_path = Path(rel_name)
        target = local_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(target))
        downloaded_rel.add(rel_path)

    if delete_unmatched:
        for existing in list(local_dir.rglob("*")):
            if (
                existing.is_file()
                and existing.relative_to(local_dir) not in downloaded_rel
            ):
                existing.unlink()

    return ["python:google-cloud-storage", "download", gcs_uri, str(local_dir)]


def _sync_to_gcs_python(
    local_dir: Path,
    gcs_uri: str,
    *,
    delete_unmatched: bool = False,
) -> list[str]:
    """Upload a local directory using the optional ``google-cloud-storage`` SDK."""
    from google.cloud import storage

    bucket_name, prefix = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    normalized_prefix = f"{prefix}/" if prefix else ""

    uploaded_names: set[str] = set()
    for file_path in local_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel_posix = file_path.relative_to(local_dir).as_posix()
        blob_name = f"{normalized_prefix}{rel_posix}"
        bucket.blob(blob_name).upload_from_filename(str(file_path))
        uploaded_names.add(blob_name)

    if delete_unmatched:
        for blob in client.list_blobs(bucket, prefix=normalized_prefix):
            if blob.name not in uploaded_names and not blob.name.endswith("/"):
                blob.delete()

    return ["python:google-cloud-storage", "upload", str(local_dir), gcs_uri]


def sync_from_gcs(
    gcs_uri: str,
    local_dir: str | Path,
    *,
    dry_run: bool = False,
    delete_unmatched: bool = False,
) -> list[str]:
    """Synchronize a GCS prefix down to a local directory.

    Uses ``gcloud storage rsync`` (or ``gsutil`` fallback) when available, and
    falls back to the optional ``google-cloud-storage`` Python SDK when neither
    CLI is installed.

    Args:
        gcs_uri: Source GCS URI (``gs://bucket/prefix``).
        local_dir: Local destination directory (created if missing).
        dry_run: If ``True``, log and return the command without executing it.
        delete_unmatched: If ``True``, remove local files absent from GCS.

    Returns:
        The sync command descriptor list that was built (and executed unless
        ``dry_run`` is ``True``).

    Raises:
        ValueError: If ``gcs_uri`` is invalid.
        RuntimeError: If neither ``gcloud``/``gsutil`` nor
            ``google-cloud-storage`` is available.
        subprocess.CalledProcessError: If the sync command exits non-zero.
    """
    parse_gcs_uri(gcs_uri)
    destination = Path(local_dir)
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)

    has_cli = shutil.which("gcloud") is not None or shutil.which("gsutil") is not None
    if not has_cli and not dry_run:
        try:
            logger.info(
                "Downloading from GCS via google-cloud-storage SDK",
                extra={"source": gcs_uri, "destination": str(destination)},
            )
            return _sync_from_gcs_python(
                gcs_uri, destination, delete_unmatched=delete_unmatched
            )
        except ImportError:
            pass

    cmd = build_gcs_rsync_command(
        gcs_uri,
        str(destination),
        delete_unmatched=delete_unmatched,
    )
    if dry_run:
        logger.info("Dry-run GCS download", extra={"command": cmd})
        return cmd

    logger.info(
        "Downloading from GCS",
        extra={"source": gcs_uri, "destination": str(destination)},
    )
    subprocess.run(cmd, check=True)
    return cmd


def sync_to_gcs(
    local_dir: str | Path,
    gcs_uri: str,
    *,
    dry_run: bool = False,
    delete_unmatched: bool = False,
) -> list[str]:
    """Synchronize a local directory up to a GCS prefix.

    Uses ``gcloud storage rsync`` (or ``gsutil`` fallback) when available, and
    falls back to the optional ``google-cloud-storage`` Python SDK when neither
    CLI is installed.

    Args:
        local_dir: Existing local source directory.
        gcs_uri: Destination GCS URI (``gs://bucket/prefix``).
        dry_run: If ``True``, log and return the command without executing it.
        delete_unmatched: If ``True``, remove GCS objects absent locally.

    Returns:
        The sync command descriptor list that was built (and executed unless
        ``dry_run`` is ``True``).

    Raises:
        ValueError: If ``gcs_uri`` is invalid.
        FileNotFoundError: If ``local_dir`` does not exist or is not a
            directory.
        RuntimeError: If neither ``gcloud``/``gsutil`` nor
            ``google-cloud-storage`` is available.
        subprocess.CalledProcessError: If the sync command exits non-zero.
    """
    parse_gcs_uri(gcs_uri)
    source = Path(local_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Local source directory does not exist: {source}")

    has_cli = shutil.which("gcloud") is not None or shutil.which("gsutil") is not None
    if not has_cli and not dry_run:
        try:
            logger.info(
                "Uploading to GCS via google-cloud-storage SDK",
                extra={"source": str(source), "destination": gcs_uri},
            )
            return _sync_to_gcs_python(
                source, gcs_uri, delete_unmatched=delete_unmatched
            )
        except ImportError:
            pass

    cmd = build_gcs_rsync_command(
        str(source),
        gcs_uri,
        delete_unmatched=delete_unmatched,
    )
    if dry_run:
        logger.info("Dry-run GCS upload", extra={"command": cmd})
        return cmd

    logger.info(
        "Uploading to GCS",
        extra={"source": str(source), "destination": gcs_uri},
    )
    subprocess.run(cmd, check=True)
    return cmd


def stage_dataset_to_local(
    source: str | Path,
    scratch_dir: str | Path,
) -> Path:
    """Stage a dataset from GCS or a network/FUSE path into local scratch disk.

    Args:
        source: Source directory path or ``gs://...`` URI.
        scratch_dir: Local fast-scratch destination directory.

    Returns:
        Resolved local :class:`~pathlib.Path` pointing to ``scratch_dir``.

    Raises:
        FileNotFoundError: If a local ``source`` directory does not exist.
    """
    scratch_path = Path(scratch_dir)
    scratch_path.mkdir(parents=True, exist_ok=True)

    if is_gcs_uri(source):
        sync_from_gcs(str(source), scratch_path)
        return scratch_path

    src_path = Path(source)
    if not src_path.is_dir():
        raise FileNotFoundError(f"Dataset source directory does not exist: {src_path}")

    if src_path.resolve() == scratch_path.resolve():
        logger.debug("Dataset already at local scratch directory: %s", scratch_path)
        return scratch_path

    logger.info(
        "Staging dataset to local scratch directory",
        extra={"source": str(src_path), "destination": str(scratch_path)},
    )
    shutil.copytree(src_path, scratch_path, dirs_exist_ok=True)
    return scratch_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync directories between local storage and Google Cloud Storage.",
    )
    add_logging_arguments(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Sync a GCS URI to a local dir.")
    download.add_argument("gcs_uri", help="Source GCS URI (gs://bucket/prefix).")
    download.add_argument("local_dir", help="Local destination directory.")
    download.add_argument(
        "--dry-run",
        action="store_true",
        help="Log the sync command without executing it.",
    )
    download.add_argument(
        "--delete-unmatched",
        action="store_true",
        help="Delete local files missing from the GCS source.",
    )

    upload = subparsers.add_parser("upload", help="Sync a local dir to a GCS URI.")
    upload.add_argument("local_dir", help="Local source directory.")
    upload.add_argument("gcs_uri", help="Destination GCS URI (gs://bucket/prefix).")
    upload.add_argument(
        "--dry-run",
        action="store_true",
        help="Log the sync command without executing it.",
    )
    upload.add_argument(
        "--delete-unmatched",
        action="store_true",
        help="Delete GCS objects missing from the local source.",
    )

    return parser


def _main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging_from_args(args)

    if args.command == "download":
        sync_from_gcs(
            args.gcs_uri,
            args.local_dir,
            dry_run=args.dry_run,
            delete_unmatched=args.delete_unmatched,
        )
    else:
        sync_to_gcs(
            args.local_dir,
            args.gcs_uri,
            dry_run=args.dry_run,
            delete_unmatched=args.delete_unmatched,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
