r"""Build and submit Vertex AI CustomJob specifications for CompCars stages.

Generates a Vertex AI ``CustomJob`` YAML configuration targeting either:

* ``stage1`` (GPU): fine-tuning and embedding extraction (``finetuning``)
* ``stage2`` (CPU): dimensionality reduction and clustering (``embeddings``)
* ``hpo`` (GPU or CPU): declarative YAML Optuna HPO (``hpo``)

Buckets are mounted via Vertex AI Cloud Storage FUSE under ``/gcs/<bucket>``.

Example:
    python scripts/cloud/submit_vertex_job.py \
        --stage stage1 \
        --gpu-profile l4 \
        --project my-gcp-project \
        --region us-central1 \
        --image-uri us-central1-docker.pkg.dev/proj/repo/compcars-gpu:4.0.0 \
        --data-bucket compcars-dev-my-gcp-project-data \
        --artifacts-bucket compcars-dev-my-gcp-project-artifacts \
        --experiment-name resnet50_classification \
        --spot \
        --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

# Allow running directly as `python scripts/cloud/submit_vertex_job.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.logging import (  # noqa: E402
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)

DEFAULT_STAGE1_MACHINE = "n1-standard-4"
DEFAULT_STAGE1_ACCELERATOR = "NVIDIA_TESLA_T4"
DEFAULT_STAGE1_ACCELERATOR_COUNT = 1
DEFAULT_STAGE1_CONFIG = "/app/configs/training/resnet50_classification.yaml"

DEFAULT_STAGE2_MACHINE = "c4-standard-16"
DEFAULT_STAGE2_CONFIG = "/app/configs/clustering.yaml"

DEFAULT_HPO_STAGE1_CONFIG = "/app/configs/hpo/resnet50_metric_learning.yaml"
DEFAULT_HPO_STAGE2_CONFIG = "/app/configs/hpo/stage2_clustering.yaml"

GPU_PROFILES: dict[str, tuple[str, str, int]] = {
    "t4": ("n1-standard-4", "NVIDIA_TESLA_T4", 1),
    "l4": ("g2-standard-8", "NVIDIA_L4", 1),
    "a100": ("a2-highgpu-1g", "NVIDIA_TESLA_A100", 1),
}

DEFAULT_TIMEOUT = "86400s"


def _resolve_gpu_spec(
    *,
    gpu_profile: str | None,
    machine_type: str | None,
    accelerator_type: str | None,
    accelerator_count: int | None,
) -> tuple[str, str, int]:
    """Resolve GCE machine type, accelerator type, and count from profile/overrides."""
    if gpu_profile is not None:
        if gpu_profile not in GPU_PROFILES:
            valid = ", ".join(sorted(GPU_PROFILES))
            raise ValueError(f"gpu_profile must be one of {valid}, got: {gpu_profile}")
        prof_machine, prof_accel, prof_count = GPU_PROFILES[gpu_profile]
    else:
        prof_machine = DEFAULT_STAGE1_MACHINE
        prof_accel = DEFAULT_STAGE1_ACCELERATOR
        prof_count = DEFAULT_STAGE1_ACCELERATOR_COUNT

    resolved_machine = machine_type or prof_machine
    resolved_accel = prof_accel if accelerator_type is None else accelerator_type
    resolved_count = prof_count if accelerator_count is None else accelerator_count
    if resolved_count < 0:
        raise ValueError("accelerator_count must be >= 0")
    return resolved_machine, resolved_accel, resolved_count


def build_custom_job_spec(
    *,
    stage: str,
    image_uri: str,
    data_bucket: str,
    artifacts_bucket: str,
    job_name: str,
    config_path: str | None = None,
    experiment_name: str = "resnet50_classification",
    experiment_dir: str | None = None,
    dataset_filename: str = "dataset.csv",
    service_account: str | None = None,
    gpu_profile: str | None = None,
    machine_type: str | None = None,
    accelerator_type: str | None = None,
    accelerator_count: int | None = None,
    tensorboard: str | None = None,
    mlflow_tracking_uri: str | None = None,
    overrides: Sequence[str] | None = None,
    hpo_stage: str = "stage1",
    n_trials: int | None = None,
    spot: bool = False,
    timeout: str = DEFAULT_TIMEOUT,
    log_level: str = "INFO",
    log_format: str = "json",
) -> dict[str, Any]:
    """Construct a Vertex AI CustomJob configuration dictionary.

    Args:
        stage: Pipeline stage: ``"stage1"`` (GPU), ``"stage2"`` (CPU), or ``"hpo"``.
        image_uri: Artifact Registry Docker image URI for the job container.
        data_bucket: GCS bucket name containing the dataset (mounted at ``/gcs``).
        artifacts_bucket: GCS bucket name for experiments, results, and outputs.
        job_name: Display/output prefix name for the job.
        config_path: Container path to the YAML configuration file.
        experiment_name: Experiment name used for Stage 1 outputs and default
            Stage 2 / HPO directory.
        experiment_dir: Explicit Stage 2 experiment directory path (defaults to
            ``/gcs/<artifacts_bucket>/experiments/<experiment_name>``).
        dataset_filename: Dataset CSV filename inside ``data_bucket``.
        service_account: Optional GCP service account email for execution.
        gpu_profile: Optional preset GPU profile (``"t4"``, ``"l4"``, ``"a100"``).
        machine_type: GCE machine type override.
        accelerator_type: Vertex AI accelerator type override.
        accelerator_count: Number of accelerators to attach.
        tensorboard: Optional Vertex AI TensorBoard resource name.
        mlflow_tracking_uri: Optional MLflow tracking server URI.
        overrides: Optional repeatable ``KEY=VALUE`` overrides forwarded to Stage 1/2.
        hpo_stage: Target stage when ``stage == "hpo"`` (``stage1`` or ``stage2``).
        n_trials: Optional Optuna trial count override when ``stage == "hpo"``.
        spot: If ``True``, schedule the job using Spot VMs.
        timeout: Maximum job duration string (e.g., ``"86400s"``).
        log_level: Runtime ``LOG_LEVEL`` environment variable.
        log_format: Runtime ``LOG_FORMAT`` environment variable.

    Returns:
        Dictionary matching the Vertex AI ``CustomJob.jobSpec`` schema suitable
        for ``gcloud ai custom-jobs create --config=...``.

    Raises:
        ValueError: If ``stage``, ``gpu_profile``, ``hpo_stage``, or accelerator
            settings are invalid.
    """
    if stage not in {"stage1", "stage2", "hpo"}:
        raise ValueError(f"stage must be 'stage1', 'stage2', or 'hpo', got: {stage}")
    if hpo_stage not in {"stage1", "stage2"}:
        raise ValueError(f"hpo_stage must be 'stage1' or 'stage2', got: {hpo_stage}")

    dataset_path = f"/gcs/{data_bucket}/{dataset_filename.lstrip('/')}"
    experiments_root = f"/gcs/{artifacts_bucket}/experiments"
    results_root = f"/gcs/{artifacts_bucket}/results"

    machine_spec: dict[str, Any]
    container_args: list[str]

    if stage == "stage1":
        resolved_machine, resolved_accel, resolved_count = _resolve_gpu_spec(
            gpu_profile=gpu_profile,
            machine_type=machine_type,
            accelerator_type=accelerator_type,
            accelerator_count=accelerator_count,
        )
        machine_spec = {"machineType": resolved_machine}
        if resolved_accel and resolved_count > 0:
            machine_spec["acceleratorType"] = resolved_accel
            machine_spec["acceleratorCount"] = resolved_count

        container_args = [
            "finetuning",
            "--config",
            config_path or DEFAULT_STAGE1_CONFIG,
            "--dataset",
            dataset_path,
            "--save-dir",
            experiments_root,
            "--experiment-name",
            experiment_name,
            "--device",
            "cuda" if (resolved_accel and resolved_count > 0) else "cpu",
        ]
        for ov in overrides or ():
            container_args.extend(["--override", ov])
    elif stage == "stage2":
        resolved_machine = machine_type or DEFAULT_STAGE2_MACHINE
        machine_spec = {"machineType": resolved_machine}
        if accelerator_type and (accelerator_count or 0) > 0:
            machine_spec["acceleratorType"] = accelerator_type
            machine_spec["acceleratorCount"] = accelerator_count

        resolved_exp_dir = experiment_dir or f"{experiments_root}/{experiment_name}"
        container_args = [
            "embeddings",
            "--config",
            config_path or DEFAULT_STAGE2_CONFIG,
            "--dataset",
            dataset_path,
            "--experiment-dir",
            resolved_exp_dir,
            "--output-dir",
            f"{results_root}/{experiment_name}",
        ]
        for ov in overrides or ():
            container_args.extend(["--override", ov])
    else:
        if hpo_stage == "stage1":
            resolved_machine, resolved_accel, resolved_count = _resolve_gpu_spec(
                gpu_profile=gpu_profile,
                machine_type=machine_type,
                accelerator_type=accelerator_type,
                accelerator_count=accelerator_count,
            )
            machine_spec = {"machineType": resolved_machine}
            if resolved_accel and resolved_count > 0:
                machine_spec["acceleratorType"] = resolved_accel
                machine_spec["acceleratorCount"] = resolved_count

            container_args = [
                "hpo",
                "--stage",
                "stage1",
                "--hpo-config",
                config_path or DEFAULT_HPO_STAGE1_CONFIG,
                "--dataset",
                dataset_path,
                "--output-dir",
                f"{results_root}/hpo/{experiment_name}",
                "--device",
                "cuda" if (resolved_accel and resolved_count > 0) else "cpu",
            ]
        else:
            resolved_machine = machine_type or DEFAULT_STAGE2_MACHINE
            machine_spec = {"machineType": resolved_machine}
            if accelerator_type and (accelerator_count or 0) > 0:
                machine_spec["acceleratorType"] = accelerator_type
                machine_spec["acceleratorCount"] = accelerator_count

            resolved_exp_dir = experiment_dir or f"{experiments_root}/{experiment_name}"
            container_args = [
                "hpo",
                "--stage",
                "stage2",
                "--hpo-config",
                config_path or DEFAULT_HPO_STAGE2_CONFIG,
                "--experiment-dir",
                resolved_exp_dir,
                "--output-dir",
                f"{results_root}/hpo/{experiment_name}",
            ]
        if n_trials is not None:
            container_args.extend(["--n-trials", str(n_trials)])
        if mlflow_tracking_uri:
            container_args.extend(["--mlflow-tracking-uri", mlflow_tracking_uri])

    env_vars = [
        {"name": "LOG_LEVEL", "value": log_level},
        {"name": "LOG_FORMAT", "value": log_format},
    ]
    if mlflow_tracking_uri:
        env_vars.append({"name": "MLFLOW_TRACKING_URI", "value": mlflow_tracking_uri})

    spec: dict[str, Any] = {
        "workerPoolSpecs": [
            {
                "machineSpec": machine_spec,
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": image_uri,
                    "args": container_args,
                    "env": env_vars,
                },
            }
        ],
        "baseOutputDirectory": {
            "outputUriPrefix": f"gs://{artifacts_bucket}/vertex-outputs/{job_name}",
        },
        "scheduling": {
            "timeout": timeout,
            **({"strategy": "SPOT"} if spot else {}),
        },
    }

    if service_account:
        spec["serviceAccount"] = service_account
    if tensorboard:
        spec["tensorboard"] = tensorboard

    return spec


def _default_job_name(stage: str, experiment_name: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    sanitized = experiment_name.replace("_", "-").lower()
    return f"compcars-{stage}-{sanitized}-{timestamp}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or submit a Vertex AI CustomJob for CompCars.",
    )
    add_logging_arguments(parser)
    parser.add_argument(
        "--stage",
        choices=("stage1", "stage2", "hpo"),
        required=True,
        help="Pipeline stage to execute ('stage1' GPU, 'stage2' CPU, or 'hpo').",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=tuple(GPU_PROFILES.keys()),
        default=None,
        help="Preset GPU sizing profile ('t4', 'l4', or 'a100').",
    )
    parser.add_argument(
        "--hpo-stage",
        choices=("stage1", "stage2"),
        default="stage1",
        help="Target stage when --stage hpo (default: stage1).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override Optuna trial count when --stage hpo.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="Optional MLflow tracking server URI.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable config override forwarded to Stage 1/2.",
    )
    parser.add_argument("--project", required=True, help="GCP project ID.")
    parser.add_argument(
        "--region",
        default="us-central1",
        help="Vertex AI region (default: us-central1).",
    )
    parser.add_argument(
        "--image-uri",
        required=True,
        help="Artifact Registry image URI for the stage container.",
    )
    parser.add_argument(
        "--data-bucket",
        required=True,
        help="GCS bucket name containing dataset files.",
    )
    parser.add_argument(
        "--artifacts-bucket",
        required=True,
        help="GCS bucket name for experiments, results, and Vertex outputs.",
    )
    parser.add_argument(
        "--service-account",
        default=None,
        help="Optional execution service account email.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config path inside the container (or under /gcs/).",
    )
    parser.add_argument(
        "--experiment-name",
        default="resnet50_classification",
        help="Experiment name (default: resnet50_classification).",
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Stage 2 experiment directory override.",
    )
    parser.add_argument(
        "--dataset-filename",
        default="dataset.csv",
        help="Dataset CSV filename inside data-bucket (default: dataset.csv).",
    )
    parser.add_argument(
        "--job-name",
        default=None,
        help="Vertex AI display name (auto-generated when omitted).",
    )
    parser.add_argument("--machine-type", default=None, help="GCE machine type.")
    parser.add_argument(
        "--accelerator-type",
        default=None,
        help="Vertex AI accelerator type (e.g., NVIDIA_TESLA_T4).",
    )
    parser.add_argument(
        "--accelerator-count",
        type=int,
        default=None,
        help="Number of accelerators to attach.",
    )
    parser.add_argument(
        "--tensorboard",
        default=None,
        help="Optional Vertex AI TensorBoard resource name.",
    )
    parser.add_argument(
        "--spot",
        action="store_true",
        help="Schedule job using Spot VMs.",
    )
    parser.add_argument(
        "--timeout",
        default=DEFAULT_TIMEOUT,
        help=f"Job timeout duration (default: {DEFAULT_TIMEOUT}).",
    )
    parser.add_argument(
        "--output-spec",
        default=None,
        help="Optional path to write the rendered YAML CustomJob spec.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render the job spec without calling gcloud.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, build the job spec, and optionally submit it.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging_from_args(args)

    job_name = args.job_name or _default_job_name(args.stage, args.experiment_name)
    spec = build_custom_job_spec(
        stage=args.stage,
        image_uri=args.image_uri,
        data_bucket=args.data_bucket,
        artifacts_bucket=args.artifacts_bucket,
        job_name=job_name,
        config_path=args.config,
        experiment_name=args.experiment_name,
        experiment_dir=args.experiment_dir,
        dataset_filename=args.dataset_filename,
        service_account=args.service_account,
        gpu_profile=args.gpu_profile,
        machine_type=args.machine_type,
        accelerator_type=args.accelerator_type,
        accelerator_count=args.accelerator_count,
        tensorboard=args.tensorboard,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        overrides=args.override,
        hpo_stage=args.hpo_stage,
        n_trials=args.n_trials,
        spot=args.spot,
        timeout=args.timeout,
        log_level=args.log_level or "INFO",
        log_format=args.log_format or "json",
    )
    rendered = yaml.safe_dump(spec, sort_keys=False)

    if args.output_spec:
        output_path = Path(args.output_spec)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
        logger.info("Wrote Vertex AI job spec", extra={"path": str(output_path)})

    if args.dry_run:
        logger.info(
            "Dry-run Vertex AI CustomJob spec generated",
            extra={"job_name": job_name, "stage": args.stage, "spec": spec},
        )
        return 0

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix=f"{job_name}-",
        encoding="utf-8",
    ) as tmp:
        tmp.write(rendered)
        tmp.flush()
        cmd = [
            "gcloud",
            "ai",
            "custom-jobs",
            "create",
            f"--project={args.project}",
            f"--region={args.region}",
            f"--display-name={job_name}",
            f"--config={tmp.name}",
        ]
        logger.info(
            "Submitting Vertex AI CustomJob",
            extra={"job_name": job_name, "stage": args.stage, "command": cmd},
        )
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
