r"""Generate and submit a 2-step Vertex AI Pipeline (Stage 1 GPU -> Stage 2 CPU).

Produces a KFP v2 / Vertex AI Pipelines IR YAML specification chaining:

1. ``stage1-finetuning`` (GPU container) -> exports ``.npy`` embeddings & metadata
2. ``stage2-embeddings`` (CPU container) -> reduces, clusters & visualizes

Example:
    python scripts/cloud/submit_vertex_pipeline.py \
        --project my-gcp-project \
        --region us-central1 \
        --gpu-profile l4 \
        --gpu-image-uri us-central1-docker.pkg.dev/proj/repo/compcars-gpu:4.0.0 \
        --cpu-image-uri us-central1-docker.pkg.dev/proj/repo/compcars-cpu:4.0.0 \
        --data-bucket my-data-bucket \
        --artifacts-bucket my-artifacts-bucket \
        --experiment-name resnet50_classification \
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.cloud.submit_vertex_job import GPU_PROFILES  # noqa: E402
from src.utils.logging import (  # noqa: E402
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)


def build_vertex_pipeline_spec(
    *,
    pipeline_name: str,
    gpu_image_uri: str,
    cpu_image_uri: str,
    data_bucket: str,
    artifacts_bucket: str,
    experiment_name: str = "resnet50_classification",
    stage1_config: str = "/app/configs/training/resnet50_classification.yaml",
    stage2_config: str = "/app/configs/clustering.yaml",
    dataset_filename: str = "dataset.csv",
    gpu_profile: str | None = None,
    stage1_machine_type: str | None = None,
    stage1_accelerator_type: str | None = None,
    stage1_accelerator_count: int | None = None,
    stage2_machine_type: str = "c4-standard-16",
    tensorboard: str | None = None,
    mlflow_tracking_uri: str | None = None,
    stage1_overrides: Sequence[str] | None = None,
    stage2_overrides: Sequence[str] | None = None,
    log_level: str = "INFO",
    log_format: str = "json",
) -> dict[str, Any]:
    """Construct a KFP v2 IR specification chaining Stage 1 -> Stage 2."""
    if gpu_profile is not None:
        if gpu_profile not in GPU_PROFILES:
            valid = ", ".join(sorted(GPU_PROFILES))
            raise ValueError(f"gpu_profile must be one of {valid}, got: {gpu_profile}")
        prof_machine, prof_accel, prof_count = GPU_PROFILES[gpu_profile]
    else:
        prof_machine, prof_accel, prof_count = GPU_PROFILES["t4"]

    resolved_s1_machine = stage1_machine_type or prof_machine
    resolved_s1_accel = stage1_accelerator_type or prof_accel
    resolved_s1_count = (
        prof_count if stage1_accelerator_count is None else stage1_accelerator_count
    )

    dataset_path = f"/gcs/{data_bucket}/{dataset_filename.lstrip('/')}"
    experiments_root = f"/gcs/{artifacts_bucket}/experiments"
    stage1_out_dir = f"{experiments_root}/{experiment_name}"
    stage2_out_dir = f"/gcs/{artifacts_bucket}/results/{experiment_name}"

    env_vars = [
        {"name": "LOG_LEVEL", "value": log_level},
        {"name": "LOG_FORMAT", "value": log_format},
    ]
    if tensorboard:
        env_vars.append({"name": "AIP_TENSORBOARD_LOG_DIR", "value": tensorboard})
    if mlflow_tracking_uri:
        env_vars.append({"name": "MLFLOW_TRACKING_URI", "value": mlflow_tracking_uri})

    stage1_args = [
        "finetuning",
        "--config",
        stage1_config,
        "--dataset",
        dataset_path,
        "--save-dir",
        experiments_root,
        "--experiment-name",
        experiment_name,
        "--device",
        "cuda",
    ]
    for ov in stage1_overrides or ():
        stage1_args.extend(["--override", ov])

    stage2_args = [
        "embeddings",
        "--config",
        stage2_config,
        "--dataset",
        dataset_path,
        "--experiment-dir",
        stage1_out_dir,
        "--output-dir",
        stage2_out_dir,
    ]
    for ov in stage2_overrides or ():
        stage2_args.extend(["--override", ov])

    stage1_resources: dict[str, Any] = {
        "machineType": resolved_s1_machine,
        "accelerator": {
            "type": resolved_s1_accel,
            "count": str(resolved_s1_count),
        },
    }
    stage2_resources: dict[str, Any] = {
        "machineType": stage2_machine_type,
    }

    return {
        "schemaVersion": "2.1.0",
        "sdkVersion": "compcars-4.0.0",
        "pipelineInfo": {
            "name": pipeline_name,
            "description": "CompCars Stage 1 (GPU) -> Stage 2 (CPU) pipeline",
        },
        "deploymentSpec": {
            "executors": {
                "exec-stage1-finetuning": {
                    "container": {
                        "image": gpu_image_uri,
                        "args": stage1_args,
                        "env": env_vars,
                        "resources": stage1_resources,
                    }
                },
                "exec-stage2-embeddings": {
                    "container": {
                        "image": cpu_image_uri,
                        "args": stage2_args,
                        "env": env_vars,
                        "resources": stage2_resources,
                    }
                },
            }
        },
        "root": {
            "dag": {
                "tasks": {
                    "stage1-finetuning": {
                        "taskInfo": {"name": "stage1-finetuning"},
                        "componentRef": {"name": "comp-stage1-finetuning"},
                    },
                    "stage2-embeddings": {
                        "taskInfo": {"name": "stage2-embeddings"},
                        "dependentTasks": ["stage1-finetuning"],
                        "componentRef": {"name": "comp-stage2-embeddings"},
                    },
                }
            }
        },
        "components": {
            "comp-stage1-finetuning": {
                "executorLabel": "exec-stage1-finetuning",
            },
            "comp-stage2-embeddings": {
                "executorLabel": "exec-stage2-embeddings",
            },
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or submit a 2-step Vertex AI Pipeline for CompCars.",
    )
    add_logging_arguments(parser)
    parser.add_argument("--project", required=True, help="GCP project ID.")
    parser.add_argument("--region", default="us-central1", help="Vertex AI region.")
    parser.add_argument("--gpu-image-uri", required=True, help="Stage 1 GPU image URI.")
    parser.add_argument("--cpu-image-uri", required=True, help="Stage 2 CPU image URI.")
    parser.add_argument("--data-bucket", required=True, help="Dataset GCS bucket.")
    parser.add_argument(
        "--artifacts-bucket", required=True, help="Artifacts GCS bucket."
    )
    parser.add_argument(
        "--experiment-name",
        default="resnet50_classification",
        help="Experiment name.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=tuple(GPU_PROFILES.keys()),
        default=None,
        help="Preset Stage 1 GPU sizing profile ('t4', 'l4', or 'a100').",
    )
    parser.add_argument(
        "--stage1-config",
        default="/app/configs/training/resnet50_classification.yaml",
        help="Stage 1 YAML config path inside container.",
    )
    parser.add_argument(
        "--stage2-config",
        default="/app/configs/clustering.yaml",
        help="Stage 2 YAML config path inside container.",
    )
    parser.add_argument(
        "--stage1-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable Stage 1 config override.",
    )
    parser.add_argument(
        "--stage2-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable Stage 2 config override.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="Optional MLflow tracking server URI.",
    )
    parser.add_argument("--pipeline-name", default=None, help="Pipeline display name.")
    parser.add_argument("--service-account", default=None, help="Execution SA email.")
    parser.add_argument("--tensorboard", default=None, help="TensorBoard resource.")
    parser.add_argument("--output-spec", default=None, help="Write IR YAML to path.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Render YAML without submitting."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, render pipeline IR YAML, and optionally submit."""
    args = _build_parser().parse_args(argv)
    configure_logging_from_args(args)

    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    pipeline_name = args.pipeline_name or (
        f"compcars-pipeline-{args.experiment_name.replace('_', '-')}-{timestamp}"
    )
    spec = build_vertex_pipeline_spec(
        pipeline_name=pipeline_name,
        gpu_image_uri=args.gpu_image_uri,
        cpu_image_uri=args.cpu_image_uri,
        data_bucket=args.data_bucket,
        artifacts_bucket=args.artifacts_bucket,
        experiment_name=args.experiment_name,
        stage1_config=args.stage1_config,
        stage2_config=args.stage2_config,
        gpu_profile=args.gpu_profile,
        tensorboard=args.tensorboard,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        stage1_overrides=args.stage1_override,
        stage2_overrides=args.stage2_override,
        log_level=args.log_level or "INFO",
        log_format=args.log_format or "json",
    )
    rendered = yaml.safe_dump(spec, sort_keys=False)

    if args.output_spec:
        output_path = Path(args.output_spec)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
        logger.info("Wrote Vertex AI pipeline spec", extra={"path": str(output_path)})

    if args.dry_run:
        logger.info(
            "Dry-run Vertex AI pipeline spec generated",
            extra={"pipeline_name": pipeline_name},
        )
        return 0

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix=f"{pipeline_name}-", encoding="utf-8"
    ) as tmp:
        tmp.write(rendered)
        tmp.flush()
        cmd = [
            "gcloud",
            "ai",
            "pipeline-jobs",
            "create",
            f"--project={args.project}",
            f"--region={args.region}",
            f"--display-name={pipeline_name}",
            f"--pipeline-spec={tmp.name}",
            f"--pipeline-root=gs://{args.artifacts_bucket}/pipeline-root",
        ]
        if args.service_account:
            cmd.append(f"--service-account={args.service_account}")
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
