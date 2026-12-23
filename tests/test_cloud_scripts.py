"""Unit tests for scripts.cloud.submit_vertex_job."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from scripts.cloud.submit_vertex_job import build_custom_job_spec, main


class TestBuildCustomJobSpec:
    """Tests for Vertex AI CustomJob spec construction."""

    def test_stage1_gpu_spec_defaults_and_spot(self) -> None:
        """Builds a Stage 1 GPU job spec with T4 accelerator, /gcs paths, and Spot."""
        spec = build_custom_job_spec(
            stage="stage1",
            image_uri="us-central1-docker.pkg.dev/proj/repo/compcars-gpu:2.2.0",
            data_bucket="my-data",
            artifacts_bucket="my-artifacts",
            job_name="job-stage1",
            service_account="workload@proj.iam.gserviceaccount.com",
            tensorboard="projects/123/locations/us-central1/tensorboards/456",
            spot=True,
        )

        pool = spec["workerPoolSpecs"][0]
        assert pool["machineSpec"] == {
            "machineType": "n1-standard-4",
            "acceleratorType": "NVIDIA_TESLA_T4",
            "acceleratorCount": 1,
        }
        assert pool["containerSpec"]["args"][0] == "finetuning"
        assert "--save-dir" in pool["containerSpec"]["args"]
        assert "--output-dir" not in pool["containerSpec"]["args"]
        assert "/gcs/my-data/dataset.csv" in pool["containerSpec"]["args"]
        assert "/gcs/my-artifacts/experiments" in pool["containerSpec"]["args"]
        assert "cuda" in pool["containerSpec"]["args"]
        assert spec["scheduling"]["strategy"] == "SPOT"
        assert spec["serviceAccount"] == "workload@proj.iam.gserviceaccount.com"
        assert (
            spec["tensorboard"]
            == "projects/123/locations/us-central1/tensorboards/456"
        )
        assert (
            spec["baseOutputDirectory"]["outputUriPrefix"]
            == "gs://my-artifacts/vertex-outputs/job-stage1"
        )

    def test_stage2_cpu_spec_has_no_accelerator(self) -> None:
        """Builds a Stage 2 CPU job spec using c4-standard-16 with no GPU."""
        spec = build_custom_job_spec(
            stage="stage2",
            image_uri="us-central1-docker.pkg.dev/proj/repo/compcars-cpu:2.2.0",
            data_bucket="my-data",
            artifacts_bucket="my-artifacts",
            job_name="job-stage2",
            experiment_name="clip_run",
        )

        pool = spec["workerPoolSpecs"][0]
        assert pool["machineSpec"] == {"machineType": "c4-standard-16"}
        assert "acceleratorType" not in pool["machineSpec"]
        assert pool["containerSpec"]["args"][0] == "embeddings"
        assert (
            "/gcs/my-artifacts/experiments/clip_run"
            in pool["containerSpec"]["args"]
        )
        assert "/gcs/my-artifacts/results/clip_run" in pool["containerSpec"]["args"]
        assert "strategy" not in spec["scheduling"]

    def test_invalid_stage_or_negative_accelerator_raises(self) -> None:
        """Validates stage name and accelerator count."""
        with pytest.raises(ValueError, match="stage"):
            build_custom_job_spec(
                stage="invalid",
                image_uri="img",
                data_bucket="d",
                artifacts_bucket="a",
                job_name="j",
            )

        with pytest.raises(ValueError, match="accelerator_count"):
            build_custom_job_spec(
                stage="stage1",
                image_uri="img",
                data_bucket="d",
                artifacts_bucket="a",
                job_name="j",
                accelerator_count=-1,
            )


class TestSubmitVertexJobCli:
    """Tests for CLI dry-run output."""

    def test_cli_dry_run_writes_yaml_without_calling_gcloud(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Writes valid YAML job spec and skips gcloud during --dry-run."""
        mock_run = MagicMock()
        monkeypatch.setattr("scripts.cloud.submit_vertex_job.subprocess.run", mock_run)

        spec_path = tmp_path / "job_spec.yaml"
        exit_code = main(
            [
                "--stage",
                "stage1",
                "--project",
                "test-proj",
                "--region",
                "us-central1",
                "--image-uri",
                "us-central1-docker.pkg.dev/test-proj/repo/compcars-gpu:2.2.0",
                "--data-bucket",
                "data-bkt",
                "--artifacts-bucket",
                "art-bkt",
                "--job-name",
                "dry-run-job",
                "--spot",
                "--output-spec",
                str(spec_path),
                "--dry-run",
            ]
        )

        assert exit_code == 0
        mock_run.assert_not_called()
        loaded = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        assert loaded["workerPoolSpecs"][0]["machineSpec"]["machineType"] == (
            "n1-standard-4"
        )
        assert loaded["scheduling"]["strategy"] == "SPOT"


class TestSubmitVertexPipeline:
    """Tests for 2-step Vertex AI Pipeline IR spec generation."""

    def test_build_vertex_pipeline_spec_and_cli_dry_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chains stage1-finetuning -> stage2-embeddings and writes IR YAML."""
        from scripts.cloud.submit_vertex_pipeline import (
            build_vertex_pipeline_spec,
        )
        from scripts.cloud.submit_vertex_pipeline import (
            main as pipeline_main,
        )

        spec = build_vertex_pipeline_spec(
            pipeline_name="cc-pipe",
            gpu_image_uri="us-central1-docker.pkg.dev/p/r/compcars-gpu:3.0.0",
            cpu_image_uri="us-central1-docker.pkg.dev/p/r/compcars-cpu:3.0.0",
            data_bucket="data-bkt",
            artifacts_bucket="art-bkt",
            experiment_name="clip_demo",
            tensorboard="projects/p/locations/us-central1/tensorboards/1",
        )
        assert spec["schemaVersion"] == "2.1.0"
        tasks = spec["root"]["dag"]["tasks"]
        assert tasks["stage2-embeddings"]["dependentTasks"] == ["stage1-finetuning"]
        executors = spec["deploymentSpec"]["executors"]
        assert "--save-dir" in executors["exec-stage1-finetuning"]["container"]["args"]
        assert (
            "/gcs/art-bkt/results/clip_demo"
            in executors["exec-stage2-embeddings"]["container"]["args"]
        )

        mock_run = MagicMock()
        monkeypatch.setattr(
            "scripts.cloud.submit_vertex_pipeline.subprocess.run", mock_run
        )
        out_path = tmp_path / "pipeline.yaml"
        rc = pipeline_main(
            [
                "--project",
                "p",
                "--gpu-image-uri",
                "g",
                "--cpu-image-uri",
                "c",
                "--data-bucket",
                "d",
                "--artifacts-bucket",
                "a",
                "--output-spec",
                str(out_path),
                "--dry-run",
            ]
        )
        assert rc == 0
        mock_run.assert_not_called()
        assert out_path.exists()
