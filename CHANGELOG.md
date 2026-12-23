# Changelog

All notable changes to this project are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [2.3.0] - 2026-12-23

### Added
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) for Ruff, MyPy, Pytest coverage, shell checks, Docker Compose validation, and Terraform validation.
- GitHub Actions release workflow (`.github/workflows/release.yml`) for building/smoke-testing Docker targets, Trivy scanning, optional WIF push to Artifact Registry, and GitHub Releases.
- Packaging CLI entry points in `pyproject.toml`: `compcars-train`, `compcars-cluster`, `compcars-vertex`, and `compcars-gcs`.
- End-to-end synthetic Stage 1 → Stage 2 integration test (`tests/test_e2e_pipeline.py`).
- Developer governance and tooling: `.pre-commit-config.yaml`, `Makefile`, `CHANGELOG.md`, `CONTRIBUTING.md`, and `mkdocs.yml`.

### Changed
- Updated `[project.urls]` to point to `github.com/dddvvv333/comp-cars-deep-learning-analysis`.
- Enabled headless `Agg` Matplotlib fallback and closed figures in `ClusterVisualizer.visualize_best_available_clusters(..., save_mode=True)` (used by `EmbeddingsPipeline`).
- Removed global `warnings.filterwarnings("ignore")` from `src/` modules and removed `--disable-warnings` from `pyproject.toml`.
- Hardened all `torch.load(...)` calls in `src/` with `weights_only=True`.

## [2.2.1] - 2026-12-23

### Added
- Zero-dependency reproducibility utilities (`src/utils/reproducibility.py`) with `DEFAULT_SEED = 333` across defaults and YAML configs, DataLoader worker seeding, and run provenance metadata.
- Spot-preemption resumable checkpointing (`latest_checkpoint.pth`), `--resume` (`path` or `auto`), and main-thread `SIGTERM` graceful stop handling for Vision and CLIP fine-tuning.
- Portable `--data-root` / `COMPCARS_DATA_ROOT` image path resolution and `DataFrameMaker(..., relative_paths=True)`.
- Lazy `google-cloud-storage` Python SDK fallback in `src/utils/gcs.py`.

### Fixed
- Fixed one-shot `test` split label ID collisions by encoding the whole split with `label_encoder_full` when `include_oneshot_in_test=True`.
- Stored and forwarded `bbox` metadata into `TransformConfig` during dataset loading.
- Removed double LR warmup in Vision `cosine_warmup`, included trainable criterion parameters (e.g., ArcFace `W`) in the optimizer, normalized `DEFAULT_FINETUNE_CRITERION` to `"contrastive"`, and stepped CLIP's linear warmup scheduler per batch.
- Fixed Stage 1/2 `--save-dir` / `--output-dir` mismatch in `docker-compose.yml` and `scripts/cloud/submit_vertex_job.py`.
- Fixed `metrics.jsonl` key mismatches (`normalized_mutual_info`, `baseline_analysis`/`finetuned_analysis`) and captured nested `log_metrics()` calls via `MetricLogger` context manager.
- Hardened GCE VM Terraform/startup with Deep Learning VM CUDA 12.4 image, NVIDIA Container Toolkit, scratch disk mounting, and `gcsfuse` `user_allow_other`.

### Removed
- Removed unused `create_miner` helper from `src/models`.

## [2.2.0] - 2026-12-23

### Added
- Multi-target `Dockerfile` (`base`, `gpu`, `cpu`, `dev`), `docker/entrypoint.sh`, `docker-compose.yml`, `.dockerignore`, and `.env.example`.
- GCS/Vertex AI runtime helper and CLI (`src/utils/gcs.py`).
- Cloud build and Vertex AI submission scripts (`scripts/cloud/build_and_push.sh`, `scripts/cloud/submit_vertex_job.py`).
- Modular GCP Terraform under `infra/terraform/` (APIs, network, storage, Artifact Registry, IAM, Spot GCE VMs, Vertex AI TensorBoard/Workbench).

## [2.1.0] - 2026-12-23

### Added
- Zero-dependency structured logging and ML metrics module (`src/utils/logging.py`) supporting console and GCP Cloud Logging JSON output, contextvars propagation, per-experiment log files (`run.log`, `events.jsonl`), and `metrics.jsonl`.

## [2.0.0] - 2026-12-23

### Changed
- Separated codebase into clean domain subpackages (`src/config`, `src/data`, `src/models`, `src/clustering`, `src/pipeline`, `src/utils`) aligned around Stage 1 (GPU training/extraction) and Stage 2 (CPU reduction/clustering).

## [1.0.2] - 2026-12-23

### Changed
- Modernized Python (`>=3.12`) and dependency bounds and resolved warnings without changing pipeline behavior.
