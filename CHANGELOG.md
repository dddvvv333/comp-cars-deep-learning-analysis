# Changelog

All notable changes to this project are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [4.0.0] - 2026-12-31

### Added
- **Unified backbones, CNN+Transformer hybrids, LoRA/PEFT, SigLIP/SigLIP2 & MLflow tracking (Phase 1):**
  - Added `src/models/backbone_factory.py` (`timm`, `torchvision`, HuggingFace DINOv2), `src/models/lora.py`, `src/models/hybrid_model.py`, `SigLIPLoss` in `src/models/metric_learning_losses.py`, and joint CLIP/SigLIP/SigLIP2 training with differential LRs.
  - Added pluggable MLflow tracking sink in `src/utils/logging.py` and pinned extras (`train`, `manifold`, `tracking`, `explorer`) in `pyproject.toml` / `uv.lock`.
- **Declarative YAML Optuna HPO & multimodal prompt engineering (Phase 2):**
  - Added `src/hpo/` (`search_space.py`, `stage1_hpo.py`, `stage2_hpo.py`), `compcars-hpo` CLI (`scripts/pipeline/hpo.py`), and 13 exploration YAMLs under `configs/hpo/`.
  - Added `src/data/prompt_engineering.py`, tabular vehicle attributes in `CarDataFrameMaker`, `MultiViewCLIPModel.encode_text_ensemble()`, and `scripts/evaluation/prompt_ablation.py`.
- **Self-Supervised Learning on unlabeled vehicles (Phase 3):**
  - Added `src/data/ssl_transforms.py`, `src/data/unlabeled_dataset.py`, `src/models/ssl_model.py` (SimCLR/BYOL/DINO), `load_backbone_checkpoint()`, and `objective="ssl"` warm-start transfer into Stage 1.
- **Vehicle Re-ID heads, camera-aware dataset & invariance probe (Phase 4):**
  - Added `src/models/reid_head.py` (`GeM2d`, `PartStripePool`, `BNNeckHead`, `CenterLoss`, `CompositeReIDLoss`), `src/data/reid_dataset.py`, `vehicle_id` granularity, `augmentation_profile` (`standard`, `detail_invariant`, `reid_preserving`), and PyTorch-free `src/evaluation/invariance_probe.py` (`compcars-report invariance-probe`).
- **Manifold reducers, graph/FINCH clustering & forensic CBIR benchmark (Phase 5):**
  - Added `none`, `densmap`, `spectral`, `pacmap`, and lazy-imported `trimap` reducers with topology metrics and runtime tracking in `DimensionalityReducer`.
  - Added parameter-free `finch` and `igraph`/`leidenalg` `louvain`/`leiden` clustering with `hpo_mode` (`optuna` | `fast_heuristic` | `parameter_free`) in `ClusteringAnalyzer`.
  - Added PyTorch-free `src/evaluation/retrieval_benchmark.py` (Recall@K, Precision@K, mAP, mAP@R, MRR, NDCG@K, CMC, cross-view retrieval, ROC-AUC/EER/TAR@FAR, alpha-QE, k-reciprocal re-ranking) and `compcars-report query-image`.
- **GCP L4/A100 cloud scaling, optional MLflow Cloud Run & Vertex AI HPO (Phase 6):**
  - Converted `guest_accelerator` in `infra/terraform/modules/compute_vms/main.tf` to a conditional `dynamic` block so `g2-*` (L4) and `a2-*`/`a3-*` (A100) provision without GCP API conflicts.
  - Added `gpu_profile` presets (`t4`, `l4`, `a100_40gb`, `a100_80gb`, `custom`), larger default GPU scratch disks, and optional internal-only Cloud Run `infra/terraform/modules/mlflow/` (`enable_mlflow_server = false` by default).
  - Extended `scripts/cloud/submit_vertex_job.py` and `scripts/cloud/submit_vertex_pipeline.py` with `--gpu-profile {t4,l4,a100}`, `--stage hpo`, `--mlflow-tracking-uri`, and `--override KEY=VALUE` forwarding.
  - Updated `Dockerfile` to sync `train+tracking` in `gpu` stage and PyTorch-free `manifold+tracking` in `cpu` stage, and added `hpo` branch to `docker/entrypoint.sh`.

## [3.2.0] - 2026-12-23

### Added
- **Stratified per-class splits & dynamic per-epoch `(front, rear)` pairing (`#10`):**
  - Added `split_strategy: "stratified" | "global"` (default `"stratified"`) to `CarDataset`, `TrainingConfig`, and `configs/training/*.yaml`. Splits each regular class's per-view image pools proportionally before pairing so zero images cross split boundaries and every regular class appears in `train`/`val`/`test`.
  - Added `dynamic_train_pairing: bool` (default `true`) and `CarDataset.reshuffle_train_pairs(epoch)` to deterministically re-pair 1-to-1 `(front, rear)` views each training epoch while preserving `class_key` order (for `MPerClassSamplerWrapper`) and keeping `val`/`test` pairs static.
  - Wired `reshuffle_train_pairs(epoch)` into `VisionModel.finetune()` and `MultiViewCLIPModel.finetune()`, with `share_memory_()` support for multi-worker DataLoaders.
- **Stage 1 test embedding export & Stage 2 one-shot held-out `test` evaluation (`#9`):**
  - Added `extract_test_embeddings: bool` (default `true`) to `TrainingConfig` and `FineTuningPipeline` to export `baseline_test_embeddings.npy`, `finetuned_test_embeddings.npy`, `test_labels.npy`, and `test_split_metadata.json`.
  - Added `DimensionalityReducer.apply_with_params()` and `ClusteringAnalyzer.evaluate_with_params()` to apply frozen `val` hyperparameters on held-out `test` embeddings with zero Optuna re-tuning and safe parameter clamping for small splits.
  - Added `evaluate_test: bool` (default `true`) to `ClusteringConfig`, `configs/clustering.yaml`, and `EmbeddingsPipeline` to run one-shot `test` evaluation, persist `best_params`, `test_evaluation`, `test_performance_improvement`, and `*_test_reduced_embeddings.npy` / `*_test_cluster_labels.npy`, and gracefully skip on legacy Stage 1 directories without `test` artifacts.
  - Surfaced `test_ari`, `test_nmi`, `test_silhouette`, and `test_purity` in `src/reporting/experiments.py` (`ExperimentSummary`).

## [3.1.0] - 2026-12-23

### Added
- TensorBoard Embedding Projector export (`MetricLogger.log_embeddings`) wired into Stage 1 baseline/fine-tuned embedding extraction when `AIP_TENSORBOARD_LOG_DIR` / `tensorboard_dir` is set.
- Local-scratch dataset staging helper (`stage_dataset_to_local` in `src/utils/gcs.py`), Stage 1 CLI flag `--stage-local-dir` (`COMPCARS_STAGE_LOCAL_DIR`), and `docker/entrypoint.sh` `STAGE_LOCAL_DIR` support.
- Pydantic-style `model_validate()` and JSON Schema Draft 2020-12 `to_json_schema()` exports on `TrainingConfig` and `ClusteringConfig`.
- Optional FAISS `IndexFlatIP` retrieval backend (`backend="auto"|"numpy"|"faiss"`) in `EmbeddingIndex`.
- Upgraded `app/explorer.py` with interactive 2-D/3-D Plotly cluster plots (Matplotlib fallback), car image thumbnail grids, configurable data root, and retrieval backend selection.
- Shared `src/reporting/extraction.py` and `src/reporting/plotting.py` primitives powering `scripts/common.py` and refactored architecture scaling / vision extraction scripts; removed module-level `warnings.filterwarnings("ignore")` across legacy scripts.

## [3.0.0] - 2026-12-23

### Added
- Typed and validated configuration schemas (`src/config/schemas.py`: `TrainingConfig`, `ClusteringConfig`, `apply_config_overrides`) with repeatable `--override KEY=VALUE` CLI flags on Stage 1 and Stage 2 CLIs.
- Unified reporting and cosine-similarity retrieval package (`src/reporting/`): `discover_experiments`, `build_comparison_table`, `render_markdown_report`, `export_report`, `load_metrics_jsonl`, `EmbeddingIndex`, and `compcars-report` CLI (`summarize` and `query`).
- Vertex AI 2-step KFP v2 pipeline generator/submitter (`scripts/cloud/submit_vertex_pipeline.py`, `compcars-pipeline` CLI) chaining Stage 1 (GPU) → Stage 2 (CPU).
- Interactive Streamlit explorer app (`app/explorer.py`) for experiment leaderboard/training curves, 2-D cluster scatter plots, and vehicle similarity retrieval.

## [2.4.0] - 2026-12-23

### Added
- Split optional dependencies in `pyproject.toml` (`[project.optional-dependencies] train`) so the Stage 2 `cpu` Docker image is completely PyTorch-free and locked via `uv.lock`.
- BF16/auto AMP dtype support (`resolve_amp_dtype`), `non_blocking=True` device transfers, `persistent_workers` / `prefetch_factor` DataLoader defaults when `num_workers > 0`, and optional `compile_model` (`torch.compile`) support.
- Parallel/persistent Optuna tuning (`optuna_n_jobs`, `optuna_storage`) in `DimensionalityReducer` and `ClusteringAnalyzer`.
- Compressed `{phase}_reduced_embeddings.npz` and `{phase}_cluster_labels.npz` Stage 2 outputs so `results.json` stores compact scalar summaries.
- Optional lazy TensorBoard scalar sink in `MetricLogger` (auto-reads `AIP_TENSORBOARD_LOG_DIR`).
- Terraform keyless GitHub Actions Workload Identity Federation (WIF), toggleable GCE VM auto-stop schedule (`google_compute_resource_policy`), and optional billing budget alerts (`modules/finops`).

### Changed
- Removed per-batch pairwise `cdist` inside `MultiViewVisionModel._validate_epoch` and vectorized `MultiViewCLIPModel._calculate_recall_metrics` (mathematically identical, significantly faster).
- Stage 1 `FineTuningPipeline.save_results()` now exports `baseline_embeddings.npy` and `finetuned_embeddings.npy` directly instead of `.pt` tensors.
- Cached `ClusteringAnalyzer.evaluate_clustering()` results across `cluster_all()`, `compare_methods()`, and `get_best_result()`, and cached `DimensionalityReducer.scores`.
- Removed unused `MedianPruner` instantiation from `DimensionalityReducer` and `ClusteringAnalyzer`.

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
