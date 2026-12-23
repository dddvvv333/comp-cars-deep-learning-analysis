"""CompCars deep learning vehicle analysis package.

Organizes the two-stage workflow into clear domain subpackages:

Subpackages:
    config: Project defaults and stage-aware YAML configuration loaders.
    data: Dataset builders, PyTorch dataset wrappers, and image transforms.
    models: Vision, CLIP, and metric-learning model components (Stage 1).
    clustering: Dimensionality reduction, clustering, and visualization (Stage 2).
    pipeline: Stage 1 (GPU training/extraction) and Stage 2 (CPU clustering).
    utils: Pure I/O, array conversion, JSON serialization, and logging helpers.
"""

from __future__ import annotations

import logging

from . import clustering, config, data, models, pipeline, reporting, utils
from .clustering import (
    ClusteringAnalyzer,
    ClusterVisualizer,
    DimensionalityReducer,
)
from .config import (
    ConfigError,
    load_clustering_config,
    load_training_config,
    load_yaml_config,
    merge_stage_configs,
)
from .data import (
    CarDataset,
    DataFrameMaker,
    TransformConfig,
    create_car_dataset,
    create_standard_transform,
)
from .models import (
    MultiViewCLIPModel,
    MultiViewVisionModel,
    create_clip_model,
    create_vision_model,
)
from .pipeline import (
    EmbeddingsPipeline,
    FineTuningPipeline,
    create_embeddings_pipeline,
    create_finetuning_pipeline,
)
from .utils import (
    MetricLogger,
    configure_logging,
    get_logger,
    log_context,
    log_metrics,
)

__all__ = [
    "CarDataset",
    "ClusterVisualizer",
    "ClusteringAnalyzer",
    "ConfigError",
    "DataFrameMaker",
    "DimensionalityReducer",
    "EmbeddingsPipeline",
    "FineTuningPipeline",
    "MetricLogger",
    "MultiViewCLIPModel",
    "MultiViewVisionModel",
    "TransformConfig",
    "clustering",
    "config",
    "configure_logging",
    "create_car_dataset",
    "create_clip_model",
    "create_embeddings_pipeline",
    "create_finetuning_pipeline",
    "create_standard_transform",
    "create_vision_model",
    "data",
    "get_logger",
    "load_clustering_config",
    "load_training_config",
    "load_yaml_config",
    "log_context",
    "log_metrics",
    "merge_stage_configs",
    "models",
    "pipeline",
    "reporting",
    "utils",
]

__version__ = "3.0.0"
__author__ = "Diego Vega"
__email__ = "diegovega2000@live.com"
__description__ = "Vehicle analysis with deep learning using the CompCars dataset"

logging.getLogger(__name__).addHandler(logging.NullHandler())
