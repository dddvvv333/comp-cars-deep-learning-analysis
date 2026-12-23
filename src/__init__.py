"""CompCars deep learning vehicle analysis package.

Provides computer-vision and multimodal models for vehicle classification,
fine-tuning, embedding analysis, and clustering on the CompCars dataset.

Subpackages:
    config: Image transformation configuration and defaults.
    data: Dataset builders and PyTorch dataset wrappers.
    models: Vision, CLIP, and metric-learning model components.
    pipeline: End-to-end fine-tuning and embeddings pipelines.
    utils: Clustering, dimensionality reduction, visualization, and I/O tools.
"""

from __future__ import annotations

import logging

from . import config, data, models, pipeline, utils
from .config import TransformConfig, create_standard_transform
from .data import CarDataset, DataFrameMaker, create_car_dataset
from .models import MultiViewVisionModel, create_vision_model
from .pipeline import EmbeddingsPipeline, FineTuningPipeline

__all__ = [
    "CarDataset",
    "DataFrameMaker",
    "EmbeddingsPipeline",
    "FineTuningPipeline",
    "MultiViewVisionModel",
    "TransformConfig",
    "config",
    "create_car_dataset",
    "create_standard_transform",
    "create_vision_model",
    "data",
    "models",
    "pipeline",
    "utils",
]

__version__ = "1.0.1"
__author__ = "Diego Vega"
__email__ = "diegovega2000@live.com"
__description__ = "Vehicle analysis with deep learning using the CompCars dataset"

logging.getLogger(__name__).addHandler(logging.NullHandler())
