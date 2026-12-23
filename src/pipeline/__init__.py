"""Pipeline package for the CompCars project.

Exports fine-tuning and embeddings analysis pipelines and factories.
"""

from __future__ import annotations

import logging

from .embeddings_pipeline import (
    EmbeddingsPipeline,
    EmbeddingsPipelineError,
    create_embeddings_pipeline,
)
from .fine_tuning_pipeline import (
    FineTuningPipeline,
    FineTuningPipelineError,
    create_finetuning_pipeline,
)

__all__ = [
    "EmbeddingsPipeline",
    "EmbeddingsPipelineError",
    "FineTuningPipeline",
    "FineTuningPipelineError",
    "create_embeddings_pipeline",
    "create_finetuning_pipeline",
]

__version__ = "2.0.0"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
