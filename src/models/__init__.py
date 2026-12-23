"""Models package for the CompCars project.

Exports multi-view vision/CLIP models, metric-learning losses, and factories.
"""

from __future__ import annotations

import logging

from .clip_model import CLIPModelError, MultiViewCLIPModel, create_clip_model
from .metric_learning_losses import (
    ArcFaceLossWrapper,
    CLIPLoss,
    ContrastiveLossWrapper,
    MultiSimilarityLossWrapper,
    NTXentLossWrapper,
    TripletLossWrapper,
    create_metric_learning_loss,
    create_miner,
)
from .vision_model import MultiViewVisionModel, VisionModelError, create_vision_model

__all__ = [
    "ArcFaceLossWrapper",
    "CLIPLoss",
    "CLIPModelError",
    "ContrastiveLossWrapper",
    "MultiSimilarityLossWrapper",
    "MultiViewCLIPModel",
    "MultiViewVisionModel",
    "NTXentLossWrapper",
    "TripletLossWrapper",
    "VisionModelError",
    "create_clip_model",
    "create_metric_learning_loss",
    "create_miner",
    "create_vision_model",
]

__version__ = "1.0.1"
__author__ = "Diego Vega"

logging.getLogger(__name__).addHandler(logging.NullHandler())
