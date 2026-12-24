"""Models package for the CompCars project.

Exports multi-view vision/CLIP models, metric-learning losses, and factories.
"""

from __future__ import annotations

from .backbone_factory import (
    HF_VISION_ALIASES,
    BackboneFactoryError,
    BackboneResult,
    build_vision_backbone,
    parse_backbone_spec,
)
from .clip_model import CLIPModelError, MultiViewCLIPModel, create_clip_model
from .hybrid_model import (
    DualBranchHybridBackbone,
    MultiViewHybridModel,
    create_hybrid_model,
)
from .lora import (
    DEFAULT_LORA_TARGETS,
    LoRALinear,
    extract_lora_state_dict,
    inject_lora,
    merge_lora,
)
from .metric_learning_losses import (
    ArcFaceLossWrapper,
    CLIPLoss,
    ContrastiveLossWrapper,
    MultiSimilarityLossWrapper,
    NTXentLossWrapper,
    SigLIPLoss,
    TripletLossWrapper,
    create_metric_learning_loss,
)
from .vision_model import MultiViewVisionModel, VisionModelError, create_vision_model

__all__ = [
    "ArcFaceLossWrapper",
    "BackboneFactoryError",
    "BackboneResult",
    "CLIPLoss",
    "CLIPModelError",
    "ContrastiveLossWrapper",
    "DEFAULT_LORA_TARGETS",
    "DualBranchHybridBackbone",
    "HF_VISION_ALIASES",
    "LoRALinear",
    "MultiSimilarityLossWrapper",
    "MultiViewCLIPModel",
    "MultiViewHybridModel",
    "MultiViewVisionModel",
    "NTXentLossWrapper",
    "SigLIPLoss",
    "TripletLossWrapper",
    "VisionModelError",
    "build_vision_backbone",
    "create_clip_model",
    "create_hybrid_model",
    "create_metric_learning_loss",
    "create_vision_model",
    "extract_lora_state_dict",
    "inject_lora",
    "merge_lora",
    "parse_backbone_spec",
]

__version__ = "3.2.0"
__author__ = "Diego Vega"
