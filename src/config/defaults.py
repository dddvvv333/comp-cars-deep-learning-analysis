"""Default constants and configuration values for the CompCars project.

Centralizes project-wide defaults so individual modules can import shared
settings without hard-coding magic numbers.
"""

from __future__ import annotations

from typing import Any, Final

__all__ = [
    "ATTRIBUTES_FILE",
    "CAR_TYPE_FILE",
    "CLASS_GRANULARITY_OPTIONS",
    "CLIP_CONFIGS",
    "CLIP_DEFAULT_FINETUNING_PHASES",
    "DEFAULT_ARCFACE_MARGIN",
    "DEFAULT_ARCFACE_SCALE",
    "DEFAULT_AUGMENT",
    "DEFAULT_AUGMENTATION_PROFILE",
    "DEFAULT_BACKBONE_LR",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CLASS_GRANULARITY",
    "DEFAULT_CLIP_MODEL_NAME",
    "DEFAULT_CLUSTERING_METHODS",
    "DEFAULT_CLUSTERING_TRIALS",
    "DEFAULT_COLOR_JITTER_BRIGHTNESS",
    "DEFAULT_COLOR_JITTER_CONTRAST",
    "DEFAULT_COLOR_JITTER_HUE",
    "DEFAULT_COLOR_JITTER_SATURATION",
    "DEFAULT_COLUMNS_TO_KEEP",
    "DEFAULT_CONTRASTIVE_MARGIN",
    "DEFAULT_DESCRIPTION_INCLUDE",
    "DEFAULT_DYNAMIC_TRAIN_PAIRING",
    "DEFAULT_EMBEDDING_MODE",
    "DEFAULT_EVAL_PROMPT_PRESET",
    "DEFAULT_EVALUATE_RETRIEVAL",
    "DEFAULT_EVALUATE_TEST",
    "DEFAULT_EXTRACT_TEST_EMBEDDINGS",
    "DEFAULT_FINETUNE_CRITERION",
    "DEFAULT_FINETUNE_EPOCHS",
    "DEFAULT_FINETUNE_OPTIMIZER_TYPE",
    "DEFAULT_FUSION_DIM",
    "DEFAULT_FUSION_TYPE",
    "DEFAULT_GENERATE_VISUALIZATIONS",
    "DEFAULT_GRAD_ACCUM_STEPS",
    "DEFAULT_GRADIENT_CLIP_VALUE",
    "DEFAULT_GRAYSCALE",
    "DEFAULT_HEAD_LR",
    "DEFAULT_HPO_MODE",
    "DEFAULT_INVARIANCE_LOSS_WEIGHT",
    "DEFAULT_K",
    "DEFAULT_LOG_FORMAT",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_LORA_ALPHA",
    "DEFAULT_LORA_DROPOUT",
    "DEFAULT_LORA_R",
    "DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ",
    "DEFAULT_MIN_IMAGES",
    "DEFAULT_MLFLOW_EXPERIMENT_NAME",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_MODEL_TYPE",
    "DEFAULT_MULTIMODAL_LOSS",
    "DEFAULT_NORMALIZE",
    "DEFAULT_NUM_WORKERS",
    "DEFAULT_N_CLUSTERS_TO_VISUALIZE",
    "DEFAULT_N_JOBS",
    "DEFAULT_OBJECTIVE",
    "DEFAULT_ONESHOT",
    "DEFAULT_ONESHOT_RATIO",
    "DEFAULT_P",
    "DEFAULT_PATIENCE",
    "DEFAULT_PIN_MEMORY",
    "DEFAULT_PROMPT_DROPOUT_PROB",
    "DEFAULT_RANDOM_ERASING_P",
    "DEFAULT_REDUCER_BATCH_SIZE",
    "DEFAULT_REDUCER_METHODS",
    "DEFAULT_REDUCER_TRIALS",
    "DEFAULT_REID_CENTER_WEIGHT",
    "DEFAULT_REID_ID_WEIGHT",
    "DEFAULT_REID_LABEL_SMOOTHING",
    "DEFAULT_REID_METRIC_WEIGHT",
    "DEFAULT_REID_NUM_STRIPES",
    "DEFAULT_RESIZE",
    "DEFAULT_RETRIEVAL_ALPHA_QE",
    "DEFAULT_RETRIEVAL_RERANK",
    "DEFAULT_ROTATION_DEGREES",
    "DEFAULT_SCHEDULER_TYPE",
    "DEFAULT_SEED",
    "DEFAULT_SPLIT_STRATEGY",
    "DEFAULT_SSL_CENTER_MOMENTUM",
    "DEFAULT_SSL_EMA_MOMENTUM",
    "DEFAULT_SSL_HIDDEN_DIM",
    "DEFAULT_SSL_LOCAL_CROPS",
    "DEFAULT_SSL_LOCAL_SIZE",
    "DEFAULT_SSL_METHOD",
    "DEFAULT_SSL_OUT_DIM",
    "DEFAULT_SSL_PROJ_DIM",
    "DEFAULT_SSL_STUDENT_TEMP",
    "DEFAULT_SSL_TEACHER_TEMP",
    "DEFAULT_SSL_TEMPERATURE",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_TRAIN_PROMPT_PRESET",
    "DEFAULT_TRAIN_RATIO",
    "DEFAULT_TRANSFORM",
    "DEFAULT_TRIPLET_MARGIN",
    "DEFAULT_USE_AMP",
    "DEFAULT_USE_AUGMENT",
    "DEFAULT_USE_BBOX",
    "DEFAULT_USE_BNNECK",
    "DEFAULT_USE_EARLY_STOPPING",
    "DEFAULT_USE_INCREMENTAL",
    "DEFAULT_USE_SCHEDULER",
    "DEFAULT_VAL_RATIO",
    "DEFAULT_VIEWPOINT_FILTER",
    "DEFAULT_VIEWS",
    "DEFAULT_WARMUP_EPOCHS",
    "DEFAULT_WEIGHTS",
    "DEFAULT_WEIGHTS_FILENAME",
    "DEFAULT_WEIGHT_DECAY",
    "DESCRIPTION_OPTIONS",
    "ERROR_INVALID_DESCRIPTION",
    "ERROR_INVALID_MODEL_TYPE",
    "GRAYSCALE_MEAN",
    "GRAYSCALE_STD",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LOG_FORMAT_OPTIONS",
    "MAKE_MODEL_FILE",
    "MODEL_CONFIGS",
    "MODEL_TYPES",
    "MULTIMODAL_CONFIGS",
    "NOISY_LOGGERS",
    "SUPPORTED_MODEL_ATTRIBUTES",
    "UNKNOWN_TYPE",
    "VIEWPOINT_MAPPING",
]

DEFAULT_SEED: Final[int] = 333

IMAGENET_MEAN: Final[list[float]] = [0.485, 0.456, 0.406]
IMAGENET_STD: Final[list[float]] = [0.229, 0.224, 0.225]
GRAYSCALE_MEAN: Final[list[float]] = [0.5]
GRAYSCALE_STD: Final[list[float]] = [0.5]

DEFAULT_USE_AUGMENT: Final[bool] = False
DEFAULT_COLOR_JITTER_BRIGHTNESS: Final[float] = 0.15
DEFAULT_COLOR_JITTER_CONTRAST: Final[float] = 0.15
DEFAULT_COLOR_JITTER_SATURATION: Final[float] = 0.1
DEFAULT_COLOR_JITTER_HUE: Final[float] = 0.02
DEFAULT_ROTATION_DEGREES: Final[int] = 3
DEFAULT_RANDOM_ERASING_P: Final[float] = 0.05

DEFAULT_GRAYSCALE: Final[bool] = True
DEFAULT_RESIZE: Final[tuple[int, int]] = (224, 224)
DEFAULT_NORMALIZE: Final[bool] = True
DEFAULT_USE_BBOX: Final[bool] = True
DEFAULT_AUGMENT: Final[bool] = True

DEFAULT_VIEWPOINT_FILTER: Final[frozenset[int]] = frozenset({1, 2})
VIEWPOINT_MAPPING: Final[dict[int, str]] = {
    1: "front",
    2: "rear",
    3: "side",
    4: "frontside",
    5: "rearside",
}
UNKNOWN_TYPE: Final[str] = "Unknown"
DEFAULT_COLUMNS_TO_KEEP: Final[list[str]] = [
    "image_name",
    "image_path",
    "released_year",
    "viewpoint",
    "bbox",
    "make",
    "model",
    "type",
]

ATTRIBUTES_FILE: Final[str] = "attributes.txt"
MAKE_MODEL_FILE: Final[str] = "make_model_name.mat"
CAR_TYPE_FILE: Final[str] = "car_type.mat"

DEFAULT_VIEWS: Final[list[str]] = ["front"]
DEFAULT_CLASS_GRANULARITY: Final[str] = "model+year"
CLASS_GRANULARITY_OPTIONS: Final[set[str]] = {
    "make",
    "model",
    "model+year",
    "vehicle_id",
}
DEFAULT_MIN_IMAGES: Final[int] = 5
DEFAULT_TRAIN_RATIO: Final[float] = 0.7
DEFAULT_VAL_RATIO: Final[float] = 0.2
DEFAULT_TEST_RATIO: Final[float] = 0.1
DEFAULT_SPLIT_STRATEGY: Final[str] = "stratified"
DEFAULT_DYNAMIC_TRAIN_PAIRING: Final[bool] = True
DEFAULT_EXTRACT_TEST_EMBEDDINGS: Final[bool] = True
DEFAULT_TRANSFORM: Final[object | None] = None
DEFAULT_ONESHOT: Final[bool] = True
DEFAULT_ONESHOT_RATIO: Final[float] = 1.0
DEFAULT_P: Final[int] = 16
DEFAULT_K: Final[int] = 4

MODEL_TYPES: Final[set[str]] = {"vision", "textual", "multimodal", "hybrid"}
DEFAULT_MODEL_TYPE: Final[str] = "vision"
DEFAULT_FUSION_TYPE: Final[str] = "concat_proj"
DEFAULT_FUSION_DIM: Final[int] = 512
DEFAULT_LORA_R: Final[int] = 8
DEFAULT_LORA_ALPHA: Final[float] = 16.0
DEFAULT_LORA_DROPOUT: Final[float] = 0.05
DEFAULT_MULTIMODAL_LOSS: Final[str] = "auto"
DEFAULT_EMBEDDING_MODE: Final[str] = "joint"
DEFAULT_GRAD_ACCUM_STEPS: Final[int] = 1
DEFAULT_MLFLOW_EXPERIMENT_NAME: Final[str] = "compcars"
DESCRIPTION_OPTIONS: Final[set[str]] = {"", "make", "model", "full"}
DEFAULT_DESCRIPTION_INCLUDE: Final[str] = ""
DEFAULT_TRAIN_PROMPT_PRESET: Final[str] = "standard"
DEFAULT_EVAL_PROMPT_PRESET: Final[str] = "standard_partial"
DEFAULT_PROMPT_DROPOUT_PROB: Final[float] = 0.0

DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_NUM_WORKERS: Final[int] = 0

DEFAULT_TRIPLET_MARGIN: Final[float] = 1.0
DEFAULT_CONTRASTIVE_MARGIN: Final[float] = 1.0
DEFAULT_ARCFACE_SCALE: Final[float] = 30.0
DEFAULT_ARCFACE_MARGIN: Final[float] = 0.50

SUPPORTED_MODEL_ATTRIBUTES: Final[set[str]] = {"fc", "heads", "classifier", "head"}
MODEL_CONFIGS: Final[dict[str, dict[str, str]]] = {
    "resnet": {"feature_attr": "fc", "feature_key": "in_features"},
    "densenet": {"feature_attr": "classifier", "feature_key": "in_features"},
    "efficientnet": {"feature_attr": "classifier", "feature_key": "in_features"},
    "convnext": {"feature_attr": "classifier", "feature_key": "in_features"},
    "maxvit": {"feature_attr": "classifier", "feature_key": "in_features"},
    "vit": {"feature_attr": "heads", "feature_key": "in_features"},
    "swin": {"feature_attr": "head", "feature_key": "in_features"},
}
DEFAULT_MODEL_NAME: Final[str] = "vit_b_32"
DEFAULT_WARMUP_EPOCHS: Final[int] = 5
DEFAULT_WEIGHTS_FILENAME: Final[str] = "vision_model.pth"
DEFAULT_WEIGHTS: Final[str] = "IMAGENET1K_V1"
DEFAULT_OBJECTIVE: Final[str] = "metric_learning"
DEFAULT_PIN_MEMORY: Final[bool] = True

DEFAULT_CLIP_MODEL_NAME: Final[str] = "clip-vit-base-patch32"
CLIP_DEFAULT_FINETUNING_PHASES: Final[dict[str, dict[str, Any]]] = {
    "phase 1": {
        "type": "text",
        "lr": 1e-5,
        "epochs": 15,
        "early_stopping": None,
        "save_best": True,
        "warmup_steps": 200,
        "num_text_layers": -1,
    },
    "phase 2": {
        "type": "vision",
        "lr": 1e-5,
        "epochs": 15,
        "early_stopping": None,
        "save_best": True,
        "warmup_steps": 200,
        "num_vision_layers": 1,
    },
}

CLIP_CONFIGS: Final[dict[str, dict[str, str]]] = {
    "clip-vit-base-patch32": {
        "model_name": "openai/clip-vit-base-patch32",
        "family": "clip",
    },
    "clip-vit-base-patch16": {
        "model_name": "openai/clip-vit-base-patch16",
        "family": "clip",
    },
    "clip-vit-large-patch14": {
        "model_name": "openai/clip-vit-large-patch14",
        "family": "clip",
    },
    "siglip-base-patch16-224": {
        "model_name": "google/siglip-base-patch16-224",
        "family": "siglip",
    },
    "siglip2-base-patch16-224": {
        "model_name": "google/siglip2-base-patch16-224",
        "family": "siglip",
    },
    "siglip-so400m-patch14-384": {
        "model_name": "google/siglip-so400m-patch14-384",
        "family": "siglip",
    },
}
MULTIMODAL_CONFIGS: Final[dict[str, dict[str, str]]] = CLIP_CONFIGS

DEFAULT_FINETUNE_CRITERION: Final[str] = "contrastive"
DEFAULT_FINETUNE_OPTIMIZER_TYPE: Final[str] = "AdamW"
DEFAULT_BACKBONE_LR: Final[float] = 1e-4
DEFAULT_HEAD_LR: Final[float] = 1e-3
DEFAULT_WEIGHT_DECAY: Final[float] = 5e-3
DEFAULT_USE_SCHEDULER: Final[bool] = True
DEFAULT_SCHEDULER_TYPE: Final[str] = "cosine_warmup"
DEFAULT_USE_EARLY_STOPPING: Final[bool] = True
DEFAULT_PATIENCE: Final[int] = 10
DEFAULT_FINETUNE_EPOCHS: Final[int] = 50
DEFAULT_GRADIENT_CLIP_VALUE: Final[float] = 1.0

DEFAULT_USE_AMP: Final[bool] = True

# Self-supervised learning (SSL) defaults
DEFAULT_SSL_METHOD: Final[str] = "byol"
DEFAULT_SSL_PROJ_DIM: Final[int] = 256
DEFAULT_SSL_HIDDEN_DIM: Final[int] = 512
DEFAULT_SSL_TEMPERATURE: Final[float] = 0.2
DEFAULT_SSL_EMA_MOMENTUM: Final[float] = 0.996
DEFAULT_SSL_LOCAL_CROPS: Final[int] = 4
DEFAULT_SSL_LOCAL_SIZE: Final[int] = 96
DEFAULT_SSL_OUT_DIM: Final[int] = 1024
DEFAULT_SSL_STUDENT_TEMP: Final[float] = 0.1
DEFAULT_SSL_TEACHER_TEMP: Final[float] = 0.04
DEFAULT_SSL_CENTER_MOMENTUM: Final[float] = 0.9

# Vehicle Re-ID & detail-invariance defaults
DEFAULT_AUGMENTATION_PROFILE: Final[str] = "standard"
DEFAULT_INVARIANCE_LOSS_WEIGHT: Final[float] = 0.0
DEFAULT_USE_BNNECK: Final[bool] = False
DEFAULT_REID_NUM_STRIPES: Final[int] = 1
DEFAULT_REID_ID_WEIGHT: Final[float] = 1.0
DEFAULT_REID_METRIC_WEIGHT: Final[float] = 1.0
DEFAULT_REID_CENTER_WEIGHT: Final[float] = 0.0
DEFAULT_REID_LABEL_SMOOTHING: Final[float] = 0.1

# Stage 2 (CPU) dimensionality reduction and clustering defaults
DEFAULT_REDUCER_TRIALS: Final[int] = 50
DEFAULT_REDUCER_METHODS: Final[list[str]] = ["pca", "umap", "tsne"]
DEFAULT_REDUCER_BATCH_SIZE: Final[int] = 1000
DEFAULT_CLUSTERING_TRIALS: Final[int] = 200
DEFAULT_CLUSTERING_METHODS: Final[list[str]] = [
    "dbscan",
    "hdbscan",
    "optics",
    "agglomerative",
]
DEFAULT_N_JOBS: Final[int] = -1
DEFAULT_USE_INCREMENTAL: Final[bool] = True
DEFAULT_GENERATE_VISUALIZATIONS: Final[bool] = True
DEFAULT_N_CLUSTERS_TO_VISUALIZE: Final[int] = 3
DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ: Final[int] = 8
DEFAULT_EVALUATE_TEST: Final[bool] = True
DEFAULT_HPO_MODE: Final[str] = "optuna"
DEFAULT_EVALUATE_RETRIEVAL: Final[bool] = True
DEFAULT_RETRIEVAL_RERANK: Final[bool] = False
DEFAULT_RETRIEVAL_ALPHA_QE: Final[bool] = False

# Logging defaults
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
DEFAULT_LOG_FORMAT: Final[str] = "console"
LOG_FORMAT_OPTIONS: Final[frozenset[str]] = frozenset({"console", "json"})
NOISY_LOGGERS: Final[tuple[str, ...]] = (
    "matplotlib",
    "PIL",
    "urllib3",
    "optuna",
    "transformers",
    "filelock",
    "numba",
)

ERROR_INVALID_MODEL_TYPE: Final[str] = "model_type must be one of: {}"
ERROR_INVALID_DESCRIPTION: Final[str] = "description_include must be one of: {}"
