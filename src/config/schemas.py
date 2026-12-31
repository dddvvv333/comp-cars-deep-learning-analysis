"""Typed and validated configuration schemas for Stage 1 and Stage 2.

Uses stdlib :mod:`dataclasses` and :mod:`yaml` (zero extra dependencies) to
validate Stage 1 (GPU training/extraction) and Stage 2 (CPU clustering) YAML
configurations early and apply ``--override KEY=VALUE`` CLI overrides cleanly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Self, get_args, get_origin, get_type_hints

import yaml

from .defaults import (
    CLASS_GRANULARITY_OPTIONS,
    DEFAULT_AUGMENTATION_PROFILE,
    DEFAULT_BACKBONE_LR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLASS_GRANULARITY,
    DEFAULT_CLUSTERING_METHODS,
    DEFAULT_CLUSTERING_TRIALS,
    DEFAULT_DYNAMIC_TRAIN_PAIRING,
    DEFAULT_EMBEDDING_MODE,
    DEFAULT_EVAL_PROMPT_PRESET,
    DEFAULT_EVALUATE_RETRIEVAL,
    DEFAULT_EVALUATE_TEST,
    DEFAULT_EXTRACT_TEST_EMBEDDINGS,
    DEFAULT_FINETUNE_CRITERION,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_FINETUNE_OPTIMIZER_TYPE,
    DEFAULT_FUSION_DIM,
    DEFAULT_FUSION_TYPE,
    DEFAULT_GENERATE_VISUALIZATIONS,
    DEFAULT_GRAD_ACCUM_STEPS,
    DEFAULT_GRADIENT_CLIP_VALUE,
    DEFAULT_GRAYSCALE,
    DEFAULT_HEAD_LR,
    DEFAULT_HPO_MODE,
    DEFAULT_INVARIANCE_LOSS_WEIGHT,
    DEFAULT_K,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
    DEFAULT_LORA_R,
    DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ,
    DEFAULT_MIN_IMAGES,
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_TYPE,
    DEFAULT_MULTIMODAL_LOSS,
    DEFAULT_N_CLUSTERS_TO_VISUALIZE,
    DEFAULT_N_JOBS,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OBJECTIVE,
    DEFAULT_ONESHOT_RATIO,
    DEFAULT_P,
    DEFAULT_PATIENCE,
    DEFAULT_PIN_MEMORY,
    DEFAULT_PROMPT_DROPOUT_PROB,
    DEFAULT_REDUCER_BATCH_SIZE,
    DEFAULT_REDUCER_METHODS,
    DEFAULT_REDUCER_TRIALS,
    DEFAULT_REID_CENTER_WEIGHT,
    DEFAULT_REID_ID_WEIGHT,
    DEFAULT_REID_LABEL_SMOOTHING,
    DEFAULT_REID_METRIC_WEIGHT,
    DEFAULT_REID_NUM_STRIPES,
    DEFAULT_RESIZE,
    DEFAULT_RETRIEVAL_ALPHA_QE,
    DEFAULT_RETRIEVAL_RERANK,
    DEFAULT_SCHEDULER_TYPE,
    DEFAULT_SEED,
    DEFAULT_SPLIT_STRATEGY,
    DEFAULT_SSL_CENTER_MOMENTUM,
    DEFAULT_SSL_EMA_MOMENTUM,
    DEFAULT_SSL_HIDDEN_DIM,
    DEFAULT_SSL_LOCAL_CROPS,
    DEFAULT_SSL_LOCAL_SIZE,
    DEFAULT_SSL_METHOD,
    DEFAULT_SSL_OUT_DIM,
    DEFAULT_SSL_PROJ_DIM,
    DEFAULT_SSL_STUDENT_TEMP,
    DEFAULT_SSL_TEACHER_TEMP,
    DEFAULT_SSL_TEMPERATURE,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_PROMPT_PRESET,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_USE_AMP,
    DEFAULT_USE_AUGMENT,
    DEFAULT_USE_BBOX,
    DEFAULT_USE_BNNECK,
    DEFAULT_USE_EARLY_STOPPING,
    DEFAULT_USE_INCREMENTAL,
    DEFAULT_USE_SCHEDULER,
    DEFAULT_VAL_RATIO,
    DEFAULT_VIEWS,
    DEFAULT_WARMUP_EPOCHS,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_WEIGHTS,
)
from .loader import ConfigError

__all__ = [
    "ClusteringConfig",
    "TrainingConfig",
    "apply_config_overrides",
]

_VALID_OBJECTIVES: frozenset[str] = frozenset(
    {
        "classification",
        "metric_learning",
        "ssl",
        "CLIP",
        "clip",
        "SIGLIP",
        "siglip",
        "multimodal",
    }
)
_VALID_SSL_METHODS: frozenset[str] = frozenset({"simclr", "byol", "dino"})
_VALID_AUGMENTATION_PROFILES: frozenset[str] = frozenset(
    {"standard", "detail_invariant", "reid_preserving"}
)
_VALID_AMP_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "auto"})
_VALID_REDUCER_METHODS: frozenset[str] = frozenset(
    {"pca", "umap", "tsne", "densmap", "spectral", "none", "pacmap", "trimap"}
)
_VALID_CLUSTERING_METHODS: frozenset[str] = frozenset(
    {
        "dbscan",
        "hdbscan",
        "optics",
        "agglomerative",
        "finch",
        "louvain",
        "leiden",
    }
)
_VALID_HPO_MODES: frozenset[str] = frozenset(
    {"optuna", "fast_heuristic", "parameter_free"}
)
_VALID_SPLIT_STRATEGIES: frozenset[str] = frozenset({"stratified", "global"})
_VALID_FUSION_TYPES: frozenset[str] = frozenset(
    {"concat_proj", "gated", "cross_attention"}
)
_VALID_POOLING: frozenset[str] = frozenset({"cls", "mean_patch", "cls_mean"})
_VALID_LORA_BACKENDS: frozenset[str] = frozenset({"native", "peft"})
_VALID_MULTIMODAL_LOSSES: frozenset[str] = frozenset({"auto", "clip", "siglip"})
_VALID_EMBEDDING_MODES: frozenset[str] = frozenset(
    {"joint", "image_only", "text_only", "mean"}
)
_VALID_PROMPT_PRESETS: frozenset[str] = frozenset(
    {
        "minimal",
        "standard",
        "standard_partial",
        "rich_origin",
        "rich_attributes",
        "natural_descriptive",
        "ensemble",
        "generic",
    }
)


def _annotation_to_json_type(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    origin = get_origin(annotation)
    if origin is None:
        mapping: dict[Any, str] = {
            bool: "boolean",
            int: "integer",
            float: "number",
            str: "string",
            list: "array",
            dict: "object",
        }
        if annotation in mapping:
            return {"type": mapping[annotation]}
        return {}
    if origin is list:
        args = get_args(annotation)
        item_schema = _annotation_to_json_type(args[0]) if args else {}
        if item_schema:
            return {"type": "array", "items": item_schema}
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    # Union / PEP 604 (X | Y)
    args = get_args(annotation)
    if args:
        branches = [
            _annotation_to_json_type(arg) for arg in args if arg is not type(None)
        ]
        types = [b["type"] for b in branches if "type" in b]
        has_none = any(arg is type(None) for arg in args)
        if has_none:
            types.append("null")
        unique_types = list(dict.fromkeys(types))
        if len(unique_types) == 1:
            return {"type": unique_types[0]}
        if unique_types:
            return {"type": unique_types}
    return {}


def _dataclass_to_json_schema(cls: type[Any]) -> dict[str, Any]:
    """Generate a JSON Schema Draft 2020-12 dictionary for a config dataclass."""
    hints = get_type_hints(cls)
    defaults = cls()
    properties: dict[str, Any] = {}
    for f in fields(cls):
        if f.name == "extra":
            continue
        prop = _annotation_to_json_type(hints.get(f.name, Any))
        if f.default is not MISSING or f.default_factory is not MISSING:
            prop["default"] = getattr(defaults, f.name)
        properties[f.name] = prop

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": cls.__name__,
        "type": "object",
        "properties": properties,
        "required": [],
        "additionalProperties": True,
    }


def apply_config_overrides(
    config: Mapping[str, Any],
    overrides: Sequence[str] | None,
) -> dict[str, Any]:
    """Apply ``KEY=VALUE`` overrides (parsed as YAML scalars/lists) to a config.

    Args:
        config: Base configuration dictionary.
        overrides: Optional sequence of ``"key=value"`` override strings.

    Returns:
        Shallow copy of ``config`` with overrides applied.

    Raises:
        ConfigError: If an override string is missing ``=`` or has an empty key.
    """
    updated = dict(config)
    if not overrides:
        return updated

    for item in overrides:
        if "=" not in item:
            raise ConfigError(
                f"Invalid override '{item}'. Expected format 'key=value'."
            )
        raw_key, raw_value = item.split("=", 1)
        key = raw_key.strip()
        if not key:
            raise ConfigError(f"Override key cannot be empty in '{item}'.")
        updated[key] = yaml.safe_load(raw_value)
    return updated


@dataclass
class TrainingConfig:
    """Validated Stage 1 (GPU training and embedding extraction) config."""

    views: list[str] = field(default_factory=lambda: list(DEFAULT_VIEWS))
    class_granularity: str = DEFAULT_CLASS_GRANULARITY
    min_images: int = DEFAULT_MIN_IMAGES
    train_ratio: float = DEFAULT_TRAIN_RATIO
    val_ratio: float = DEFAULT_VAL_RATIO
    test_ratio: float = DEFAULT_TEST_RATIO
    split_strategy: str = DEFAULT_SPLIT_STRATEGY
    dynamic_train_pairing: bool = DEFAULT_DYNAMIC_TRAIN_PAIRING
    extract_test_embeddings: bool = DEFAULT_EXTRACT_TEST_EMBEDDINGS
    seed: int = DEFAULT_SEED
    image_size: list[int] = field(default_factory=lambda: list(DEFAULT_RESIZE))
    grayscale: bool = DEFAULT_GRAYSCALE
    use_bbox: bool = DEFAULT_USE_BBOX
    augment: bool = DEFAULT_USE_AUGMENT
    include_oneshot_in_test: bool = False
    oneshot_ratio: float = DEFAULT_ONESHOT_RATIO
    model_type: str = DEFAULT_MODEL_TYPE
    model_name: str = DEFAULT_MODEL_NAME
    weights: str = DEFAULT_WEIGHTS
    objective: str = DEFAULT_OBJECTIVE
    sampling_strategy: str = "standard"
    batch_size: int = DEFAULT_BATCH_SIZE
    p_classes: int = DEFAULT_P
    k_samples: int = DEFAULT_K
    num_workers: int = DEFAULT_NUM_WORKERS
    pin_memory: bool = DEFAULT_PIN_MEMORY
    device: str = "cpu"
    finetune_epochs: int = DEFAULT_FINETUNE_EPOCHS
    finetune_criterion: str | dict[str, Any] = DEFAULT_FINETUNE_CRITERION
    finetune_optimizer_type: str = DEFAULT_FINETUNE_OPTIMIZER_TYPE
    finetune_backbone_lr: float = DEFAULT_BACKBONE_LR
    finetune_head_lr: float = DEFAULT_HEAD_LR
    finetune_optimizer_weight_decay: float = DEFAULT_WEIGHT_DECAY
    use_scheduler: bool = DEFAULT_USE_SCHEDULER
    scheduler_type: str = DEFAULT_SCHEDULER_TYPE
    warmup_epochs: int = DEFAULT_WARMUP_EPOCHS
    use_early_stopping: bool = DEFAULT_USE_EARLY_STOPPING
    patience: int = DEFAULT_PATIENCE
    gradient_clip_value: float | None = DEFAULT_GRADIENT_CLIP_VALUE
    use_amp: bool = DEFAULT_USE_AMP
    amp_dtype: str = "float16"
    compile_model: bool = False
    pooling: str = "cls"
    # Dual-branch hybrid settings
    cnn_model_name: str | None = None
    transformer_model_name: str | None = None
    cnn_weights: str | None = DEFAULT_WEIGHTS
    transformer_weights: str | None = DEFAULT_WEIGHTS
    fusion_type: str = DEFAULT_FUSION_TYPE
    fusion_dim: int = DEFAULT_FUSION_DIM
    fusion_dropout: float = 0.1
    freeze_cnn: bool = False
    freeze_transformer: bool = False
    cnn_lr: float | None = None
    transformer_lr: float | None = None
    fusion_lr: float | None = None
    # LoRA / PEFT settings
    use_lora: bool = False
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: float = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    lora_target_modules: list[str] | None = None
    lora_backend: str = "native"
    # Multimodal (CLIP / SigLIP) settings
    clip_finetuning_phases: dict[str, Any] | None = None
    multimodal_loss: str = DEFAULT_MULTIMODAL_LOSS
    multi_positive: bool = False
    embedding_mode: str = DEFAULT_EMBEDDING_MODE
    use_learnable_temperature: bool = True
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS
    auxiliary_metric_criterion: str | dict[str, Any] | None = None
    auxiliary_metric_weight: float = 0.0
    # Prompt engineering settings
    train_prompt_preset: str = DEFAULT_TRAIN_PROMPT_PRESET
    eval_prompt_preset: str = DEFAULT_EVAL_PROMPT_PRESET
    prompt_dropout_prob: float = DEFAULT_PROMPT_DROPOUT_PROB
    custom_prompt_template: str | None = None
    origin_map_path: str | None = None
    # Self-supervised learning (SSL) & transfer settings
    pretrained_checkpoint: str | None = None
    unlabeled_data_dir: str | None = None
    ssl_method: str = DEFAULT_SSL_METHOD
    ssl_proj_dim: int = DEFAULT_SSL_PROJ_DIM
    ssl_hidden_dim: int = DEFAULT_SSL_HIDDEN_DIM
    ssl_temperature: float = DEFAULT_SSL_TEMPERATURE
    ssl_ema_momentum: float = DEFAULT_SSL_EMA_MOMENTUM
    ssl_local_crops: int = DEFAULT_SSL_LOCAL_CROPS
    ssl_local_size: int = DEFAULT_SSL_LOCAL_SIZE
    ssl_out_dim: int = DEFAULT_SSL_OUT_DIM
    ssl_student_temp: float = DEFAULT_SSL_STUDENT_TEMP
    ssl_teacher_temp: float = DEFAULT_SSL_TEACHER_TEMP
    ssl_center_momentum: float = DEFAULT_SSL_CENTER_MOMENTUM
    # Vehicle Re-ID & detail-invariance settings
    augmentation_profile: str = DEFAULT_AUGMENTATION_PROFILE
    invariance_loss_weight: float = DEFAULT_INVARIANCE_LOSS_WEIGHT
    use_bnneck: bool = DEFAULT_USE_BNNECK
    reid_num_stripes: int = DEFAULT_REID_NUM_STRIPES
    reid_id_weight: float = DEFAULT_REID_ID_WEIGHT
    reid_metric_weight: float = DEFAULT_REID_METRIC_WEIGHT
    reid_center_weight: float = DEFAULT_REID_CENTER_WEIGHT
    reid_label_smoothing: float = DEFAULT_REID_LABEL_SMOOTHING
    # Tracking & paths
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT_NAME
    data_root: str | None = None
    checkpoint_dir: str | None = None
    resume_from: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate Stage 1 training configuration values."""
        if not self.views:
            raise ConfigError("views must be a non-empty list.")
        if self.class_granularity not in CLASS_GRANULARITY_OPTIONS:
            raise ConfigError(
                f"class_granularity must be one of {sorted(CLASS_GRANULARITY_OPTIONS)}"
            )
        if self.min_images < 2:
            raise ConfigError("min_images must be >= 2.")
        if self.split_strategy not in _VALID_SPLIT_STRATEGIES:
            raise ConfigError(
                f"split_strategy must be one of {sorted(_VALID_SPLIT_STRATEGIES)}, "
                f"got '{self.split_strategy}'."
            )
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(ratio_sum, 1.0, abs_tol=1e-5):
            raise ConfigError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {ratio_sum}"
            )
        if self.batch_size <= 0:
            raise ConfigError("batch_size must be > 0.")
        if self.finetune_epochs <= 0:
            raise ConfigError("finetune_epochs must be > 0.")
        if self.objective not in _VALID_OBJECTIVES:
            raise ConfigError(
                f"Unsupported objective '{self.objective}'. "
                f"Expected one of {sorted(_VALID_OBJECTIVES)}."
            )
        if self.amp_dtype.strip().lower() not in _VALID_AMP_DTYPES:
            raise ConfigError(
                f"Unsupported amp_dtype '{self.amp_dtype}'. "
                f"Expected one of {sorted(_VALID_AMP_DTYPES)}."
            )
        if self.fusion_type not in _VALID_FUSION_TYPES:
            raise ConfigError(
                f"Unsupported fusion_type '{self.fusion_type}'. "
                f"Expected one of {sorted(_VALID_FUSION_TYPES)}."
            )
        if self.fusion_dim <= 0:
            raise ConfigError("fusion_dim must be > 0.")
        if self.pooling not in _VALID_POOLING:
            raise ConfigError(
                f"Unsupported pooling '{self.pooling}'. "
                f"Expected one of {sorted(_VALID_POOLING)}."
            )
        if self.lora_backend not in _VALID_LORA_BACKENDS:
            raise ConfigError(
                f"Unsupported lora_backend '{self.lora_backend}'. "
                f"Expected one of {sorted(_VALID_LORA_BACKENDS)}."
            )
        if self.lora_r < 1:
            raise ConfigError("lora_r must be >= 1.")
        if self.multimodal_loss not in _VALID_MULTIMODAL_LOSSES:
            raise ConfigError(
                f"Unsupported multimodal_loss '{self.multimodal_loss}'. "
                f"Expected one of {sorted(_VALID_MULTIMODAL_LOSSES)}."
            )
        if self.embedding_mode not in _VALID_EMBEDDING_MODES:
            raise ConfigError(
                f"Unsupported embedding_mode '{self.embedding_mode}'. "
                f"Expected one of {sorted(_VALID_EMBEDDING_MODES)}."
            )
        if self.grad_accum_steps < 1:
            raise ConfigError("grad_accum_steps must be >= 1.")
        if self.auxiliary_metric_weight < 0:
            raise ConfigError("auxiliary_metric_weight must be >= 0.")
        if self.train_prompt_preset not in _VALID_PROMPT_PRESETS:
            raise ConfigError(
                f"Unsupported train_prompt_preset '{self.train_prompt_preset}'. "
                f"Expected one of {sorted(_VALID_PROMPT_PRESETS)}."
            )
        if self.eval_prompt_preset not in _VALID_PROMPT_PRESETS:
            raise ConfigError(
                f"Unsupported eval_prompt_preset '{self.eval_prompt_preset}'. "
                f"Expected one of {sorted(_VALID_PROMPT_PRESETS)}."
            )
        if not (0.0 <= self.prompt_dropout_prob <= 1.0):
            raise ConfigError("prompt_dropout_prob must be in [0, 1].")
        if self.ssl_method not in _VALID_SSL_METHODS:
            raise ConfigError(
                f"Unsupported ssl_method '{self.ssl_method}'. "
                f"Expected one of {sorted(_VALID_SSL_METHODS)}."
            )
        if self.ssl_proj_dim <= 0 or self.ssl_hidden_dim <= 0 or self.ssl_out_dim <= 0:
            raise ConfigError(
                "ssl_proj_dim, ssl_hidden_dim, and ssl_out_dim must be > 0."
            )
        if (
            self.ssl_temperature <= 0
            or self.ssl_student_temp <= 0
            or self.ssl_teacher_temp <= 0
        ):
            raise ConfigError(
                "ssl_temperature, ssl_student_temp, and ssl_teacher_temp must be > 0."
            )
        if not (0.0 <= self.ssl_ema_momentum < 1.0):
            raise ConfigError("ssl_ema_momentum must be in [0, 1).")
        if not (0.0 <= self.ssl_center_momentum < 1.0):
            raise ConfigError("ssl_center_momentum must be in [0, 1).")
        if self.ssl_local_crops < 1:
            raise ConfigError("ssl_local_crops must be >= 1.")
        if self.ssl_local_size <= 0:
            raise ConfigError("ssl_local_size must be > 0.")
        if self.augmentation_profile not in _VALID_AUGMENTATION_PROFILES:
            raise ConfigError(
                f"Unsupported augmentation_profile '{self.augmentation_profile}'. "
                f"Expected one of {sorted(_VALID_AUGMENTATION_PROFILES)}."
            )
        if self.invariance_loss_weight < 0:
            raise ConfigError("invariance_loss_weight must be >= 0.")
        if self.reid_num_stripes < 1:
            raise ConfigError("reid_num_stripes must be >= 1.")
        if (
            self.reid_id_weight < 0
            or self.reid_metric_weight < 0
            or self.reid_center_weight < 0
        ):
            raise ConfigError("Re-ID loss weights must be >= 0.")
        if not (0.0 <= self.reid_label_smoothing < 1.0):
            raise ConfigError("reid_label_smoothing must be in [0, 1).")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Construct and validate a ``TrainingConfig`` from a mapping."""
        known = {f.name for f in fields(cls) if f.name != "extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs, extra=extra)

    @classmethod
    def model_validate(cls, data: Mapping[str, Any]) -> Self:
        """Alias for :meth:`from_dict` matching Pydantic v2 ergonomics."""
        return cls.from_dict(data)

    @classmethod
    def to_json_schema(cls) -> dict[str, Any]:
        """Return a JSON Schema Draft 2020-12 representation of this config."""
        schema = _dataclass_to_json_schema(cls)
        props = schema["properties"]
        props["class_granularity"]["enum"] = sorted(CLASS_GRANULARITY_OPTIONS)
        props["min_images"]["minimum"] = 2
        props["split_strategy"]["enum"] = sorted(_VALID_SPLIT_STRATEGIES)
        props["batch_size"]["minimum"] = 1
        props["finetune_epochs"]["minimum"] = 1
        props["objective"]["enum"] = sorted(_VALID_OBJECTIVES)
        props["amp_dtype"]["enum"] = sorted(_VALID_AMP_DTYPES)
        props["fusion_type"]["enum"] = sorted(_VALID_FUSION_TYPES)
        props["pooling"]["enum"] = sorted(_VALID_POOLING)
        props["lora_backend"]["enum"] = sorted(_VALID_LORA_BACKENDS)
        props["multimodal_loss"]["enum"] = sorted(_VALID_MULTIMODAL_LOSSES)
        props["embedding_mode"]["enum"] = sorted(_VALID_EMBEDDING_MODES)
        props["grad_accum_steps"]["minimum"] = 1
        props["lora_r"]["minimum"] = 1
        props["ssl_method"]["enum"] = sorted(_VALID_SSL_METHODS)
        props["ssl_local_crops"]["minimum"] = 1
        props["augmentation_profile"]["enum"] = sorted(_VALID_AUGMENTATION_PROFILES)
        props["reid_num_stripes"]["minimum"] = 1
        return schema

    def to_dict(self) -> dict[str, Any]:
        """Serialize this config back to a plain dictionary."""
        result: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "extra":
                continue
            value = getattr(self, f.name)
            if value is not None:
                result[f.name] = value
        result.update(self.extra)
        return result


@dataclass
class ClusteringConfig:
    """Validated Stage 2 (CPU reduction and clustering) config."""

    seed: int = DEFAULT_SEED
    reducer_trials: int = DEFAULT_REDUCER_TRIALS
    reducer_methods: list[str] = field(
        default_factory=lambda: list(DEFAULT_REDUCER_METHODS)
    )
    use_incremental: bool = DEFAULT_USE_INCREMENTAL
    reducer_batch_size: int = DEFAULT_REDUCER_BATCH_SIZE
    clustering_trials: int = DEFAULT_CLUSTERING_TRIALS
    clustering_methods: list[str] = field(
        default_factory=lambda: list(DEFAULT_CLUSTERING_METHODS)
    )
    n_jobs: int = DEFAULT_N_JOBS
    optuna_n_jobs: int = 1
    optuna_storage: str | None = None
    generate_visualizations: bool = DEFAULT_GENERATE_VISUALIZATIONS
    n_clusters_to_visualize: int = DEFAULT_N_CLUSTERS_TO_VISUALIZE
    max_classes_per_cluster_viz: int = DEFAULT_MAX_CLASSES_PER_CLUSTER_VIZ
    evaluate_test: bool = DEFAULT_EVALUATE_TEST
    hpo_mode: str = DEFAULT_HPO_MODE
    evaluate_retrieval: bool = DEFAULT_EVALUATE_RETRIEVAL
    retrieval_rerank: bool = DEFAULT_RETRIEVAL_RERANK
    retrieval_alpha_qe: bool = DEFAULT_RETRIEVAL_ALPHA_QE
    search_spaces: dict[str, Any] | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT_NAME
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate Stage 2 clustering configuration values."""
        if self.reducer_trials <= 0:
            raise ConfigError("reducer_trials must be > 0.")
        if self.clustering_trials <= 0:
            raise ConfigError("clustering_trials must be > 0.")
        if not self.reducer_methods:
            raise ConfigError("reducer_methods must be a non-empty list.")
        bad_reducers = sorted(set(self.reducer_methods) - _VALID_REDUCER_METHODS)
        if bad_reducers:
            raise ConfigError(
                f"Unsupported reducer_methods {bad_reducers}. "
                f"Expected subset of {sorted(_VALID_REDUCER_METHODS)}."
            )
        if not self.clustering_methods:
            raise ConfigError("clustering_methods must be a non-empty list.")
        bad_clusterers = sorted(
            set(self.clustering_methods) - _VALID_CLUSTERING_METHODS
        )
        if bad_clusterers:
            raise ConfigError(
                f"Unsupported clustering_methods {bad_clusterers}. "
                f"Expected subset of {sorted(_VALID_CLUSTERING_METHODS)}."
            )
        if self.optuna_n_jobs < 1:
            raise ConfigError("optuna_n_jobs must be >= 1.")
        if self.hpo_mode not in _VALID_HPO_MODES:
            raise ConfigError(
                f"Unsupported hpo_mode '{self.hpo_mode}'. "
                f"Expected one of {sorted(_VALID_HPO_MODES)}."
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Construct and validate a ``ClusteringConfig`` from a mapping."""
        known = {f.name for f in fields(cls) if f.name != "extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs, extra=extra)

    @classmethod
    def model_validate(cls, data: Mapping[str, Any]) -> Self:
        """Alias for :meth:`from_dict` matching Pydantic v2 ergonomics."""
        return cls.from_dict(data)

    @classmethod
    def to_json_schema(cls) -> dict[str, Any]:
        """Return a JSON Schema Draft 2020-12 representation of this config."""
        schema = _dataclass_to_json_schema(cls)
        props = schema["properties"]
        props["reducer_trials"]["minimum"] = 1
        props["clustering_trials"]["minimum"] = 1
        props["optuna_n_jobs"]["minimum"] = 1
        props["reducer_methods"]["items"] = {
            "type": "string",
            "enum": sorted(_VALID_REDUCER_METHODS),
        }
        props["clustering_methods"]["items"] = {
            "type": "string",
            "enum": sorted(_VALID_CLUSTERING_METHODS),
        }
        props["hpo_mode"]["enum"] = sorted(_VALID_HPO_MODES)
        return schema

    def to_dict(self) -> dict[str, Any]:
        """Serialize this config back to a plain dictionary."""
        result: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "extra":
                continue
            value = getattr(self, f.name)
            if value is not None:
                result[f.name] = value
        result.update(self.extra)
        return result
