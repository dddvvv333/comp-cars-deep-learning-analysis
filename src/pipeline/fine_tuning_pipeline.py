"""Fine-tuning pipeline for vision and vision-language models."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.config.defaults import (
    CLIP_DEFAULT_FINETUNING_PHASES,
    DEFAULT_AUGMENTATION_PROFILE,
    DEFAULT_BACKBONE_LR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLASS_GRANULARITY,
    DEFAULT_CLIP_MODEL_NAME,
    DEFAULT_DESCRIPTION_INCLUDE,
    DEFAULT_DYNAMIC_TRAIN_PAIRING,
    DEFAULT_EMBEDDING_MODE,
    DEFAULT_EVAL_PROMPT_PRESET,
    DEFAULT_EXTRACT_TEST_EMBEDDINGS,
    DEFAULT_FINETUNE_CRITERION,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_FINETUNE_OPTIMIZER_TYPE,
    DEFAULT_FUSION_DIM,
    DEFAULT_FUSION_TYPE,
    DEFAULT_GRAD_ACCUM_STEPS,
    DEFAULT_GRADIENT_CLIP_VALUE,
    DEFAULT_GRAYSCALE,
    DEFAULT_HEAD_LR,
    DEFAULT_INVARIANCE_LOSS_WEIGHT,
    DEFAULT_K,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
    DEFAULT_LORA_R,
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_TYPE,
    DEFAULT_MULTIMODAL_LOSS,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OBJECTIVE,
    DEFAULT_P,
    DEFAULT_PATIENCE,
    DEFAULT_PIN_MEMORY,
    DEFAULT_PROMPT_DROPOUT_PROB,
    DEFAULT_REID_CENTER_WEIGHT,
    DEFAULT_REID_ID_WEIGHT,
    DEFAULT_REID_LABEL_SMOOTHING,
    DEFAULT_REID_METRIC_WEIGHT,
    DEFAULT_REID_NUM_STRIPES,
    DEFAULT_RESIZE,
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
    DEFAULT_TRAIN_PROMPT_PRESET,
    DEFAULT_USE_AMP,
    DEFAULT_USE_AUGMENT,
    DEFAULT_USE_BBOX,
    DEFAULT_USE_BNNECK,
    DEFAULT_USE_EARLY_STOPPING,
    DEFAULT_USE_SCHEDULER,
    DEFAULT_VIEWS,
    DEFAULT_WARMUP_EPOCHS,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_WEIGHTS,
)
from src.data.car_dataset import create_car_dataset
from src.data.transforms import create_standard_transform
from src.models.backbone_factory import load_backbone_checkpoint
from src.models.clip_model import create_clip_model
from src.models.hybrid_model import create_hybrid_model
from src.models.metric_learning_losses import create_metric_learning_loss
from src.models.reid_head import CompositeReIDLoss
from src.models.vision_model import create_vision_model
from src.utils.io_utils import to_numpy
from src.utils.json_utils import safe_json_dump
from src.utils.logging import (
    MetricLogger,
    experiment_log_files,
    get_logger,
    log_context,
)
from src.utils.reproducibility import collect_run_metadata, seed_everything

logger = get_logger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

__all__ = [
    "FineTuningPipeline",
    "FineTuningPipelineError",
    "create_finetuning_pipeline",
]

_METRIC_LEARNING_LOSSES: frozenset[str] = frozenset(
    {
        "triplet",
        "tripletloss",
        "contrastive",
        "contrastiveloss",
        "arcface",
        "arcfaceloss",
        "ntxent",
        "ntxentloss",
        "infonce",
        "multisimilarity",
        "multisimilarityloss",
        "multi_similarity",
        "clip",
        "cliploss",
    }
)


class FineTuningPipelineError(Exception):
    """Custom exception for fine-tuning pipeline errors."""


def _split_weight_decay_params(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    no_decay_terms: tuple[str, ...] = ("bn", "bias", "norm"),
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split trainable parameters into weight-decay and no-decay groups.

    Args:
        named_parameters: Iterable of ``(name, parameter)`` tuples.
        no_decay_terms: Substrings marking parameters excluded from weight decay.

    Returns:
        Tuple of ``(params_with_decay, params_no_decay)``.
    """
    with_decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if any(term in name for term in no_decay_terms):
            no_decay.append(param)
        else:
            with_decay.append(param)
    return with_decay, no_decay


class FineTuningPipeline:
    """Pipeline for fine-tuning vision and vision-language models.

    Attributes:
        config: Pipeline configuration dictionary.
        df: DataFrame with dataset records.
        experiment_name: Experiment identifier string.
        model_type: ``'vision'`` or ``'clip'``.
        dataset_dict: Dictionary containing dataset, DataLoaders, and sampler.
        model: Initialized model instance or ``None``.
        results: Dictionary storing experiment outputs and metrics.
    """

    def __init__(
        self,
        config: dict[str, Any],
        df: pd.DataFrame,
        experiment_name: str | None = None,
        model_type: str | None = None,
    ) -> None:
        """Initialize the fine-tuning pipeline.

        Args:
            config: Pipeline configuration dictionary.
            df: DataFrame with dataset records.
            experiment_name: Optional experiment name.
            model_type: Model type (``'vision'``, ``'clip'``, ``'multimodal'``,
                or ``'textual'``). Defaults to ``config['model_type']`` or
                ``DEFAULT_MODEL_TYPE``.
        """
        self.config = config
        self.df = df
        self.experiment_name = (
            experiment_name or f"finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        raw_type = model_type or str(config.get("model_type", DEFAULT_MODEL_TYPE))
        if raw_type in ("clip", "siglip", "multimodal", "textual"):
            self.model_type = "clip"
        elif raw_type == "hybrid":
            self.model_type = "hybrid"
        else:
            self.model_type = "vision"
        self.dataset_model_type = (
            str(config.get("model_type", "multimodal"))
            if self.model_type == "clip"
            else str(config.get("model_type", DEFAULT_MODEL_TYPE))
        )
        if self.model_type == "clip" and self.dataset_model_type == "vision":
            self.dataset_model_type = "multimodal"
        if self.model_type == "hybrid":
            self.dataset_model_type = "vision"
        self.dataset_dict: dict[str, Any] | None = None
        self.model: Any = None
        self.results: dict[str, Any] = {
            "config": config.copy(),
            "experiment_name": self.experiment_name,
            "start_time": datetime.now().isoformat(),
        }
        logger.info(
            f"Initialized FineTuningPipeline: {self.experiment_name} "
            f"(model_type={self.model_type})"
        )

    def create_dataset(self) -> None:
        """Create the dataset and DataLoaders with percentage-based splits."""
        augment = self.config.get("augment", DEFAULT_USE_AUGMENT)
        image_size = tuple(self.config.get("image_size", DEFAULT_RESIZE))
        train_transform = create_standard_transform(
            size=image_size,
            grayscale=self.config.get("grayscale", DEFAULT_GRAYSCALE),
            use_bbox=self.config.get("use_bbox", DEFAULT_USE_BBOX),
            augment=augment,
            augmentation_profile=str(
                self.config.get("augmentation_profile", DEFAULT_AUGMENTATION_PROFILE)
            ),
        )
        val_transform = create_standard_transform(
            size=image_size,
            grayscale=self.config.get("grayscale", DEFAULT_GRAYSCALE),
            use_bbox=self.config.get("use_bbox", DEFAULT_USE_BBOX),
            augment=False,
        )

        objective = self.config.get("objective", DEFAULT_OBJECTIVE)
        sampling_strategy = self.config.get("sampling_strategy", "standard")
        if sampling_strategy == "standard" and objective == "metric_learning":
            sampling_strategy = "pk"
            logger.info(
                f"Auto-configuring sampling_strategy='pk' for objective='{objective}'"
            )

        self.dataset_dict = create_car_dataset(
            df=self.df,
            views=self.config.get("views", DEFAULT_VIEWS),
            min_images=self.config.get("min_images", 5),
            train_ratio=self.config.get("train_ratio", 0.7),
            val_ratio=self.config.get("val_ratio", 0.2),
            test_ratio=self.config.get("test_ratio", 0.1),
            train_transform=train_transform,
            val_transform=val_transform,
            batch_size=self.config.get("batch_size", DEFAULT_BATCH_SIZE),
            num_workers=self.config.get("num_workers", DEFAULT_NUM_WORKERS),
            seed=self.config.get("seed", DEFAULT_SEED),
            sampling_strategy=sampling_strategy,
            p_classes=self.config.get("p_classes", DEFAULT_P),
            k_samples=self.config.get("k_samples", DEFAULT_K),
            class_granularity=self.config.get(
                "class_granularity", DEFAULT_CLASS_GRANULARITY
            ),
            model_type=self.dataset_model_type,
            description_include=self.config.get(
                "description_include", DEFAULT_DESCRIPTION_INCLUDE
            ),
            include_oneshot_in_test=self.config.get("include_oneshot_in_test", False),
            oneshot_ratio=self.config.get("oneshot_ratio", 0.1),
            data_root=self.config.get("data_root"),
            split_strategy=self.config.get("split_strategy", DEFAULT_SPLIT_STRATEGY),
            dynamic_train_pairing=bool(
                self.config.get("dynamic_train_pairing", DEFAULT_DYNAMIC_TRAIN_PAIRING)
            ),
            train_prompt_preset=str(
                self.config.get("train_prompt_preset", DEFAULT_TRAIN_PROMPT_PRESET)
            ),
            eval_prompt_preset=str(
                self.config.get("eval_prompt_preset", DEFAULT_EVAL_PROMPT_PRESET)
            ),
            prompt_dropout_prob=float(
                self.config.get("prompt_dropout_prob", DEFAULT_PROMPT_DROPOUT_PROB)
            ),
            custom_prompt_template=self.config.get("custom_prompt_template"),
            origin_map_path=self.config.get("origin_map_path"),
        )

        logger.info(
            f"Dataset created with objective='{objective}', "
            f"sampling_strategy='{sampling_strategy}'"
        )
        self.results["dataset_stats"] = self.dataset_dict[
            "dataset"
        ].get_dataset_statistics()

    def create_model(self) -> None:
        """Create and initialize the vision or CLIP model.

        Raises:
            FineTuningPipelineError: If the dataset has not been created yet.
        """
        if self.dataset_dict is None:
            raise FineTuningPipelineError(
                "Dataset not created. Run create_dataset() first."
            )

        device = torch.device(self.config.get("device", "cpu"))
        lora_kwargs: dict[str, Any] = {
            "use_lora": bool(self.config.get("use_lora", False)),
            "lora_r": int(self.config.get("lora_r", DEFAULT_LORA_R)),
            "lora_alpha": float(self.config.get("lora_alpha", DEFAULT_LORA_ALPHA)),
            "lora_dropout": float(
                self.config.get("lora_dropout", DEFAULT_LORA_DROPOUT)
            ),
            "lora_target_modules": self.config.get("lora_target_modules"),
            "lora_backend": str(self.config.get("lora_backend", "native")),
        }
        if self.model_type == "hybrid":
            cnn_name = self.config.get("cnn_model_name")
            vit_name = self.config.get("transformer_model_name")
            if not cnn_name or not vit_name:
                raise FineTuningPipelineError(
                    "Hybrid models require both 'cnn_model_name' and "
                    "'transformer_model_name'."
                )
            self.model = create_hybrid_model(
                cnn_model_name=str(cnn_name),
                transformer_model_name=str(vit_name),
                cnn_weights=self.config.get("cnn_weights", DEFAULT_WEIGHTS),
                transformer_weights=self.config.get(
                    "transformer_weights", DEFAULT_WEIGHTS
                ),
                fusion_type=str(self.config.get("fusion_type", DEFAULT_FUSION_TYPE)),
                fusion_dim=int(self.config.get("fusion_dim", DEFAULT_FUSION_DIM)),
                dropout=float(self.config.get("fusion_dropout", 0.1)),
                freeze_cnn=bool(self.config.get("freeze_cnn", False)),
                freeze_transformer=bool(self.config.get("freeze_transformer", False)),
                pooling=str(self.config.get("pooling", "cls")),
                device=device,
                objective=self.config.get("objective", DEFAULT_OBJECTIVE),
                dataset_dict=self.dataset_dict,
                batch_size=self.config.get("batch_size", DEFAULT_BATCH_SIZE),
                num_workers=self.config.get("num_workers", DEFAULT_NUM_WORKERS),
                pin_memory=self.config.get("pin_memory", DEFAULT_PIN_MEMORY),
                name=f"hybrid_{self.experiment_name}",
                **lora_kwargs,
            )
        elif self.model_type == "vision":
            model_name = self.config.get("model_name", DEFAULT_MODEL_NAME)
            self.model = create_vision_model(
                name=f"{model_name}_{self.experiment_name}",
                model_name=model_name,
                weights=self.config.get("weights", DEFAULT_WEIGHTS),
                device=device,
                objective=self.config.get("objective", DEFAULT_OBJECTIVE),
                dataset_dict=self.dataset_dict,
                batch_size=self.config.get("batch_size", DEFAULT_BATCH_SIZE),
                num_workers=self.config.get("num_workers", DEFAULT_NUM_WORKERS),
                pin_memory=self.config.get("pin_memory", DEFAULT_PIN_MEMORY),
                pooling=str(self.config.get("pooling", "cls")),
                use_bnneck=bool(self.config.get("use_bnneck", DEFAULT_USE_BNNECK)),
                reid_num_stripes=int(
                    self.config.get("reid_num_stripes", DEFAULT_REID_NUM_STRIPES)
                ),
                **lora_kwargs,
            )
        else:
            model_name = self.config.get("model_name", DEFAULT_CLIP_MODEL_NAME)
            self.model = create_clip_model(
                name=f"{model_name}_{self.experiment_name}",
                model_name=model_name,
                device=device,
                objective=self.config.get("objective", "CLIP"),
                dataset_dict=self.dataset_dict,
                batch_size=self.config.get("batch_size", DEFAULT_BATCH_SIZE),
                num_workers=self.config.get("num_workers", DEFAULT_NUM_WORKERS),
                pin_memory=self.config.get("pin_memory", DEFAULT_PIN_MEMORY),
                loss_type=str(
                    self.config.get("multimodal_loss", DEFAULT_MULTIMODAL_LOSS)
                ),
                multi_positive=bool(self.config.get("multi_positive", False)),
                use_learnable_temperature=bool(
                    self.config.get("use_learnable_temperature", True)
                ),
                embedding_mode=str(
                    self.config.get("embedding_mode", DEFAULT_EMBEDDING_MODE)
                ),
                **lora_kwargs,
            )

        pretrained_ckpt = self.config.get("pretrained_checkpoint")
        if pretrained_ckpt and self.model_type == "vision":
            load_info = load_backbone_checkpoint(
                self.model.model, pretrained_ckpt, strict=False
            )
            self.results["pretrained_checkpoint"] = load_info

        if self.config.get("compile_model", False) and hasattr(torch, "compile"):
            self.model.model = torch.compile(self.model.model)
            logger.info("Compiled backbone model with torch.compile")

        self.results["model_info"] = self.model.get_model_info()

    def _extract_and_record_embeddings(
        self,
        result_key: str,
        embeddings_key: str,
        label: str,
    ) -> torch.Tensor:
        """Extract validation embeddings and store evaluation results.

        Args:
            result_key: Key in ``self.results`` for metadata and metrics.
            embeddings_key: Key in ``self.results`` for the embeddings tensor.
            label: Human-readable label for log output.

        Returns:
            Extracted embeddings tensor.

        Raises:
            FineTuningPipelineError: If the model has not been created.
        """
        if self.model is None:
            raise FineTuningPipelineError(
                "Model not created. Run create_model() first."
            )

        logger.info(f"Extracting {label} embeddings...")
        embeddings: torch.Tensor = self.model.extract_val_embeddings()
        evaluation = self.model.evaluate()

        result_entry: dict[str, Any] = {
            "embeddings_shape": list(embeddings.shape),
            "evaluation": evaluation,
        }
        self.results[embeddings_key] = embeddings

        extract_test = bool(
            self.config.get("extract_test_embeddings", DEFAULT_EXTRACT_TEST_EMBEDDINGS)
        )
        if (
            extract_test
            and self.dataset_dict is not None
            and len(self.dataset_dict["dataset"].test_samples) > 0
            and hasattr(self.model, "extract_test_embeddings")
        ):
            logger.info(f"Extracting {label} held-out test embeddings...")
            test_embeddings: torch.Tensor = self.model.extract_test_embeddings()
            self.results[f"{result_key}_test_embeddings"] = test_embeddings
            result_entry["test_embeddings_shape"] = list(test_embeddings.shape)
            logger.info(
                f"{label.capitalize()} test embeddings extracted: "
                f"{test_embeddings.shape}"
            )

        self.results[result_key] = result_entry

        logger.info(f"{label.capitalize()} embeddings extracted: {embeddings.shape}")
        if "accuracy" in evaluation:
            logger.info(f"{label.capitalize()} accuracy: {evaluation['accuracy']:.4f}")
        elif "recall@1" in evaluation:
            logger.info(f"{label.capitalize()} Recall@1: {evaluation['recall@1']:.4f}")
            logger.info(f"{label.capitalize()} Recall@5: {evaluation['recall@5']:.4f}")

        return embeddings

    def extract_baseline_embeddings(self) -> torch.Tensor:
        """Extract and record embeddings before fine-tuning.

        Returns:
            Baseline embeddings tensor.
        """
        return self._extract_and_record_embeddings(
            "baseline", "baseline_embeddings", "baseline"
        )

    def extract_finetuned_embeddings(self) -> torch.Tensor:
        """Extract and record embeddings after fine-tuning.

        Returns:
            Fine-tuned embeddings tensor.
        """
        return self._extract_and_record_embeddings(
            "finetuned", "finetuned_embeddings", "post fine-tuning"
        )

    def _resolve_checkpoint_dir(
        self,
        experiment_dir: Path | None = None,
    ) -> Path | None:
        """Resolve checkpoint directory from config, Vertex AI env, or output dir."""
        configured = self.config.get("checkpoint_dir")
        if configured:
            return Path(configured)
        env_dir = os.environ.get("AIP_CHECKPOINT_DIR")
        if env_dir:
            return Path(env_dir)
        if experiment_dir is not None:
            return experiment_dir / "checkpoints"
        return None

    def _resolve_resume_path(
        self,
        checkpoint_dir: Path | None,
        resume_from: str | Path | None = None,
    ) -> Path | None:
        """Resolve ``resume_from`` (supporting ``'auto'`` latest checkpoint lookup)."""
        raw = resume_from if resume_from is not None else self.config.get("resume_from")
        if not raw:
            return None
        if str(raw) == "auto":
            if checkpoint_dir is None:
                return None
            candidate = checkpoint_dir / "latest_checkpoint.pth"
            return candidate if candidate.exists() else None
        return Path(raw)

    def run_finetuning(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
        resume_from: str | Path | None = None,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Run fine-tuning for the configured vision or CLIP model.

        Args:
            checkpoint_dir: Optional directory for resumable/best checkpoints.
            resume_from: Optional checkpoint path or ``'auto'`` to resume.
            epoch_callback: Optional callback invoked after each epoch with
                ``(epoch_index, metrics_dict)`` (e.g., for Optuna pruning).

        Returns:
            Training history dictionary.

        Raises:
            FineTuningPipelineError: If model or dataset is missing or invalid.
            ValueError: If a CLIP phase type is unsupported.
        """
        if self.model is None:
            raise FineTuningPipelineError(
                "Model not created. Run create_model() first."
            )

        resolved_ckpt_dir = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else self._resolve_checkpoint_dir()
        )
        resolved_resume = self._resolve_resume_path(
            resolved_ckpt_dir, resume_from=resume_from
        )

        if self.model_type in ("vision", "hybrid"):
            return self._run_vision_finetuning(
                checkpoint_dir=resolved_ckpt_dir,
                resume_from=resolved_resume,
                epoch_callback=epoch_callback,
            )
        return self._run_clip_finetuning(
            checkpoint_dir=resolved_ckpt_dir,
            resume_from=resolved_resume,
            epoch_callback=epoch_callback,
        )

    def _run_vision_finetuning(
        self,
        *,
        checkpoint_dir: Path | None = None,
        resume_from: Path | None = None,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute fine-tuning for a vision model.

        Returns:
            Training history dictionary.

        Raises:
            FineTuningPipelineError: If dataset is missing or loss/objective mismatch.
        """
        if self.dataset_dict is None:
            raise FineTuningPipelineError("Dataset not created.")

        criterion_config = self.config.get("finetune_criterion", {})
        if isinstance(criterion_config, str):
            criterion_config = {"type": criterion_config}

        loss_type = str(criterion_config.get("type", DEFAULT_FINETUNE_CRITERION))
        loss_type_lower = loss_type.lower()
        if (
            loss_type_lower
            in (
                "triplet",
                "tripletloss",
                "contrastive",
                "contrastiveloss",
                "ntxent",
                "ntxentloss",
                "infonce",
                "multi_similarity",
                "multisimilarity",
                "multisimilarityloss",
                "arcface",
                "arcfaceloss",
            )
            and self.model.objective != "metric_learning"
        ):
            raise FineTuningPipelineError(
                f"Loss '{loss_type}' requires objective='metric_learning', "
                f"but the model has objective='{self.model.objective}'"
            )

        use_bnneck = bool(self.config.get("use_bnneck", DEFAULT_USE_BNNECK))
        if use_bnneck and self.model_type == "vision":
            num_views = len(self.config.get("views", ["front"]))
            actual_embedding_dim = self.model.embedding_dim * num_views
            num_training_classes = self.dataset_dict[
                "dataset"
            ].get_num_classes_for_training()
            criterion: torch.nn.Module = CompositeReIDLoss(
                num_classes=num_training_classes,
                embedding_dim=actual_embedding_dim,
                metric_loss_type=loss_type,
                id_weight=float(
                    self.config.get("reid_id_weight", DEFAULT_REID_ID_WEIGHT)
                ),
                metric_weight=float(
                    self.config.get("reid_metric_weight", DEFAULT_REID_METRIC_WEIGHT)
                ),
                center_weight=float(
                    self.config.get("reid_center_weight", DEFAULT_REID_CENTER_WEIGHT)
                ),
                label_smoothing=float(
                    self.config.get(
                        "reid_label_smoothing", DEFAULT_REID_LABEL_SMOOTHING
                    )
                ),
                metric_loss_kwargs=criterion_config,
            )
            logger.info(
                "Criterion 'CompositeReIDLoss' created (metric_loss=%s, classes=%d)",
                loss_type,
                num_training_classes,
            )
        elif loss_type_lower in _METRIC_LEARNING_LOSSES:
            num_views = len(self.config.get("views", ["front"]))
            actual_embedding_dim = self.model.embedding_dim * num_views
            num_training_classes = self.dataset_dict[
                "dataset"
            ].get_num_classes_for_training()
            criterion = create_metric_learning_loss(
                loss_type=loss_type,
                num_classes=num_training_classes,
                embedding_dim=actual_embedding_dim,
                **criterion_config,
            )
            logger.info(
                f"Criterion '{loss_type}' created using pytorch-metric-learning "
                f"(classes: {num_training_classes})"
            )
        else:
            if self.model.objective != "classification":
                logger.warning(
                    f"Using criterion '{loss_type}' with "
                    f"objective='{self.model.objective}'. "
                    "Consider using an appropriate metric-learning criterion instead."
                )
            criterion_cls = getattr(torch.nn, loss_type)
            criterion = criterion_cls()
            logger.info(f"Criterion '{loss_type}' created using torch.nn")

        criterion.to(self.model.device)

        optimizer_type = self.config.get(
            "finetune_optimizer_type", DEFAULT_FINETUNE_OPTIMIZER_TYPE
        )
        base_lr = float(self.config.get("finetune_backbone_lr", DEFAULT_BACKBONE_LR))
        head_lr = float(self.config.get("finetune_head_lr", DEFAULT_HEAD_LR))
        weight_decay = float(
            self.config.get("finetune_optimizer_weight_decay", DEFAULT_WEIGHT_DECAY)
        )

        head_decay, head_no_decay = _split_weight_decay_params(
            self.model.head_layer.named_parameters()
        )
        criterion_decay, criterion_no_decay = _split_weight_decay_params(
            criterion.named_parameters()
        )

        if self.model_type == "hybrid":
            cnn_lr = float(self.config.get("cnn_lr") or base_lr)
            vit_lr = float(self.config.get("transformer_lr") or base_lr)
            fus_lr = float(self.config.get("fusion_lr") or head_lr)
            cnn_decay, cnn_no_decay = _split_weight_decay_params(
                self.model.model.cnn_named_parameters()
            )
            vit_decay, vit_no_decay = _split_weight_decay_params(
                self.model.model.transformer_named_parameters()
            )
            fus_decay, fus_no_decay = _split_weight_decay_params(
                self.model.model.fusion_named_parameters()
            )
            optimizer_groups = [
                {"params": cnn_decay, "lr": cnn_lr, "weight_decay": weight_decay},
                {"params": cnn_no_decay, "lr": cnn_lr, "weight_decay": 0.0},
                {"params": vit_decay, "lr": vit_lr, "weight_decay": weight_decay},
                {"params": vit_no_decay, "lr": vit_lr, "weight_decay": 0.0},
                {"params": fus_decay, "lr": fus_lr, "weight_decay": weight_decay},
                {"params": fus_no_decay, "lr": fus_lr, "weight_decay": 0.0},
                {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
                {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
            ]
            optimizer_groups = [g for g in optimizer_groups if g["params"]]
        else:
            backbone_decay, backbone_no_decay = _split_weight_decay_params(
                self.model.model.named_parameters()
            )
            optimizer_groups = [
                {
                    "params": backbone_decay,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                },
                {"params": backbone_no_decay, "lr": base_lr, "weight_decay": 0.0},
                {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
                {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
            ]
        if criterion_decay or criterion_no_decay:
            criterion_lr = head_lr if head_lr > 0 else base_lr
            if criterion_decay:
                optimizer_groups.append(
                    {
                        "params": criterion_decay,
                        "lr": criterion_lr,
                        "weight_decay": weight_decay,
                    }
                )
            if criterion_no_decay:
                optimizer_groups.append(
                    {
                        "params": criterion_no_decay,
                        "lr": criterion_lr,
                        "weight_decay": 0.0,
                    }
                )

        optimizer_cls = getattr(torch.optim, optimizer_type)
        optimizer = optimizer_cls(optimizer_groups)

        scheduler: Any = None
        configured_warmup_epochs = self.config.get(
            "warmup_epochs", DEFAULT_WARMUP_EPOCHS
        )
        model_warmup_epochs = configured_warmup_epochs
        if self.config.get("use_scheduler", DEFAULT_USE_SCHEDULER):
            scheduler_type = self.config.get("scheduler_type", DEFAULT_SCHEDULER_TYPE)
            num_epochs = self.config.get("finetune_epochs", DEFAULT_FINETUNE_EPOCHS)

            if scheduler_type == "cosine_warmup":
                warmup_scheduler = LinearLR(
                    optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=configured_warmup_epochs,
                )
                cosine_scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, num_epochs - configured_warmup_epochs),
                    eta_min=base_lr * 0.01,
                )
                scheduler = SequentialLR(
                    optimizer,
                    schedulers=[warmup_scheduler, cosine_scheduler],
                    milestones=[configured_warmup_epochs],
                )
                # SequentialLR already handles warmup; avoid double warmup in model.
                model_warmup_epochs = 0
                logger.info(
                    f"Using cosine scheduler with warmup: {configured_warmup_epochs} "
                    f"warmup epochs, {num_epochs - configured_warmup_epochs} cosine "
                    "epochs"
                )
            elif scheduler_type == "reduce_on_plateau":
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=3,
                    min_lr=base_lr * 0.001,
                )
                logger.info("Using ReduceLROnPlateau scheduler")
            else:
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=num_epochs,
                    eta_min=base_lr * 0.01,
                )
                logger.info("Using standard CosineAnnealingLR scheduler")

        early_stopping = None
        if self.config.get("use_early_stopping", DEFAULT_USE_EARLY_STOPPING):
            early_stopping = {
                "patience": self.config.get("patience", DEFAULT_PATIENCE),
                "min_delta": 0.0001,
                "restore_best_weights": True,
            }

        training_history: dict[str, Any] = self.model.finetune(
            criterion=criterion,
            optimizer=optimizer,
            epochs=self.config.get("finetune_epochs", DEFAULT_FINETUNE_EPOCHS),
            warmup_epochs=model_warmup_epochs,
            scheduler=scheduler,
            early_stopping=early_stopping,
            checkpoint_dir=checkpoint_dir,
            use_amp=self.config.get("use_amp", DEFAULT_USE_AMP),
            amp_dtype=str(self.config.get("amp_dtype", "float16")),
            gradient_clip_value=self.config.get(
                "gradient_clip_value", DEFAULT_GRADIENT_CLIP_VALUE
            ),
            resume_from=resume_from,
            epoch_callback=epoch_callback,
            invariance_loss_weight=float(
                self.config.get(
                    "invariance_loss_weight", DEFAULT_INVARIANCE_LOSS_WEIGHT
                )
            ),
        )

        self.results["finetuning"] = {
            "training_history": training_history,
            "final_train_loss": training_history["train_loss"][-1],
            "final_val_loss": training_history["val_loss"][-1],
            "final_val_accuracy": training_history["val_accuracy"][-1],
            "best_val_accuracy": max(training_history["val_accuracy"]),
            "total_epochs": len(training_history["train_loss"]),
        }
        return training_history

    def _run_clip_finetuning(
        self,
        *,
        checkpoint_dir: Path | None = None,
        resume_from: Path | None = None,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute phased fine-tuning for a CLIP model.

        Returns:
            Dictionary mapping phase names to their training histories.

        Raises:
            ValueError: If a phase type is unsupported.
        """
        use_amp = self.config.get("use_amp", DEFAULT_USE_AMP)
        clip_finetuning_phases = self.config.get(
            "clip_finetuning_phases", CLIP_DEFAULT_FINETUNING_PHASES
        )
        optimizer_type = self.config.get(
            "finetune_optimizer_type", DEFAULT_FINETUNE_OPTIMIZER_TYPE
        )
        weight_decay = float(
            self.config.get("finetune_optimizer_weight_decay", DEFAULT_WEIGHT_DECAY)
        )
        optimizer_cls = getattr(torch.optim, optimizer_type)

        training_history: dict[str, Any] = {}
        aux_weight = float(self.config.get("auxiliary_metric_weight", 0.0))
        aux_cfg = self.config.get("auxiliary_metric_criterion")
        aux_criterion: torch.nn.Module | None = None
        if aux_cfg and aux_weight > 0.0:
            aux_dict = {"type": aux_cfg} if isinstance(aux_cfg, str) else dict(aux_cfg)
            aux_type = str(aux_dict.pop("type"))
            aux_criterion = create_metric_learning_loss(aux_type, **aux_dict).to(
                self.model.device
            )

        for phase_name, phase_params in clip_finetuning_phases.items():
            logger.info(f"Starting phase: {phase_name}")
            phase_type = str(phase_params.get("type", "text"))
            phase_lr = float(phase_params.get("lr", 1e-5))
            phase_num_vision_layers = int(phase_params.get("num_vision_layers", 1))
            phase_num_text_layers = int(phase_params.get("num_text_layers", -1))
            phase_grad_accum = int(
                phase_params.get(
                    "grad_accum_steps",
                    self.config.get("grad_accum_steps", DEFAULT_GRAD_ACCUM_STEPS),
                )
            )

            if phase_type == "text":
                self.model.unfreeze_text_encoder(num_layers=phase_num_text_layers)
                params_with_decay, params_no_decay = _split_weight_decay_params(
                    self.model.model.named_parameters(),
                    no_decay_terms=("bias", "bn", "norm", "ln"),
                )
                optimizer_groups: list[dict[str, Any]] = [
                    {
                        "params": params_with_decay,
                        "lr": phase_lr,
                        "weight_decay": weight_decay,
                    },
                    {"params": params_no_decay, "lr": phase_lr, "weight_decay": 0.0},
                ]
            elif phase_type == "vision":
                self.model.unfreeze_vision_final_layers(
                    num_layers=phase_num_vision_layers
                )
                params_with_decay, params_no_decay = _split_weight_decay_params(
                    self.model.model.named_parameters(),
                    no_decay_terms=("bias", "bn", "norm", "ln"),
                )
                optimizer_groups = [
                    {
                        "params": params_with_decay,
                        "lr": phase_lr,
                        "weight_decay": weight_decay,
                    },
                    {"params": params_no_decay, "lr": phase_lr, "weight_decay": 0.0},
                ]
            elif phase_type in ("joint", "both"):
                self.model.unfreeze_joint(
                    num_vision_layers=phase_num_vision_layers,
                    num_text_layers=phase_num_text_layers,
                    train_logit_scale=bool(
                        phase_params.get(
                            "train_logit_scale",
                            self.config.get("use_learnable_temperature", True),
                        )
                    ),
                )
                optimizer_groups = self.model.get_parameter_groups(
                    vision_lr=float(phase_params.get("vision_lr", phase_lr)),
                    text_lr=float(phase_params.get("text_lr", phase_lr)),
                    projection_lr=(
                        float(phase_params["projection_lr"])
                        if "projection_lr" in phase_params
                        else None
                    ),
                    temperature_lr=(
                        float(phase_params["temperature_lr"])
                        if "temperature_lr" in phase_params
                        else None
                    ),
                    weight_decay=weight_decay,
                )
            else:
                raise ValueError(f"Phase type '{phase_type}' is not supported.")

            optimizer = optimizer_cls(optimizer_groups)

            params_info = self.model.get_trainable_params_count()
            logger.info(
                f"Phase '{phase_type}': {params_info['trainable']:,} trainable "
                f"parameters out of {params_info['total']:,} total"
            )

            phase_ckpt_dir = (
                checkpoint_dir / phase_name.replace(" ", "_")
                if checkpoint_dir is not None
                else None
            )
            training_history[phase_name] = self.model.finetune(
                optimizer=optimizer,
                epochs=int(phase_params.get("epochs", 5)),
                warmup_steps=int(phase_params.get("warmup_steps", 200)),
                early_stopping=phase_params.get("early_stopping"),
                save_best=bool(phase_params.get("save_best", True)),
                checkpoint_dir=phase_ckpt_dir,
                use_amp=use_amp,
                amp_dtype=str(self.config.get("amp_dtype", "float16")),
                resume_from=resume_from,
                grad_accum_steps=phase_grad_accum,
                auxiliary_metric_criterion=aux_criterion,
                auxiliary_metric_weight=aux_weight,
                epoch_callback=epoch_callback,
            )
            logger.info(f"Phase {phase_name} complete")

        self.results["finetuning"] = {"training_history": training_history}
        return training_history

    def save_results(
        self,
        save_dir: str | Path = "results",
        *,
        output_dir: str | Path | None = None,
    ) -> Path:
        """Save Stage 1 experiment artifacts to a plain directory.

        Writes extracted embeddings, model checkpoint, training history, and
        self-contained validation split metadata (``labels.npy`` and
        ``split_metadata.json``) so Stage 2 CPU clustering can run without
        reconstructing PyTorch DataLoaders.

        Args:
            save_dir: Base output directory when ``output_dir`` is omitted.
            output_dir: Optional exact experiment output directory.

        Returns:
            Path to the experiment directory.
        """
        experiment_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(save_dir) / self.experiment_name
        )
        experiment_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving results to: {experiment_dir}")

        safe_json_dump(self.config, experiment_dir / "config.json")
        self.results["end_time"] = datetime.now().isoformat()

        results_for_json = self.results.copy()
        baseline_embeddings = results_for_json.pop("baseline_embeddings", None)
        finetuned_embeddings = results_for_json.pop("finetuned_embeddings", None)
        baseline_test_embeddings = results_for_json.pop(
            "baseline_test_embeddings", None
        )
        finetuned_test_embeddings = results_for_json.pop(
            "finetuned_test_embeddings", None
        )
        training_history = (
            results_for_json["finetuning"].get("training_history")
            if "finetuning" in results_for_json
            else None
        )

        safe_json_dump(results_for_json, experiment_dir / "results.json")

        if baseline_embeddings is not None:
            np.save(
                experiment_dir / "baseline_embeddings.npy",
                to_numpy(baseline_embeddings, np.float32),
            )
        if finetuned_embeddings is not None:
            np.save(
                experiment_dir / "finetuned_embeddings.npy",
                to_numpy(finetuned_embeddings, np.float32),
            )
        if baseline_test_embeddings is not None:
            np.save(
                experiment_dir / "baseline_test_embeddings.npy",
                to_numpy(baseline_test_embeddings, np.float32),
            )
        if finetuned_test_embeddings is not None:
            np.save(
                experiment_dir / "finetuned_test_embeddings.npy",
                to_numpy(finetuned_test_embeddings, np.float32),
            )
        if training_history is not None:
            torch.save(training_history, experiment_dir / "training_history.pt")
        if self.model is not None:
            self.model.save_model(experiment_dir / "model.pth")

        if self.dataset_dict is not None:
            dataset_obj = self.dataset_dict["dataset"]
            split_meta = dataset_obj.get_split_metadata("val")
            np.save(experiment_dir / "labels.npy", split_meta["labels"])
            safe_json_dump(
                {
                    "split": split_meta["split"],
                    "class_names": split_meta["class_names"],
                    "samples": split_meta["samples"],
                },
                experiment_dir / "split_metadata.json",
            )
            extract_test = bool(
                self.config.get(
                    "extract_test_embeddings", DEFAULT_EXTRACT_TEST_EMBEDDINGS
                )
            )
            if extract_test and len(dataset_obj.test_samples) > 0:
                test_meta = dataset_obj.get_split_metadata("test")
                np.save(experiment_dir / "test_labels.npy", test_meta["labels"])
                safe_json_dump(
                    {
                        "split": test_meta["split"],
                        "class_names": test_meta["class_names"],
                        "samples": test_meta["samples"],
                        "includes_oneshot": bool(dataset_obj.include_oneshot_in_test),
                    },
                    experiment_dir / "test_split_metadata.json",
                )

        if "dataset_stats" in self.results:
            stats_flat: dict[str, Any] = {}
            for key, value in self.results["dataset_stats"].items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, dict):
                            for subsubkey, subsubvalue in subvalue.items():
                                stats_flat[f"{key}_{subkey}_{subsubkey}"] = subsubvalue
                        else:
                            stats_flat[f"{key}_{subkey}"] = subvalue
                else:
                    stats_flat[key] = value
            pd.DataFrame([stats_flat]).to_csv(
                experiment_dir / "dataset_stats.csv", index=False
            )

        logger.info(f"Results saved to directory: {experiment_dir}")
        return experiment_dir

    def _run_ssl_pipeline(
        self,
        save_dir: Path,
        *,
        metric_logger: MetricLogger | None = None,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Run self-supervised pretraining and optionally extract embeddings."""
        from src.data.ssl_transforms import create_ssl_transform
        from src.data.unlabeled_dataset import create_unlabeled_dataloader
        from src.models.ssl_model import create_ssl_model

        save_dir.mkdir(parents=True, exist_ok=True)
        ssl_method = str(self.config.get("ssl_method", DEFAULT_SSL_METHOD))
        image_size = tuple(self.config.get("image_size", DEFAULT_RESIZE))
        grayscale = bool(self.config.get("grayscale", DEFAULT_GRAYSCALE))
        transform = create_ssl_transform(
            method=ssl_method,
            image_size=image_size,
            grayscale=grayscale,
            n_local_crops=int(
                self.config.get("ssl_local_crops", DEFAULT_SSL_LOCAL_CROPS)
            ),
            local_size=int(self.config.get("ssl_local_size", DEFAULT_SSL_LOCAL_SIZE)),
        )

        unlabeled_dir = self.config.get("unlabeled_data_dir")
        data_root = self.config.get("data_root")
        use_bbox = bool(self.config.get("use_bbox", DEFAULT_USE_BBOX))
        batch_size = int(self.config.get("batch_size", DEFAULT_BATCH_SIZE))
        num_workers = int(self.config.get("num_workers", DEFAULT_NUM_WORKERS))
        pin_memory = bool(self.config.get("pin_memory", DEFAULT_PIN_MEMORY))

        dataloader = create_unlabeled_dataloader(
            image_dir=unlabeled_dir if unlabeled_dir else None,
            df=None if unlabeled_dir else self.df,
            transform=transform,
            data_root=data_root,
            use_bbox=use_bbox,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        model_name = str(self.config.get("model_name", DEFAULT_MODEL_NAME))
        ssl_model = create_ssl_model(
            model_name=model_name,
            ssl_method=ssl_method,
            weights=self.config.get("weights", DEFAULT_WEIGHTS),
            pooling=str(self.config.get("pooling", "cls")),
            device=torch.device(self.config.get("device", "cpu")),
            proj_dim=int(self.config.get("ssl_proj_dim", DEFAULT_SSL_PROJ_DIM)),
            hidden_dim=int(self.config.get("ssl_hidden_dim", DEFAULT_SSL_HIDDEN_DIM)),
            temperature=float(
                self.config.get("ssl_temperature", DEFAULT_SSL_TEMPERATURE)
            ),
            ema_momentum=float(
                self.config.get("ssl_ema_momentum", DEFAULT_SSL_EMA_MOMENTUM)
            ),
            out_dim=int(self.config.get("ssl_out_dim", DEFAULT_SSL_OUT_DIM)),
            student_temp=float(
                self.config.get("ssl_student_temp", DEFAULT_SSL_STUDENT_TEMP)
            ),
            teacher_temp=float(
                self.config.get("ssl_teacher_temp", DEFAULT_SSL_TEACHER_TEMP)
            ),
            center_momentum=float(
                self.config.get("ssl_center_momentum", DEFAULT_SSL_CENTER_MOMENTUM)
            ),
        )
        self.model = ssl_model

        checkpoint_dir = self._resolve_checkpoint_dir(save_dir)
        history = ssl_model.train_ssl(
            dataloader,
            epochs=int(self.config.get("finetune_epochs", DEFAULT_FINETUNE_EPOCHS)),
            lr=float(self.config.get("finetune_backbone_lr", DEFAULT_BACKBONE_LR)),
            weight_decay=float(
                self.config.get("finetune_optimizer_weight_decay", DEFAULT_WEIGHT_DECAY)
            ),
            warmup_epochs=int(self.config.get("warmup_epochs", DEFAULT_WARMUP_EPOCHS)),
            use_amp=bool(self.config.get("use_amp", DEFAULT_USE_AMP)),
            amp_dtype=str(self.config.get("amp_dtype", "float16")),
            gradient_clip_value=self.config.get(
                "gradient_clip_value", DEFAULT_GRADIENT_CLIP_VALUE
            ),
            checkpoint_dir=checkpoint_dir,
            resume_from=self.config.get("resume_from"),
            epoch_callback=epoch_callback,
        )

        backbone_path = ssl_model.save_backbone(save_dir / "ssl_backbone.pth")
        if metric_logger is not None:
            metric_logger.log_artifact(backbone_path)

        best_loss = float(history["best_loss"])
        self.results["finetuning"] = {"training_history": history}
        self.results["finetuned"] = {
            "evaluation": {"train_loss": best_loss, "val_loss": best_loss},
            "ssl_backbone_path": str(backbone_path),
        }
        self.results["summary"] = {
            "metric_name": "train_loss",
            "best_loss": best_loss,
            "best_epoch": int(history["best_epoch"]),
            "objective": "ssl",
            "ssl_method": ssl_method,
        }

        # Optional zero-label embedding export when a labeled CompCars DF is provided
        if self.df is not None and not self.df.empty and "make" in self.df.columns:
            try:
                self.create_dataset()
                if self.dataset_dict is not None:
                    val_emb = ssl_model.extract_embeddings(
                        self.dataset_dict["val_loader"]
                    )
                    np.save(
                        save_dir / "finetuned_embeddings.npy",
                        to_numpy(val_emb, np.float32),
                    )
                    dataset_obj = self.dataset_dict["dataset"]
                    split_meta = dataset_obj.get_split_metadata("val")
                    np.save(save_dir / "labels.npy", split_meta["labels"])
                    safe_json_dump(
                        {
                            "split": split_meta["split"],
                            "class_names": split_meta["class_names"],
                            "samples": split_meta["samples"],
                        },
                        save_dir / "split_metadata.json",
                    )
                    self.results["finetuned"]["embeddings_shape"] = list(val_emb.shape)
                    extract_test = bool(
                        self.config.get(
                            "extract_test_embeddings", DEFAULT_EXTRACT_TEST_EMBEDDINGS
                        )
                    )
                    if extract_test and len(dataset_obj.test_samples) > 0:
                        test_emb = ssl_model.extract_embeddings(
                            self.dataset_dict["test_loader"]
                        )
                        np.save(
                            save_dir / "finetuned_test_embeddings.npy",
                            to_numpy(test_emb, np.float32),
                        )
                        test_meta = dataset_obj.get_split_metadata("test")
                        np.save(save_dir / "test_labels.npy", test_meta["labels"])
                        safe_json_dump(
                            {
                                "split": test_meta["split"],
                                "class_names": test_meta["class_names"],
                                "samples": test_meta["samples"],
                                "includes_oneshot": bool(
                                    dataset_obj.include_oneshot_in_test
                                ),
                            },
                            save_dir / "test_split_metadata.json",
                        )
                        self.results["finetuned"]["test_embeddings_shape"] = list(
                            test_emb.shape
                        )
            except Exception as exc:
                logger.warning(
                    "Skipping optional SSL embedding extraction on labeled DF: %s",
                    exc,
                )

        safe_json_dump(self.config, save_dir / "config.json")
        self.results["end_time"] = datetime.now().isoformat()
        safe_json_dump(self.results, save_dir / "results.json")
        if metric_logger is not None:
            metric_logger.log_summary(self.results["summary"])
            metric_logger.log_artifact(save_dir / "results.json")
        self.results["saved_to"] = str(save_dir)
        return self.results

    def run_full_pipeline(
        self,
        save_dir: str | Path = "results",
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute the full Stage 1 fine-tuning and extraction pipeline.

        Also records structured logs and ML metrics (``run.log``,
        ``events.jsonl``, and ``metrics.jsonl``) inside the experiment
        directory.

        Args:
            save_dir: Base output directory when ``output_dir`` is omitted.
            output_dir: Optional exact experiment output directory.

        Returns:
            Dictionary containing all results and summary metrics.

        Raises:
            FineTuningPipelineError: If any stage fails.
        """
        experiment_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(save_dir) / self.experiment_name
        )
        with (
            log_context(stage="training", experiment=self.experiment_name),
            experiment_log_files(experiment_dir),
            MetricLogger(
                experiment_dir / "metrics.jsonl",
                logger=logger,
                mlflow_tracking_uri=self.config.get("mlflow_tracking_uri"),
                mlflow_experiment_name=str(
                    self.config.get(
                        "mlflow_experiment_name", DEFAULT_MLFLOW_EXPERIMENT_NAME
                    )
                ),
                mlflow_run_name=self.experiment_name,
            ) as metric_logger,
        ):
            seed = int(self.config.get("seed", DEFAULT_SEED))
            seed_everything(seed)
            self.results["provenance"] = collect_run_metadata()
            logger.info(f"Starting full pipeline: {self.experiment_name}")
            metric_logger.log_hyperparams(self.config)
            try:
                if str(self.config.get("objective", "")).lower() == "ssl":
                    return self._run_ssl_pipeline(
                        experiment_dir, metric_logger=metric_logger
                    )
                checkpoint_dir = self._resolve_checkpoint_dir(experiment_dir)
                self.create_dataset()
                self.create_model()
                baseline_emb = self.extract_baseline_embeddings()
                self.run_finetuning(checkpoint_dir=checkpoint_dir)
                finetuned_emb = self.extract_finetuned_embeddings()

                if metric_logger.tensorboard_dir is not None:
                    tb_metadata: list[str] | None = None
                    val_ds = getattr(self, "val_dataset", None)
                    if val_ds is not None and hasattr(val_ds, "samples"):
                        tb_metadata = [str(s[0]) for s in val_ds.samples if len(s) >= 1]
                    metric_logger.log_embeddings(
                        baseline_emb,
                        metadata=tb_metadata,
                        tag="baseline_embeddings",
                        global_step=0,
                    )
                    metric_logger.log_embeddings(
                        finetuned_emb,
                        metadata=tb_metadata,
                        tag="finetuned_embeddings",
                        global_step=1,
                    )

                baseline_eval = self.results["baseline"]["evaluation"]
                finetuned_eval = self.results["finetuned"]["evaluation"]

                if "accuracy" in baseline_eval:
                    baseline_metric = baseline_eval["accuracy"]
                    finetuned_metric = finetuned_eval["accuracy"]
                    metric_name = "accuracy"
                elif "recall@1" in baseline_eval:
                    baseline_metric = baseline_eval["recall@1"]
                    finetuned_metric = finetuned_eval["recall@1"]
                    metric_name = "recall@1"
                else:
                    raise FineTuningPipelineError(
                        "No valid metric found in evaluation results"
                    )

                improvement = finetuned_metric - baseline_metric
                improvement_percentage = (
                    (improvement / baseline_metric) * 100.0
                    if baseline_metric > 0
                    else 0.0
                )

                self.results["summary"] = {
                    "metric_name": metric_name,
                    f"baseline_{metric_name}": baseline_metric,
                    f"finetuned_{metric_name}": finetuned_metric,
                    f"{metric_name}_improvement": improvement,
                    "improvement_percentage": improvement_percentage,
                    "objective": self.model.objective,
                }

                if "recall@5" in baseline_eval:
                    self.results["summary"]["baseline_recall@5"] = baseline_eval[
                        "recall@5"
                    ]
                    self.results["summary"]["finetuned_recall@5"] = finetuned_eval[
                        "recall@5"
                    ]
                    self.results["summary"]["recall@5_improvement"] = (
                        finetuned_eval["recall@5"] - baseline_eval["recall@5"]
                    )

                logger.info(
                    f"{metric_name} improvement: {improvement:.4f} "
                    f"({improvement_percentage:.2f}%)"
                )
                metric_logger.log_summary(self.results["summary"])

                saved_dir = self.save_results(save_dir=save_dir, output_dir=output_dir)
                metric_logger.log_artifact(saved_dir / "results.json")
                self.results["saved_to"] = str(saved_dir)
                return self.results

            except Exception as exc:
                logger.error(f"Error in pipeline: {exc}")
                self.results["error"] = str(exc)
                raise FineTuningPipelineError(f"Error running pipeline: {exc}") from exc

    def __str__(self) -> str:
        """Return a readable string representation of the pipeline.

        Returns:
            Formatted summary string.
        """
        return f"FineTuningPipeline(experiment={self.experiment_name})"

    def __repr__(self) -> str:
        """Return a detailed string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return (
            f"FineTuningPipeline("
            f"experiment={self.experiment_name}, "
            f"dataset={'yes' if self.dataset_dict else 'no'}, "
            f"model={'yes' if self.model else 'no'})"
        )


def create_finetuning_pipeline(
    config: dict[str, Any],
    df: pd.DataFrame,
    experiment_name: str | None = None,
    model_type: str | None = None,
) -> FineTuningPipeline:
    """Create a ``FineTuningPipeline`` with the given configuration.

    Args:
        config: Pipeline configuration dictionary.
        df: DataFrame with dataset records.
        experiment_name: Optional experiment name.
        model_type: Optional model type override (defaults to ``config['model_type']``).

    Returns:
        Configured ``FineTuningPipeline`` instance.
    """
    return FineTuningPipeline(config, df, experiment_name, model_type)
