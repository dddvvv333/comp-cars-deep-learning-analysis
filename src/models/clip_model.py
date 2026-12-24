"""CLIP model for multi-view vehicle clustering with textual descriptions.

Provides a wrapper around HuggingFace CLIP models with phase-based fine-tuning,
multimodal embedding extraction, and cross-modal retrieval evaluation.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
    get_linear_schedule_with_warmup,
)

from src.config.defaults import (
    CLIP_CONFIGS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PIN_MEMORY,
    DEFAULT_USE_AMP,
)
from src.utils.logging import get_logger, log_metrics

from .base import resolve_amp_dtype, setup_amp_scaler, validate_common_model_params
from .lora import inject_lora
from .metric_learning_losses import CLIPLoss, SigLIPLoss

__all__ = [
    "CLIPModelError",
    "MultiViewCLIPModel",
    "create_clip_model",
]

logger = get_logger(__name__)


_VALID_EMBEDDING_MODES: frozenset[str] = frozenset(
    {"joint", "image_only", "text_only", "mean"}
)
_VALID_LOSS_TYPES: frozenset[str] = frozenset({"auto", "clip", "siglip"})


class CLIPModelError(Exception):
    """Domain-specific exception for CLIP/SigLIP multimodal model errors."""


class MultiViewCLIPModel(nn.Module):
    """Multi-view CLIP/SigLIP model for vehicle clustering and retrieval.

    Supports both CLIP (softmax bidirectional InfoNCE) and SigLIP/SigLIP2
    (pairwise sigmoid loss with optional multi-positive masking), phased and
    joint vision+text fine-tuning with differential learning rates, LoRA,
    gradient accumulation, and selectable embedding extraction modes.

    Attributes:
        name: Descriptive model name.
        model_name: HuggingFace model key from ``CLIP_CONFIGS``.
        family: Model family (``'clip'`` or ``'siglip'``).
        device: Compute device (CPU or GPU).
        objective: Model objective (``'CLIP'`` or ``'SIGLIP'``).
        loss_type: Active contrastive loss (``'clip'`` or ``'siglip'``).
        multi_positive: Whether SigLIP treats same-class pairs as positives.
        embedding_mode: One of ``'joint'``, ``'image_only'``, ``'text_only'``,
            or ``'mean'``.
        dataset: Dataset object with split metadata.
        batch_size: DataLoader batch size.
        model: HuggingFace ``CLIPModel`` or ``SiglipModel``.
        processor: ``CLIPProcessor`` or ``AutoProcessor``.
        train_loader: DataLoader for training.
        val_loader: DataLoader for validation.
        test_loader: DataLoader for testing.
    """

    def __init__(
        self,
        name: str,
        model_name: str = "clip-vit-base-patch32",
        device: torch.device | None = None,
        objective: str = "CLIP",
        dataset_dict: dict[str, Any] | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        pin_memory: bool = DEFAULT_PIN_MEMORY,
        *,
        loss_type: str = "auto",
        multi_positive: bool = False,
        use_learnable_temperature: bool = True,
        embedding_mode: str = "joint",
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] | None = None,
        lora_backend: str = "native",
    ) -> None:
        """Initialize the multi-view CLIP/SigLIP model.

        Args:
            name: Descriptive model name.
            model_name: Key in ``CLIP_CONFIGS``.
            device: Compute device. Defaults to CUDA if available, else CPU.
            objective: Model objective.
            dataset_dict: Dictionary containing dataset and DataLoaders.
            batch_size: Batch size.
            num_workers: Number of DataLoader workers.
            pin_memory: Whether to pin memory in DataLoaders.
            loss_type: ``'auto'``, ``'clip'``, or ``'siglip'``.
            multi_positive: Mark same-class pairs positive in SigLIP loss.
            use_learnable_temperature: Use the model's learnable logit scale
                (and logit bias for SigLIP) when available.
            embedding_mode: ``'joint'``, ``'image_only'``, ``'text_only'``, or
                ``'mean'``.
            use_lora: Inject LoRA adapters into the multimodal backbone.
            lora_r: LoRA rank.
            lora_alpha: LoRA alpha scale.
            lora_dropout: LoRA dropout probability.
            lora_target_modules: Optional target linear names for LoRA.
            lora_backend: ``'native'`` or ``'peft'``.

        Raises:
            CLIPModelError: On initialization errors.
            ValueError: If any parameter is invalid.
        """
        super().__init__()
        self._validate_parameters(name, model_name, device, dataset_dict, batch_size)
        if dataset_dict is None:
            raise ValueError("dataset_dict cannot be None")
        if loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type must be one of {sorted(_VALID_LOSS_TYPES)}, "
                f"got '{loss_type}'"
            )
        if embedding_mode not in _VALID_EMBEDDING_MODES:
            raise ValueError(
                f"embedding_mode must be one of {sorted(_VALID_EMBEDDING_MODES)}, "
                f"got '{embedding_mode}'"
            )

        self.name = name
        self.model_name = model_name
        cfg_entry = CLIP_CONFIGS[self.model_name]
        self.family: str = cfg_entry.get(
            "family", "siglip" if "siglip" in model_name.lower() else "clip"
        )
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.objective = objective
        self.loss_type = (
            ("siglip" if self.family == "siglip" else "clip")
            if loss_type == "auto"
            else loss_type
        )
        self.multi_positive = bool(multi_positive)
        self.use_learnable_temperature = bool(use_learnable_temperature)
        self.embedding_mode = embedding_mode
        self.use_lora = bool(use_lora)
        self.dataset = dataset_dict["dataset"]
        self.train_loader: DataLoader[Any] = dataset_dict["train_loader"]
        self.val_loader: DataLoader[Any] = dataset_dict["val_loader"]
        self.test_loader: DataLoader[Any] = dataset_dict["test_loader"]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.model, self.processor = self._initialize_clip_model()
        self.lora_stats: dict[str, int] | None = None
        if self.use_lora:
            self.lora_stats = inject_lora(
                self.model,
                target_modules=lora_target_modules,
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                backend=lora_backend,
            )

        self.contrastive_criterion: nn.Module = (
            SigLIPLoss(multi_positive=self.multi_positive)
            if self.loss_type == "siglip"
            else CLIPLoss()
        )
        self.model.to(self.device)

        logger.info(
            f"Initialized {self.__class__.__name__}: {self.name} "
            f"(family={self.family}, loss={self.loss_type}, "
            f"embedding_mode={self.embedding_mode})"
        )
        logger.info(f"Base model: {self.model_name}")

    def _validate_parameters(
        self,
        name: str,
        model_name: str,
        device: torch.device | None,
        dataset_dict: dict[str, Any] | None,
        batch_size: int,
    ) -> None:
        """Validate constructor parameters.

        Args:
            name: Descriptive model name.
            model_name: Key in ``CLIP_CONFIGS``.
            device: Compute device or ``None``.
            dataset_dict: Dictionary containing dataset and DataLoaders.
            batch_size: Batch size.

        Raises:
            ValueError: If any parameter value is invalid.
        """
        if model_name not in CLIP_CONFIGS:
            raise ValueError(f"model_name must be one of: {list(CLIP_CONFIGS.keys())}")

        validate_common_model_params(
            name=name,
            device=device,
            dataset_dict=dataset_dict,
            batch_size=batch_size,
            allow_none_device=True,
        )

    def _initialize_clip_model(self) -> tuple[Any, Any]:
        """Load the HuggingFace CLIP or SigLIP model and processor.

        Returns:
            Tuple of ``(model, processor)``.

        Raises:
            CLIPModelError: If loading fails.
        """
        try:
            hf_model_name = CLIP_CONFIGS[self.model_name]["model_name"]
            if self.family == "siglip":
                model = AutoModel.from_pretrained(
                    hf_model_name, use_safetensors=True
                ).to(self.device)
                processor = AutoProcessor.from_pretrained(hf_model_name)
                logger.info(f"SigLIP model loaded: {hf_model_name}")
            else:
                model = CLIPModel.from_pretrained(
                    hf_model_name, use_safetensors=True
                ).to(self.device)
                processor = CLIPProcessor.from_pretrained(hf_model_name)
                logger.info(f"CLIP model loaded: {hf_model_name}")
            return model, processor
        except Exception as exc:
            raise CLIPModelError(
                f"Failed to initialize multimodal model '{self.model_name}': {exc}"
            ) from exc

    def extract_image_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized multi-view image embeddings.

        Args:
            images: Tensor of shape ``[B, V, C, H, W]`` or ``[B, C, H, W]``.

        Returns:
            L2-normalized image embeddings of shape ``[B, D]``.
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)

        batch_size, num_views, channels, height, width = images.shape
        images_reshaped = images.view(batch_size * num_views, channels, height, width)
        image_embeddings: torch.Tensor = self.model.get_image_features(
            pixel_values=images_reshaped
        )
        image_embeddings = image_embeddings.view(batch_size, num_views, -1).mean(dim=1)
        normalized: torch.Tensor = image_embeddings / image_embeddings.norm(
            dim=1, keepdim=True
        )
        return normalized

    def extract_text_embeddings(self, texts: list[str]) -> torch.Tensor:
        """Extract L2-normalized text embeddings.

        Args:
            texts: List of text descriptions.

        Returns:
            L2-normalized text embeddings tensor.
        """
        max_len = 64 if self.family == "siglip" else 77
        padding: str | bool = "max_length" if self.family == "siglip" else True
        text_inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=max_len,
        ).to(self.device)
        text_embeddings: torch.Tensor = self.model.get_text_features(**text_inputs)
        normalized: torch.Tensor = functional.normalize(text_embeddings, p=2, dim=1)
        return normalized

    def extract_joint_embeddings(
        self,
        images: torch.Tensor,
        texts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract image and text embeddings jointly.

        Args:
            images: Image tensor of shape ``[B, V, C, H, W]`` or ``[B, C, H, W]``.
            texts: List of paired text descriptions.

        Returns:
            Tuple of ``(image_embeddings, text_embeddings)``.
        """
        return (
            self.extract_image_embeddings(images=images),
            self.extract_text_embeddings(texts=texts),
        )

    def extract_embeddings(self, dataloader: DataLoader[Any]) -> torch.Tensor:
        """Extract embeddings from a DataLoader per ``self.embedding_mode``.

        Modes:
        - ``"joint"`` (default): concatenated ``[image, text]`` of shape
          ``[N, 2 * D]`` (matches legacy ``v3.2.0`` output).
        - ``"image_only"``: image embeddings of shape ``[N, D]``.
        - ``"text_only"``: text embeddings of shape ``[N, D]``.
        - ``"mean"``: L2-normalized average of image and text embeddings
          ``[N, D]``.

        Args:
            dataloader: DataLoader supplying image-text pairs.

        Returns:
            Extracted embedding matrix.
        """
        self.model.eval()
        all_image_emb: list[torch.Tensor] = []
        all_text_emb: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting embeddings", leave=False):
                images = batch["images"].to(self.device)
                texts = batch["text_description"]
                if self.embedding_mode == "image_only":
                    all_image_emb.append(self.extract_image_embeddings(images).cpu())
                elif self.embedding_mode == "text_only":
                    all_text_emb.append(self.extract_text_embeddings(texts).cpu())
                else:
                    image_embeddings, text_embeddings = self.extract_joint_embeddings(
                        images=images, texts=texts
                    )
                    all_image_emb.append(image_embeddings.cpu())
                    all_text_emb.append(text_embeddings.cpu())

        if self.embedding_mode == "image_only":
            return torch.cat(all_image_emb, dim=0)
        if self.embedding_mode == "text_only":
            return torch.cat(all_text_emb, dim=0)
        img_mat = torch.cat(all_image_emb, dim=0)
        txt_mat = torch.cat(all_text_emb, dim=0)
        if self.embedding_mode == "mean":
            return functional.normalize(0.5 * (img_mat + txt_mat), p=2, dim=1)
        return torch.cat([img_mat, txt_mat], dim=1)

    def extract_val_embeddings(self) -> torch.Tensor:
        """Extract embeddings from the validation set.

        Returns:
            Validation embeddings tensor.
        """
        return self.extract_embeddings(self.val_loader)

    def extract_test_embeddings(self) -> torch.Tensor:
        """Extract embeddings from the test set.

        Returns:
            Test embeddings tensor.
        """
        return self.extract_embeddings(self.test_loader)

    def freeze_all(self) -> None:
        """Freeze all CLIP model parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        logger.debug("All CLIP model parameters frozen")

    def _enable_text_params(self, num_layers: int = -1) -> None:
        """Enable gradients for the text encoder (without freezing vision)."""
        if num_layers == 0:
            return
        if num_layers == -1:
            for param in self.model.text_model.parameters():
                param.requires_grad = True
            logger.debug("Text encoder fully unfrozen")
        else:
            text_layers = self.model.text_model.encoder.layers
            for layer in text_layers[-num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            logger.debug(f"Last {num_layers} text encoder layer(s) unfrozen")

        for attr in ("final_layer_norm", "head"):
            mod = getattr(self.model.text_model, attr, None)
            if mod is not None:
                for param in mod.parameters():
                    param.requires_grad = True
        proj = getattr(self.model, "text_projection", None)
        if proj is not None:
            for param in proj.parameters():
                param.requires_grad = True

    def _enable_vision_params(self, num_layers: int = 1) -> None:
        """Enable gradients for the vision encoder (without freezing text)."""
        if num_layers == 0:
            return
        vision_layers = self.model.vision_model.encoder.layers
        if num_layers == -1:
            for param in self.model.vision_model.parameters():
                param.requires_grad = True
            logger.info(
                f"All vision encoder layers unfrozen ({len(vision_layers)} layers)"
            )
        else:
            for layer in vision_layers[-num_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            logger.debug(f"Last {num_layers} vision encoder layer(s) unfrozen")

        for attr in ("post_layernorm", "head"):
            mod = getattr(self.model.vision_model, attr, None)
            if mod is not None:
                for param in mod.parameters():
                    param.requires_grad = True
        proj = getattr(self.model, "visual_projection", None)
        if proj is not None:
            for param in proj.parameters():
                param.requires_grad = True

    def unfreeze_text_encoder(self, num_layers: int = -1) -> None:
        """Freeze all params, then unfreeze the text encoder layers.

        Args:
            num_layers: Number of final layers to unfreeze, or ``-1`` for all.
        """
        self.freeze_all()
        self._enable_text_params(num_layers=num_layers)
        logger.debug("Text final LayerNorm and text projection enabled")

    def unfreeze_vision_final_layers(self, num_layers: int = 1) -> None:
        """Freeze all params, then unfreeze the final vision encoder layers.

        Args:
            num_layers: Number of final layers to unfreeze, or ``-1`` for all.
        """
        self.freeze_all()
        self._enable_vision_params(num_layers=num_layers)
        logger.debug("Vision post-LayerNorm and visual projection enabled")

    def unfreeze_joint(
        self,
        num_vision_layers: int = -1,
        num_text_layers: int = -1,
        train_logit_scale: bool = True,
    ) -> None:
        """Unfreeze both vision and text encoders for joint contrastive training.

        Args:
            num_vision_layers: Final vision layers to unfreeze (``-1`` for all,
                ``0`` to keep frozen).
            num_text_layers: Final text layers to unfreeze (``-1`` for all,
                ``0`` to keep frozen).
            train_logit_scale: Whether to train learnable ``logit_scale`` (and
                ``logit_bias`` on SigLIP models).
        """
        self.freeze_all()
        self._enable_vision_params(num_layers=num_vision_layers)
        self._enable_text_params(num_layers=num_text_layers)
        if train_logit_scale:
            for attr in ("logit_scale", "logit_bias"):
                param = getattr(self.model, attr, None)
                if isinstance(param, nn.Parameter):
                    param.requires_grad = True
        logger.info(
            "Joint unfreeze enabled (vision=%s, text=%s, logit_scale=%s)",
            num_vision_layers,
            num_text_layers,
            train_logit_scale,
        )

    def get_parameter_groups(
        self,
        *,
        vision_lr: float = 1e-5,
        text_lr: float = 1e-5,
        projection_lr: float | None = None,
        temperature_lr: float | None = None,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Build differential-LR optimizer parameter groups for CLIP/SigLIP.

        Excludes biases and LayerNorm weights from weight decay.
        """
        proj_lr = max(vision_lr, text_lr) if projection_lr is None else projection_lr
        temp_lr = proj_lr if temperature_lr is None else temperature_lr
        no_decay_terms = ("bias", "bn", "norm", "ln", "logit_scale", "logit_bias")

        buckets: dict[tuple[str, bool], list[nn.Parameter]] = {}
        lr_map = {
            "vision": float(vision_lr),
            "text": float(text_lr),
            "projection": float(proj_lr),
            "temperature": float(temp_lr),
        }

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "logit_scale" in name or "logit_bias" in name:
                group = "temperature"
                decay = False
            elif "visual_projection" in name or "text_projection" in name:
                group = "projection"
                decay = not any(t in name for t in no_decay_terms)
            elif name.startswith("vision_model") or ".vision_model" in name:
                group = "vision"
                decay = not any(t in name for t in no_decay_terms)
            else:
                group = "text"
                decay = not any(t in name for t in no_decay_terms)
            buckets.setdefault((group, decay), []).append(param)

        return [
            {
                "params": params,
                "lr": lr_map[group],
                "weight_decay": float(weight_decay) if decay else 0.0,
            }
            for (group, decay), params in buckets.items()
            if params
        ]

    def get_trainable_params_count(self) -> dict[str, int]:
        """Count total, trainable, and frozen parameters.

        Returns:
            Dictionary with keys ``'total'``, ``'trainable'``, and ``'frozen'``.
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        return {
            "total": total_params,
            "trainable": trainable_params,
            "frozen": total_params - trainable_params,
        }

    def _compute_contrastive_loss(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        temperature: float,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute CLIP InfoNCE or SigLIP pairwise sigmoid loss."""
        sim = image_embeddings @ text_embeddings.t()
        if self.use_learnable_temperature and hasattr(self.model, "logit_scale"):
            scale = torch.clamp(self.model.logit_scale.exp(), max=100.0)
            logits_per_image = sim * scale
            if (
                self.loss_type == "siglip"
                and hasattr(self.model, "logit_bias")
                and isinstance(self.model.logit_bias, nn.Parameter)
            ):
                logits_per_image = logits_per_image + self.model.logit_bias
        else:
            logits_per_image = sim / temperature

        if self.loss_type == "siglip":
            loss: torch.Tensor = self.contrastive_criterion(
                logits_per_image, labels=labels
            )
            return loss
        loss_clip: torch.Tensor = self.contrastive_criterion(
            logits_per_image, logits_per_image.t()
        )
        return loss_clip

    def finetune(
        self,
        optimizer: torch.optim.Optimizer,
        epochs: int = DEFAULT_FINETUNE_EPOCHS,
        warmup_steps: int = 0,
        early_stopping: dict[str, Any] | None = None,
        save_best: bool = True,
        checkpoint_dir: str | Path | None = None,
        temperature: float = 0.07,
        use_amp: bool = DEFAULT_USE_AMP,
        resume_from: str | Path | None = None,
        save_latest: bool = True,
        amp_dtype: str = "float16",
        grad_accum_steps: int = 1,
        auxiliary_metric_criterion: nn.Module | None = None,
        auxiliary_metric_weight: float = 0.0,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, list[float]]:
        """Fine-tune the CLIP/SigLIP model.

        Steps the linear warmup scheduler after every optimizer update and
        supports Spot-preemption resumable checkpoints via ``checkpoint_dir``
        and ``resume_from``, gradient accumulation, auxiliary image-space
        metric-learning losses, and an epoch callback (e.g., Optuna pruning).

        Args:
            optimizer: Optimizer instance.
            epochs: Total number of epochs.
            warmup_steps: Warm-up steps for the linear scheduler.
            early_stopping: Early-stopping configuration dictionary.
            save_best: Whether to save the best checkpoint.
            checkpoint_dir: Directory for saving checkpoints.
            temperature: Fallback logit temperature when learnable scale is off.
            use_amp: Whether to enable Automatic Mixed Precision.
            resume_from: Optional path to a resumable checkpoint file.
            save_latest: Whether to write ``latest_checkpoint.pth`` each epoch.
            amp_dtype: Autocast dtype (``'float16'``, ``'bfloat16'``, or ``'auto'``).
            grad_accum_steps: Number of micro-batches accumulated per step.
            auxiliary_metric_criterion: Optional supervised metric-learning loss
                applied to normalized image embeddings during training.
            auxiliary_metric_weight: Multiplier for ``auxiliary_metric_criterion``.
            epoch_callback: Optional callback invoked with
                ``(epoch_index, metrics_dict)`` after each validation epoch.

        Returns:
            Dictionary containing per-epoch loss and recall lists.

        Raises:
            CLIPModelError: On training errors.
            ValueError: If ``grad_accum_steps < 1``.
        """
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        steps_per_epoch = max(
            1, (len(self.train_loader) + grad_accum_steps - 1) // grad_accum_steps
        )
        total_steps = epochs * steps_per_epoch
        stop_requested = False
        prev_sigterm: Any = None
        installed_sigterm = False

        def _handle_sigterm(signum: int, frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True
            logger.warning(
                "Received signal %s; will save resumable checkpoint and stop.",
                signum,
            )

        try:
            history: dict[str, list[float]] = {
                "train_loss": [],
                "val_loss": [],
                "val_recall@1": [],
                "val_recall@3": [],
                "val_recall@5": [],
            }

            best_val_metric = 0.0
            best_epoch = 0
            patience_counter = 0
            best_model_state = None
            start_epoch = 0

            warmup_scheduler = None
            if warmup_steps > 0:
                warmup_scheduler = get_linear_schedule_with_warmup(
                    optimizer=optimizer,
                    num_warmup_steps=warmup_steps,
                    num_training_steps=total_steps,
                )

            early_stop_patience = (
                early_stopping.get("patience", 10) if early_stopping else None
            )
            restore_best_weights = (
                early_stopping.get("restore_best_weights", True)
                if early_stopping
                else save_best
            )

            use_amp, scaler = setup_amp_scaler(
                self.device, use_amp, amp_dtype=amp_dtype
            )
            resolved_amp_dtype = resolve_amp_dtype(self.device, amp_dtype)

            if resume_from is not None:
                resume_path = Path(resume_from)
                if resume_path.exists():
                    ckpt = torch.load(
                        resume_path, map_location=self.device, weights_only=True
                    )
                    self.model.load_state_dict(ckpt["model_state_dict"])
                    if "optimizer_state_dict" in ckpt:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    if warmup_scheduler is not None and ckpt.get(
                        "scheduler_state_dict"
                    ):
                        warmup_scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                    if scaler is not None and ckpt.get("scaler_state_dict"):
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    best_val_metric = float(ckpt.get("best_val_metric", 0.0))
                    best_epoch = int(ckpt.get("best_epoch", 0))
                    patience_counter = int(ckpt.get("patience_counter", 0))
                    if isinstance(ckpt.get("history"), dict):
                        history = ckpt["history"]
                    start_epoch = int(ckpt.get("epoch", -1)) + 1
                    logger.info(
                        "Resumed CLIP training from %s at epoch %d/%d",
                        resume_path,
                        start_epoch + 1,
                        epochs,
                    )

            if threading.current_thread() is threading.main_thread():
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sigterm)
                installed_sigterm = True

            logger.info(
                f"Starting fine-tuning: epochs={epochs}, warmup={warmup_steps}, "
                f"AMP={use_amp}"
            )

            last_epoch = max(0, start_epoch - 1)
            for epoch in range(start_epoch, epochs):
                last_epoch = epoch
                train_ds = getattr(self.train_loader, "dataset", None)
                if train_ds is not None and hasattr(train_ds, "reshuffle_train_pairs"):
                    train_ds.reshuffle_train_pairs(epoch)
                train_loss = self._train_epoch(
                    optimizer,
                    epoch,
                    epochs,
                    temperature,
                    use_amp=use_amp,
                    scaler=scaler,
                    scheduler=warmup_scheduler,
                    amp_torch_dtype=resolved_amp_dtype,
                    grad_accum_steps=grad_accum_steps,
                    auxiliary_metric_criterion=auxiliary_metric_criterion,
                    auxiliary_metric_weight=auxiliary_metric_weight,
                )

                val_loss, val_recalls = self._validate_epoch(epoch, epochs, temperature)

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                history["val_recall@1"].append(val_recalls[1])
                history["val_recall@3"].append(val_recalls[3])
                history["val_recall@5"].append(val_recalls[5])

                current_metric = val_recalls[1]
                epoch_metrics = {
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "val_recall@1": float(val_recalls[1]),
                    "val_recall@3": float(val_recalls[3]),
                    "val_recall@5": float(val_recalls[5]),
                }
                log_metrics(
                    epoch_metrics,
                    epoch=epoch + 1,
                    phase="clip_train",
                    prefix=f"Epoch {epoch + 1}/{epochs}",
                    logger=logger,
                )
                if epoch_callback is not None:
                    epoch_callback(epoch, epoch_metrics)

                if current_metric > best_val_metric:
                    best_val_metric = current_metric
                    best_epoch = epoch
                    patience_counter = 0

                    if restore_best_weights:
                        best_model_state = {
                            k: v.cpu().clone()
                            for k, v in self.model.state_dict().items()
                        }
                        logger.info(
                            f"Best model saved to memory (epoch {epoch + 1}, "
                            f"recall@1={current_metric:.2f}%)"
                        )

                    if save_best and checkpoint_dir:
                        self._save_checkpoint(
                            checkpoint_dir, epoch, current_metric, "best"
                        )
                        logger.info(
                            f"Checkpoint saved: "
                            f"{checkpoint_dir}/checkpoint_epoch{epoch}_best.pth"
                        )
                elif early_stopping:
                    patience_counter += 1
                    logger.debug(
                        f"No improvement "
                        f"(patience: {patience_counter}/{early_stop_patience})"
                    )

                if save_latest and checkpoint_dir:
                    self._save_resumable_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        epoch=epoch,
                        optimizer=optimizer,
                        scheduler=warmup_scheduler,
                        scaler=scaler,
                        best_val_metric=best_val_metric,
                        best_epoch=best_epoch,
                        patience_counter=patience_counter,
                        history=history,
                    )

                if stop_requested:
                    logger.warning(
                        "Stopping CLIP training cleanly after epoch %d due to SIGTERM.",
                        epoch + 1,
                    )
                    break

                if (
                    early_stopping
                    and early_stop_patience is not None
                    and patience_counter >= early_stop_patience
                ):
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    logger.info(
                        f"Best recall@1: {best_val_metric:.2f}% "
                        f"at epoch {best_epoch + 1}"
                    )
                    logger.info(f"Epochs without improvement: {patience_counter}")
                    break

            if restore_best_weights and best_model_state is not None:
                logger.info(
                    f"Restoring best model (epoch {best_epoch + 1}, "
                    f"recall@1={best_val_metric:.2f}%)"
                )
                self.model.load_state_dict(best_model_state)
                self.model.to(self.device)
            else:
                logger.info(f"Using final epoch weights (epoch {last_epoch + 1})")

            logger.info("Fine-tuning complete.")
            return history

        except Exception as exc:
            if type(exc).__name__ == "TrialPruned":
                raise
            raise CLIPModelError(f"Fine-tuning failed: {exc}") from exc
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)

    def _train_epoch(
        self,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        total_epochs: int,
        temperature: float = 0.07,
        use_amp: bool = False,
        scaler: torch.amp.GradScaler | None = None,
        scheduler: Any = None,
        amp_torch_dtype: torch.dtype = torch.float16,
        grad_accum_steps: int = 1,
        auxiliary_metric_criterion: nn.Module | None = None,
        auxiliary_metric_weight: float = 0.0,
    ) -> float:
        """Run one training epoch with optional gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        total_loader_batches = len(self.train_loader)
        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        optimizer.zero_grad()

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{total_epochs} [Train]",
            leave=False,
        )
        for batch_idx, batch in enumerate(pbar):
            images = batch["images"].to(self.device, non_blocking=True)
            texts = batch["text_description"]
            labels = (
                batch["labels"].to(self.device, non_blocking=True)
                if "labels" in batch
                else None
            )

            with torch.amp.autocast(
                device_type=device_type,
                dtype=amp_torch_dtype,
                enabled=use_amp,
            ):
                image_embeddings, text_embeddings = self.extract_joint_embeddings(
                    images, texts
                )
                loss = self._compute_contrastive_loss(
                    image_embeddings,
                    text_embeddings,
                    temperature=temperature,
                    labels=labels,
                )
                if (
                    auxiliary_metric_criterion is not None
                    and auxiliary_metric_weight > 0.0
                    and labels is not None
                ):
                    aux_loss = auxiliary_metric_criterion(image_embeddings, labels)
                    loss = loss + auxiliary_metric_weight * aux_loss

            scaled_loss = loss / grad_accum_steps
            if use_amp and scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step_boundary = (
                (batch_idx + 1) % grad_accum_steps == 0
                or (batch_idx + 1) == total_loader_batches
            )
            if is_step_boundary:
                if use_amp and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": loss.item()})

        return total_loss / max(1, num_batches)

    def _run_eval_loop(
        self,
        dataloader: DataLoader[Any],
        temperature: float,
        desc: str,
    ) -> tuple[float, dict[int, float]]:
        """Execute shared evaluation loop and compute retrieval recall metrics.

        Args:
            dataloader: DataLoader to evaluate.
            temperature: Logit temperature scaling value.
            desc: Progress bar description.

        Returns:
            Tuple of ``(avg_loss, recalls_by_k)``.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_image_emb: list[torch.Tensor] = []
        all_text_emb: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        pbar = tqdm(dataloader, desc=desc, leave=False)
        with torch.no_grad():
            for batch in pbar:
                images = batch["images"].to(self.device)
                texts = batch["text_description"]
                labels = batch["labels"].to(self.device)

                image_embeddings, text_embeddings = self.extract_joint_embeddings(
                    images=images, texts=texts
                )
                loss = self._compute_contrastive_loss(
                    image_embeddings,
                    text_embeddings,
                    temperature=temperature,
                    labels=labels,
                )

                total_loss += loss.item()
                num_batches += 1

                all_image_emb.append(image_embeddings.cpu())
                all_text_emb.append(text_embeddings.cpu())
                all_labels.append(labels.cpu())
                pbar.set_postfix({"loss": loss.item()})

        recalls = self._calculate_recall_metrics(
            torch.cat(all_image_emb, dim=0),
            torch.cat(all_text_emb, dim=0),
            torch.cat(all_labels, dim=0),
        )
        return total_loss / num_batches, recalls

    def _validate_epoch(
        self,
        epoch: int,
        total_epochs: int,
        temperature: float,
    ) -> tuple[float, dict[int, float]]:
        """Run one validation epoch.

        Args:
            epoch: Zero-based epoch index.
            total_epochs: Total number of epochs.
            temperature: Logit temperature scaling value.

        Returns:
            Tuple of ``(avg_loss, recall_metrics)``.
        """
        return self._run_eval_loop(
            self.val_loader,
            temperature,
            f"Epoch {epoch + 1}/{total_epochs} [Val]",
        )

    def finetune_phase(
        self,
        phase: str,
        optimizer: torch.optim.Optimizer,
        epochs: int = 5,
        warmup_steps: int = 200,
        early_stopping: dict[str, Any] | None = None,
        save_best: bool = True,
        checkpoint_dir: str | Path | None = None,
        use_amp: bool = DEFAULT_USE_AMP,
        num_vision_layers: int = 1,
        num_text_layers: int = -1,
        train_logit_scale: bool = True,
        grad_accum_steps: int = 1,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, list[float]]:
        """Run fine-tuning for a named freezing phase.

        Args:
            phase: One of ``'text'``, ``'vision'``, ``'joint'``, or ``'both'``.
            optimizer: Optimizer instance.
            epochs: Number of epochs for this phase.
            warmup_steps: Warm-up steps for the LR scheduler.
            early_stopping: Early-stopping configuration dictionary.
            save_best: Whether to save the best checkpoint.
            checkpoint_dir: Directory for checkpoints.
            use_amp: Whether to enable Automatic Mixed Precision.
            num_vision_layers: Vision layers to unfreeze (``-1`` for all).
            num_text_layers: Text layers to unfreeze (``-1`` for all).
            train_logit_scale: Whether to unfreeze learnable temperature/bias
                when ``phase`` is ``'joint'`` or ``'both'``.
            grad_accum_steps: Micro-batches accumulated per optimizer step.
            epoch_callback: Optional callback invoked after each epoch with
                ``(epoch_index, metrics_dict)`` (e.g., for Optuna pruning).

        Returns:
            Dictionary with per-epoch training history.

        Raises:
            ValueError: If ``phase`` is not recognized.
        """
        if phase == "text":
            self.unfreeze_text_encoder(num_layers=num_text_layers)
        elif phase == "vision":
            self.unfreeze_vision_final_layers(num_layers=num_vision_layers)
        elif phase in ("joint", "both"):
            self.unfreeze_joint(
                num_vision_layers=num_vision_layers,
                num_text_layers=num_text_layers,
                train_logit_scale=train_logit_scale,
            )
        else:
            raise ValueError(
                f"Unsupported phase '{phase}'. "
                "Use 'text', 'vision', 'joint', or 'both'."
            )

        params_info = self.get_trainable_params_count()
        logger.info(
            f"Phase '{phase}': {params_info['trainable']:,} trainable params "
            f"out of {params_info['total']:,} total"
        )

        return self.finetune(
            optimizer=optimizer,
            epochs=epochs,
            warmup_steps=warmup_steps,
            early_stopping=early_stopping,
            save_best=save_best,
            checkpoint_dir=checkpoint_dir,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            epoch_callback=epoch_callback,
        )

    def encode_text_ensemble(
        self,
        class_metadata_list: Sequence[dict[str, Any]],
        templates: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Encode zero-shot class prototypes by averaging multiple text templates.

        Args:
            class_metadata_list: Sequence of metadata dicts (e.g., ``make``,
                ``model``, ``year``, ``type``, ``origin``) per target class.
            templates: Optional sequence of format strings. Defaults to a
                diverse automotive photography template bank.

        Returns:
            L2-normalized class prototype tensor of shape ``[C, D]``.
        """
        from src.data.prompt_engineering import DEFAULT_ENSEMBLE_TEMPLATES

        tpl_list = list(templates) if templates else list(DEFAULT_ENSEMBLE_TEMPLATES)
        self.model.eval()
        prototypes: list[torch.Tensor] = []
        with torch.no_grad():
            for meta in class_metadata_list:
                safe_meta = {
                    "view": str(meta.get("view", "front")),
                    "make": str(meta.get("make", "")).strip(),
                    "model": str(meta.get("model", "")).strip(),
                    "year": str(
                        meta.get("year", meta.get("released_year", ""))
                    ).strip(),
                    "type": str(meta.get("type", "vehicle")).strip() or "vehicle",
                    "origin": str(meta.get("origin", "")).strip(),
                }
                prompts = [
                    " ".join(tpl.format(**safe_meta).split()) for tpl in tpl_list
                ]
                emb = self.extract_text_embeddings(prompts)
                proto = functional.normalize(emb.mean(dim=0, keepdim=True), p=2, dim=1)
                prototypes.append(proto.cpu())
        return torch.cat(prototypes, dim=0)

    def _calculate_recall_metrics(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        labels: torch.Tensor,
        k_values: Sequence[int] = (1, 3, 5),
    ) -> dict[int, float]:
        """Compute Recall@K for image-to-text retrieval.

        Args:
            image_embeddings: Tensor of shape ``[N, D]``.
            text_embeddings: Tensor of shape ``[N, D]``.
            labels: Class label tensor of shape ``[N]``.
            k_values: K values for Recall@K.

        Returns:
            Dictionary mapping each K to its recall percentage.
        """
        similarity = image_embeddings @ text_embeddings.t()
        max_k = min(max(k_values), similarity.shape[1])
        _, topk_indices = similarity.topk(max_k, dim=1)
        target_labels = labels.unsqueeze(1)

        recalls: dict[int, float] = {}
        for k in k_values:
            effective_k = min(k, max_k)
            topk_labels = labels[topk_indices[:, :effective_k]]
            hits = (topk_labels == target_labels).any(dim=1).float().mean().item()
            recalls[k] = hits * 100.0

        return recalls

    def evaluate(
        self,
        dataloader: DataLoader[Any] | None = None,
        temperature: float = 0.07,
    ) -> dict[str, float]:
        """Evaluate the model using cross-modal retrieval metrics.

        Args:
            dataloader: DataLoader to evaluate. Defaults to ``val_loader``.
            temperature: Logit temperature scaling value.

        Returns:
            Dictionary with ``loss``, ``recall@1``, ``recall@3``, ``recall@5``.
        """
        target_loader = self.val_loader if dataloader is None else dataloader
        avg_loss, recalls = self._run_eval_loop(
            target_loader, temperature, "Evaluating"
        )
        results = {
            "loss": avg_loss,
            "recall@1": recalls.get(1, 0.0),
            "recall@3": recalls.get(3, 0.0),
            "recall@5": recalls.get(5, 0.0),
        }
        logger.info(
            f"Evaluation: Loss = {avg_loss:.4f} | "
            f"Recall@1 = {results['recall@1']:.2f}% | "
            f"Recall@3 = {results['recall@3']:.2f}% | "
            f"Recall@5 = {results['recall@5']:.2f}%"
        )
        return results

    def save_model(self, save_path: str | Path, **kwargs: Any) -> None:
        """Save the model checkpoint to disk.

        Args:
            save_path: File path for the checkpoint.
            **kwargs: Extra metadata stored in the checkpoint.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_name": self.model_name,
            "model_state_dict": self.model.state_dict(),
            **kwargs,
        }
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to: {save_path}")

    def load_model(self, load_path: str | Path) -> dict[str, Any]:
        """Load a previously saved checkpoint.

        Args:
            load_path: Path to the checkpoint file.

        Returns:
            Loaded checkpoint dictionary.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {load_path}")

        checkpoint: dict[str, Any] = torch.load(
            load_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Model loaded from: {load_path}")
        return checkpoint

    def _save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        epoch: int,
        accuracy: float,
        suffix: str = "",
    ) -> None:
        """Save a training checkpoint into ``checkpoint_dir``.

        Args:
            checkpoint_dir: Target directory for the checkpoint.
            epoch: Current epoch index.
            accuracy: Metric value to record.
            suffix: Optional filename suffix.
        """
        checkpoint_dir = Path(checkpoint_dir)
        filename = (
            f"checkpoint_epoch{epoch}_{suffix}.pth"
            if suffix
            else f"checkpoint_epoch{epoch}.pth"
        )
        self.save_model(checkpoint_dir / filename, epoch=epoch, accuracy=accuracy)

    def _save_resumable_checkpoint(
        self,
        *,
        checkpoint_dir: str | Path,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: torch.amp.GradScaler | None,
        best_val_metric: float,
        best_epoch: int,
        patience_counter: int,
        history: dict[str, list[float]],
    ) -> Path:
        """Persist a full resumable CLIP training state as ``latest_checkpoint.pth``."""
        target_dir = Path(checkpoint_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / "latest_checkpoint.pth"
        checkpoint: dict[str, Any] = {
            "epoch": epoch,
            "model_name": self.model_name,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None and hasattr(scheduler, "state_dict")
                else None
            ),
            "scaler_state_dict": (scaler.state_dict() if scaler is not None else None),
            "best_val_metric": best_val_metric,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
        }
        torch.save(checkpoint, path)
        return path

    def get_model_info(self) -> dict[str, Any]:
        """Return a summary dictionary of model configuration and size.

        Returns:
            Dictionary with model metadata and parameter counts.
        """
        params_info = self.get_trainable_params_count()
        return {
            "name": self.name,
            "model_name": self.model_name,
            "family": self.family,
            "loss_type": self.loss_type,
            "multi_positive": self.multi_positive,
            "embedding_mode": self.embedding_mode,
            "use_lora": self.use_lora,
            "num_classes": self.dataset.get_num_classes_for_training(),
            "num_total_classes": self.dataset.get_total_num_classes(),
            "device": str(self.device),
            "total_parameters": params_info["total"],
            "trainable_parameters": params_info["trainable"],
            "frozen_parameters": params_info["frozen"],
        }

    def __str__(self) -> str:
        """Return a human-readable summary of the model.

        Returns:
            Formatted summary string.
        """
        info = self.get_model_info()
        return (
            f"{self.__class__.__name__}(\n"
            f"  name='{info['name']}',\n"
            f"  model='{info['model_name']}',\n"
            f"  num_classes={info['num_classes']},\n"
            f"  trainable_params={info['trainable_parameters']:,}\n"
            f")"
        )

    def __repr__(self) -> str:
        """Return a concise string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return self.__str__()


def create_clip_model(
    model_name: str,
    dataset_dict: dict[str, Any],
    device: torch.device | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    **kwargs: Any,
) -> MultiViewCLIPModel:
    """Create and return a ``MultiViewCLIPModel`` instance.

    Args:
        model_name: Key in ``CLIP_CONFIGS``.
        dataset_dict: Dictionary containing dataset and DataLoaders.
        device: Compute device. Defaults to CUDA if available, else CPU.
        batch_size: Batch size.
        **kwargs: Extra keyword arguments forwarded to ``MultiViewCLIPModel``.

    Returns:
        Initialized ``MultiViewCLIPModel``.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    name = kwargs.pop("name", f"CLIP_{model_name.upper()}_MultiView")

    return MultiViewCLIPModel(
        name=name,
        model_name=model_name,
        device=device,
        dataset_dict=dataset_dict,
        batch_size=batch_size,
        **kwargs,
    )
