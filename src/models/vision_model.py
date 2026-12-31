"""Vision model for multi-view vehicle clustering and classification.

Provides a wrapper around torchvision pretrained backbones supporting
fine-tuning, multi-view embedding extraction, classification, and
metric-learning objectives.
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
from pytorch_metric_learning.distances import CosineSimilarity, LpDistance
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.defaults import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OBJECTIVE,
    DEFAULT_PIN_MEMORY,
    DEFAULT_USE_AMP,
    DEFAULT_WARMUP_EPOCHS,
    DEFAULT_WEIGHTS,
    DEFAULT_WEIGHTS_FILENAME,
)
from src.utils.logging import get_logger, log_metrics

from .backbone_factory import BackboneResult, build_vision_backbone
from .base import resolve_amp_dtype, setup_amp_scaler, validate_common_model_params
from .lora import inject_lora
from .reid_head import BNNeckHead, CompositeReIDLoss

__all__ = [
    "MultiViewVisionModel",
    "VisionModelError",
    "create_vision_model",
]

logger = get_logger(__name__)


class VisionModelError(Exception):
    """Domain-specific exception for vision model errors."""


def _apply_detail_perturbation_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply fast differentiable brightness/contrast + patch cutout perturbation."""
    orig_shape = images.shape
    flat = images.reshape(-1, *orig_shape[-3:]) if images.ndim == 5 else images
    bsz, _ch, height, width = flat.shape
    device = flat.device
    dtype = flat.dtype

    scale = torch.empty((bsz, 1, 1, 1), device=device, dtype=dtype).uniform_(0.7, 1.3)
    bias = torch.empty((bsz, 1, 1, 1), device=device, dtype=dtype).uniform_(-0.15, 0.15)
    perturbed = flat * scale + bias

    if height >= 4 and width >= 4:
        mask = torch.ones((bsz, 1, height, width), device=device, dtype=dtype)
        ph = max(1, height // 6)
        pw = max(1, width // 6)
        for i in range(bsz):
            top = int(torch.randint(0, max(1, height - ph), (1,), device=device).item())
            left = int(torch.randint(0, max(1, width - pw), (1,), device=device).item())
            mask[i, :, top : top + ph, left : left + pw] = 0.0
        perturbed = perturbed * mask

    return perturbed.reshape(orig_shape)


def _compute_batch_recalls(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Compute top-K recall percentages from a batch of embeddings and labels.

    Args:
        embeddings: Embedding tensor of shape ``[N, D]``.
        labels: Integer label tensor of shape ``[N]``.
        k_values: Values of K for recall@K computation.

    Returns:
        Dictionary mapping ``'top{k}'`` to recall percentage.
    """
    normalized = functional.normalize(embeddings, p=2, dim=1)
    dist = torch.cdist(normalized, normalized, p=2)
    dist.fill_diagonal_(float("inf"))
    max_k = min(max(k_values), dist.shape[1])
    _, indices = torch.topk(dist, k=max_k, largest=False)

    recalls: dict[str, float] = {}
    for k in k_values:
        effective_k = min(k, max_k)
        topk = labels[indices[:, :effective_k]]
        correct_k = (topk == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        recalls[f"top{k}"] = correct_k * 100.0
    return recalls


class MultiViewVisionModel(nn.Module):
    """Multi-view vision model for vehicle classification and metric learning.

    Attributes:
        name: Descriptive name of the model instance.
        model_name: Torchvision model identifier.
        weights: Pretrained weights identifier.
        device: Compute device (CPU or GPU).
        objective: Task objective (``'classification'`` or ``'metric_learning'``).
        dataset: Dataset object with split metadata.
        batch_size: DataLoader batch size.
        model: Torchvision backbone with final layer replaced by Identity.
        embedding_dim: Output dimension of the backbone.
        head_layer: Classification head or Identity layer for metric learning.
        train_loader: DataLoader for training.
        val_loader: DataLoader for validation.
        test_loader: DataLoader for testing.
    """

    def __init__(
        self,
        name: str,
        model_name: str,
        weights: str = DEFAULT_WEIGHTS,
        device: torch.device | None = None,
        objective: str = DEFAULT_OBJECTIVE,
        dataset_dict: dict[str, Any] | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        pin_memory: bool = DEFAULT_PIN_MEMORY,
        pooling: str = "cls",
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] | None = None,
        lora_backend: str = "native",
        use_bnneck: bool = False,
        reid_num_stripes: int = 1,
        backbone_override: BackboneResult | None = None,
    ) -> None:
        """Initialize the multi-view vision model.

        Args:
            name: Descriptive model name.
            model_name: Vision backbone identifier (supports ``tv:``, ``hf:``,
                ``timm:`` prefixes, HF aliases, or bare torchvision names).
            weights: Pretrained weights identifier.
            device: Compute device.
            objective: ``'classification'`` or ``'metric_learning'``.
            dataset_dict: Dictionary containing dataset and DataLoaders.
            batch_size: Batch size.
            num_workers: Number of DataLoader workers.
            pin_memory: Whether to pin memory in DataLoaders.
            pooling: Pooling strategy for HuggingFace ViT/DINOv2 backbones.
            use_lora: Whether to inject LoRA adapters into the backbone.
            lora_r: LoRA bottleneck rank.
            lora_alpha: LoRA scaling factor.
            lora_dropout: LoRA dropout probability.
            lora_target_modules: Optional target linear layer names for LoRA.
            lora_backend: ``'native'`` or ``'peft'``.
            use_bnneck: Whether to attach a :class:`BNNeckHead` for Re-ID.
            reid_num_stripes: Horizontal part-stripe count for ``BNNeckHead``.
            backbone_override: Optional pre-built :class:`BackboneResult`.

        Raises:
            VisionModelError: On initialization errors.
            ValueError: If any parameter is invalid.
        """
        super().__init__()
        self._validate_parameters(name, model_name, device, dataset_dict, batch_size)
        if device is None or dataset_dict is None:
            raise ValueError("device and dataset_dict must not be None")

        self.name = name
        self.model_name = model_name
        self.weights = weights
        self.device = device
        self.objective = objective
        self.dataset = dataset_dict["dataset"]
        self.train_loader: DataLoader[Any] = dataset_dict["train_loader"]
        self.val_loader: DataLoader[Any] = dataset_dict["val_loader"]
        self.test_loader: DataLoader[Any] = dataset_dict["test_loader"]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.pooling = pooling
        self.use_lora = bool(use_lora)
        self.use_bnneck = bool(use_bnneck)
        self.reid_num_stripes = int(reid_num_stripes)

        if backbone_override is not None:
            backbone_res = backbone_override
        else:
            backbone_res = self._initialize_backbone()

        self.provider = backbone_res.provider
        self.model: nn.Module = backbone_res.module
        self.embedding_dim = backbone_res.embedding_dim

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

        if self.use_bnneck:
            self.head_layer: nn.Module = BNNeckHead(
                embedding_dim=self.embedding_dim * self.dataset.num_views,
                num_classes=self.dataset.get_num_classes_for_training(),
                num_stripes=self.reid_num_stripes,
            )
        elif self.objective == "classification":
            self.head_layer = self._create_classification_layer()
        elif self.objective == "metric_learning":
            self.head_layer = nn.Identity()
        else:
            raise ValueError(
                "objective must be 'classification' or 'metric_learning', "
                f"got: '{self.objective}'"
            )

        self.model.to(self.device)
        self.head_layer.to(self.device)

        logger.info(f"Initialized {self.__class__.__name__}: {self.name}")
        logger.info(
            f"Base model: {self.model_name} (provider={self.provider}) "
            f"with weights: {self.weights}"
        )
        logger.info(
            f"Objective: {self.objective} | Embedding dim: {self.embedding_dim} | "
            f"Training classes: {self.dataset.get_num_classes_for_training()} | "
            f"Total classes: {self.dataset.get_total_num_classes()}"
        )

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
            model_name: Torchvision model identifier.
            device: Compute device.
            dataset_dict: Dictionary containing dataset and DataLoaders.
            batch_size: Batch size.

        Raises:
            ValueError: If any parameter value is invalid.
        """
        if not model_name or not isinstance(model_name, str):
            raise ValueError("model_name must be a non-empty string")

        validate_common_model_params(
            name=name,
            device=device,
            dataset_dict=dataset_dict,
            batch_size=batch_size,
            allow_none_device=False,
        )

    def _initialize_backbone(self) -> BackboneResult:
        """Build the vision backbone via the unified backbone factory.

        Returns:
            Standardized :class:`BackboneResult`.

        Raises:
            VisionModelError: If loading the backbone fails.
        """
        try:
            return build_vision_backbone(
                self.model_name,
                weights=self.weights,
                pooling=self.pooling,
            )
        except Exception as exc:
            raise VisionModelError(
                f"Failed to initialize model '{self.model_name}': {exc}"
            ) from exc

    def _create_classification_layer(self) -> nn.Module:
        """Create the linear classification head.

        Returns:
            Initialized linear layer mapping concatenated view features to classes.
        """
        input_dim = self.embedding_dim * self.dataset.num_views
        output_dim = self.dataset.get_num_classes_for_training()
        layer = nn.Linear(input_dim, output_dim)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        logger.debug(f"Classification head created: {input_dim} -> {output_dim}")
        return layer

    def _extract_batch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Flatten multi-view images through the backbone and concatenate views.

        Args:
            images: Tensor of shape ``[B, C, H, W]`` or ``[B, V, C, H, W]``.

        Returns:
            Feature tensor of shape ``[B, V * D]``.
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)
        batch_size, num_views, channels, height, width = images.shape
        images_reshaped = images.view(batch_size * num_views, channels, height, width)
        features: torch.Tensor = self.model(images_reshaped)
        return features.view(batch_size, num_views, -1).flatten(start_dim=1)

    def extract_embeddings(
        self,
        dataloader: DataLoader[Any],
        apply_scaling: bool = True,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """Extract embeddings from a DataLoader.

        Args:
            dataloader: DataLoader supplying image batches.
            apply_scaling: Whether to apply ``StandardScaler`` to the output.
            show_progress: Whether to display a progress bar.

        Returns:
            Extracted embedding tensor.

        Raises:
            VisionModelError: On extraction errors.
        """
        try:
            self.model.eval()
            self.head_layer.eval()
            embeddings: list[torch.Tensor] = []

            with torch.no_grad():
                iterator = (
                    tqdm(dataloader, desc="Extracting embeddings", leave=False)
                    if show_progress
                    else dataloader
                )
                for batch in iterator:
                    images = batch["images"].to(self.device)
                    batch_embeddings = self.forward(images)
                    if isinstance(self.head_layer, BNNeckHead):
                        batch_embeddings = self.head_layer.extract_features(
                            batch_embeddings, normalize=True
                        )
                    embeddings.append(batch_embeddings.cpu())

            all_embeddings = torch.cat(embeddings, dim=0)

            if apply_scaling:
                scaler = StandardScaler()
                scaled = scaler.fit_transform(all_embeddings.numpy())
                return torch.tensor(scaled, dtype=torch.float32)

            return all_embeddings

        except Exception as exc:
            raise VisionModelError(f"Failed to extract embeddings: {exc}") from exc

    def extract_val_embeddings(self, apply_scaling: bool = True) -> torch.Tensor:
        """Extract embeddings from the validation set.

        Args:
            apply_scaling: Whether to apply ``StandardScaler``.

        Returns:
            Validation embeddings tensor.
        """
        return self.extract_embeddings(self.val_loader, apply_scaling=apply_scaling)

    def extract_test_embeddings(self, apply_scaling: bool = True) -> torch.Tensor:
        """Extract embeddings from the test set.

        Args:
            apply_scaling: Whether to apply ``StandardScaler``.

        Returns:
            Test embeddings tensor.
        """
        return self.extract_embeddings(self.test_loader, apply_scaling=apply_scaling)

    def finetune(
        self,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int = DEFAULT_FINETUNE_EPOCHS,
        warmup_epochs: int = DEFAULT_WARMUP_EPOCHS,
        scheduler: Any = None,
        early_stopping: dict[str, Any] | None = None,
        save_best: bool = True,
        checkpoint_dir: str | Path | None = None,
        use_amp: bool = DEFAULT_USE_AMP,
        gradient_clip_value: float | None = None,
        resume_from: str | Path | None = None,
        save_latest: bool = True,
        amp_dtype: str = "float16",
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
        invariance_loss_weight: float = 0.0,
    ) -> dict[str, list[Any]]:
        """Fine-tune the vision model.

        Supports resumable Spot-preemption checkpointing via ``checkpoint_dir``
        (writing ``latest_checkpoint.pth`` after each epoch and on ``SIGTERM``)
        and ``resume_from``.

        Args:
            criterion: Loss function.
            optimizer: Optimizer instance.
            epochs: Total training epochs.
            warmup_epochs: Number of warm-up epochs.
            scheduler: Optional LR scheduler applied after warm-up.
            early_stopping: Early-stopping configuration dictionary.
            save_best: Whether to save the best checkpoint.
            checkpoint_dir: Directory for saving checkpoints.
            use_amp: Whether to enable Automatic Mixed Precision.
            gradient_clip_value: Optional maximum gradient norm.
            resume_from: Optional path to a resumable checkpoint file.
            save_latest: Whether to write ``latest_checkpoint.pth`` each epoch.
            amp_dtype: Autocast dtype (``'float16'``, ``'bfloat16'``, or ``'auto'``).
            epoch_callback: Optional callback invoked after each epoch with
                ``(epoch_index, epoch_metrics)`` (e.g., for Optuna pruning).
            invariance_loss_weight: Optional cosine-consistency weight against
                synthetic detail perturbations during training.

        Returns:
            Dictionary containing per-epoch training and validation history.

        Raises:
            VisionModelError: On training errors.
        """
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
            history: dict[str, list[Any]] = {
                "train_loss": [],
                "val_loss": [],
                "val_accuracy": [],
                "val_recall@1": [],
                "val_recall@3": [],
                "val_recall@5": [],
            }

            best_val_loss = float("inf")
            best_epoch = 0
            patience_counter = 0
            best_model_state = None
            best_head_state = None
            start_epoch = 0

            warmup_scheduler = None
            if warmup_epochs > 0:
                warmup_scheduler = self._create_warmup_scheduler(
                    optimizer, warmup_epochs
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
                    self.head_layer.load_state_dict(ckpt["head_layer_state_dict"])
                    if "criterion_state_dict" in ckpt and ckpt["criterion_state_dict"]:
                        criterion.load_state_dict(ckpt["criterion_state_dict"])
                    if "optimizer_state_dict" in ckpt:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    if scheduler is not None and ckpt.get("scheduler_state_dict"):
                        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                    if scaler is not None and ckpt.get("scaler_state_dict"):
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
                    best_epoch = int(ckpt.get("best_epoch", 0))
                    patience_counter = int(ckpt.get("patience_counter", 0))
                    if isinstance(ckpt.get("history"), dict):
                        history = ckpt["history"]
                    start_epoch = int(ckpt.get("epoch", -1)) + 1
                    logger.info(
                        "Resumed training from %s at epoch %d/%d",
                        resume_path,
                        start_epoch + 1,
                        epochs,
                    )

            if threading.current_thread() is threading.main_thread():
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sigterm)
                installed_sigterm = True

            logger.info(
                f"Starting fine-tuning: epochs={epochs}, warmup={warmup_epochs}, "
                f"AMP={use_amp}"
            )

            last_epoch = max(0, start_epoch - 1)
            for epoch in range(start_epoch, epochs):
                last_epoch = epoch
                train_ds = getattr(self.train_loader, "dataset", None)
                if train_ds is not None and hasattr(train_ds, "reshuffle_train_pairs"):
                    train_ds.reshuffle_train_pairs(epoch)
                train_loss = self._train_epoch(
                    criterion,
                    optimizer,
                    epoch,
                    epochs,
                    use_amp=use_amp,
                    scaler=scaler,
                    gradient_clip_value=gradient_clip_value,
                    amp_torch_dtype=resolved_amp_dtype,
                    invariance_loss_weight=invariance_loss_weight,
                )

                val_loss, val_accuracy, val_recalls = self._validate_epoch(
                    criterion, epoch, epochs
                )

                if warmup_scheduler and epoch < warmup_epochs:
                    warmup_scheduler.step()
                elif scheduler:
                    if isinstance(
                        scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                    ):
                        scheduler.step(val_loss)
                    else:
                        scheduler.step()

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_accuracy)
                history["val_recall@1"].append(
                    val_recalls["top1"] if val_recalls else None
                )
                history["val_recall@3"].append(
                    val_recalls["top3"] if val_recalls else None
                )
                history["val_recall@5"].append(
                    val_recalls["top5"] if val_recalls else None
                )

                epoch_metrics: dict[str, float] = {
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                }
                if self.objective == "classification":
                    epoch_metrics["val_accuracy"] = float(val_accuracy)
                if val_recalls:
                    epoch_metrics["val_recall@1"] = float(val_recalls["top1"])
                    epoch_metrics["val_recall@3"] = float(val_recalls["top3"])
                    epoch_metrics["val_recall@5"] = float(val_recalls["top5"])
                log_metrics(
                    epoch_metrics,
                    epoch=epoch + 1,
                    phase="train",
                    prefix=f"Epoch {epoch + 1}/{epochs}",
                    logger=logger,
                )
                if epoch_callback is not None:
                    epoch_callback(epoch, epoch_metrics)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    patience_counter = 0

                    if restore_best_weights:
                        best_model_state = {
                            k: v.cpu().clone()
                            for k, v in self.model.state_dict().items()
                        }
                        best_head_state = {
                            k: v.cpu().clone()
                            for k, v in self.head_layer.state_dict().items()
                        }
                        logger.info(
                            f"Best model saved to memory (epoch {epoch + 1}, "
                            f"val_loss={val_loss:.4f})"
                        )

                    if save_best and checkpoint_dir:
                        self._save_checkpoint(checkpoint_dir, epoch, val_loss, "best")
                        logger.info(
                            f"Checkpoint saved: "
                            f"{checkpoint_dir}/checkpoint_epoch_{epoch}_best.pth"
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
                        criterion=criterion,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        best_val_loss=best_val_loss,
                        best_epoch=best_epoch,
                        patience_counter=patience_counter,
                        history=history,
                    )

                if stop_requested:
                    logger.warning(
                        "Stopping fine-tuning cleanly after epoch %d due to SIGTERM.",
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
                        f"Best val_loss: {best_val_loss:.4f} at epoch {best_epoch + 1}"
                    )
                    logger.info(f"Epochs without improvement: {patience_counter}")
                    break

            if (
                restore_best_weights
                and best_model_state is not None
                and best_head_state is not None
            ):
                logger.info(
                    f"Restoring best model weights (epoch {best_epoch + 1}, "
                    f"val_loss={best_val_loss:.4f})"
                )
                self.model.load_state_dict(best_model_state)
                self.head_layer.load_state_dict(best_head_state)
                self.model.to(self.device)
                self.head_layer.to(self.device)
            else:
                logger.info(f"Using final epoch weights (epoch {last_epoch + 1})")

            logger.info("Fine-tuning complete.")
            return history

        except Exception as exc:
            if type(exc).__name__ == "TrialPruned":
                raise
            raise VisionModelError(f"Fine-tuning failed: {exc}") from exc
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)

    def _create_warmup_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Create a linear warm-up LR scheduler.

        Args:
            optimizer: Optimizer to schedule.
            warmup_epochs: Number of warm-up epochs.

        Returns:
            Configured ``LambdaLR`` warm-up scheduler.
        """

        def lr_lambda(current_epoch: int) -> float:
            if current_epoch < warmup_epochs:
                return float(current_epoch + 1) / warmup_epochs
            return 1.0

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def _train_epoch(
        self,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        total_epochs: int,
        use_amp: bool = False,
        scaler: torch.amp.GradScaler | None = None,
        gradient_clip_value: float | None = None,
        amp_torch_dtype: torch.dtype = torch.float16,
        invariance_loss_weight: float = 0.0,
    ) -> float:
        """Run one training epoch.

        Args:
            criterion: Loss function.
            optimizer: Optimizer instance.
            epoch: Zero-based epoch index.
            total_epochs: Total number of epochs.
            use_amp: Whether AMP is active.
            scaler: Optional ``GradScaler`` for AMP.
            gradient_clip_value: Optional maximum gradient norm.
            amp_torch_dtype: PyTorch dtype passed to ``torch.amp.autocast``.
            invariance_loss_weight: Optional cosine-consistency weight against
                synthetic detail perturbations during training.

        Returns:
            Average training loss for the epoch.

        Raises:
            VisionModelError: If the model objective is unknown.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        device_type = "cuda" if self.device.type == "cuda" else "cpu"

        with tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{total_epochs} [Train]",
            leave=False,
        ) as pbar:
            for batch in pbar:
                images = batch["images"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                optimizer.zero_grad()

                with torch.amp.autocast(
                    device_type=device_type,
                    dtype=amp_torch_dtype,
                    enabled=use_amp,
                ):
                    embeddings = self._extract_batch_features(images)
                    if isinstance(self.head_layer, BNNeckHead) and isinstance(
                        criterion, CompositeReIDLoss
                    ):
                        head_out = self.head_layer(embeddings)
                        loss = criterion(head_out, labels)
                    elif self.objective == "classification":
                        outputs = self.head_layer(embeddings)
                        loss = criterion(outputs, labels)
                    elif self.objective == "metric_learning":
                        loss = criterion(embeddings, labels)
                    else:
                        raise VisionModelError(f"Unknown objective: '{self.objective}'")

                    if invariance_loss_weight > 0:
                        perturbed = _apply_detail_perturbation_batch(images)
                        pert_emb = self._extract_batch_features(perturbed)
                        cons_loss = 1.0 - functional.cosine_similarity(
                            embeddings, pert_emb, dim=-1
                        ).mean()
                        loss = loss + float(invariance_loss_weight) * cons_loss

                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    if gradient_clip_value is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), gradient_clip_value
                        )
                        head_params = list(self.head_layer.parameters())
                        if head_params:
                            torch.nn.utils.clip_grad_norm_(
                                head_params, gradient_clip_value
                            )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if gradient_clip_value is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), gradient_clip_value
                        )
                        head_params = list(self.head_layer.parameters())
                        if head_params:
                            torch.nn.utils.clip_grad_norm_(
                                head_params, gradient_clip_value
                            )
                    optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    def _validate_epoch(
        self,
        criterion: nn.Module,
        epoch: int,
        total_epochs: int,
    ) -> tuple[float, float, dict[str, float] | None]:
        """Run one validation epoch.

        Args:
            criterion: Loss function.
            epoch: Zero-based epoch index.
            total_epochs: Total number of epochs.

        Returns:
            Tuple of ``(avg_loss, accuracy, recall_metrics_or_none)``.
        """
        self.model.eval()
        self.head_layer.eval()

        total_loss = 0.0
        correct_cls = 0
        total_cls_samples = 0
        running_emb: list[torch.Tensor] = []
        running_lbl: list[torch.Tensor] = []

        with (
            torch.no_grad(),
            tqdm(
                self.val_loader,
                desc=f"Epoch {epoch + 1}/{total_epochs} [Val]",
                leave=False,
            ) as pbar,
        ):
            for batch in pbar:
                images = batch["images"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                emb = self._extract_batch_features(images)

                if isinstance(self.head_layer, BNNeckHead) and isinstance(
                    criterion, CompositeReIDLoss
                ):
                    head_out = self.head_layer(emb)
                    loss = criterion(head_out, labels)
                    total_loss += loss.item()
                    running_emb.append(head_out["bn_features"].cpu())
                    running_lbl.append(labels.cpu())
                    pbar.set_postfix({"loss": f"{(total_loss / (pbar.n + 1)):.4f}"})
                elif self.objective == "classification":
                    outputs = self.head_layer(emb)
                    loss = criterion(outputs, labels)
                    total_loss += loss.item()

                    preds = outputs.argmax(1)
                    correct_cls += int((preds == labels).sum().item())
                    total_cls_samples += int(labels.size(0))

                    acc = 100.0 * correct_cls / max(1, total_cls_samples)
                    pbar.set_postfix(
                        {
                            "loss": f"{(total_loss / (pbar.n + 1)):.4f}",
                            "acc": f"{acc:.2f}%",
                        }
                    )
                else:
                    loss = criterion(emb, labels)
                    total_loss += loss.item()
                    running_emb.append(emb.cpu())
                    running_lbl.append(labels.cpu())
                    pbar.set_postfix({"loss": f"{(total_loss / (pbar.n + 1)):.4f}"})

        avg_loss = total_loss / len(self.val_loader)
        if self.objective == "classification":
            final_acc = 100.0 * correct_cls / max(1, total_cls_samples)
            return avg_loss, final_acc, None

        final_recalls = _compute_batch_recalls(
            torch.cat(running_emb, dim=0),
            torch.cat(running_lbl, dim=0),
        )
        return avg_loss, 0.0, final_recalls

    def evaluate(
        self,
        dataloader: DataLoader[Any] | None = None,
        distance_metric: str = "cosine",
        k_values: Sequence[int] = (1, 3, 5),
    ) -> dict[str, Any]:
        """Evaluate the model using accuracy or KNN recall@K.

        Args:
            dataloader: DataLoader to evaluate. Defaults to ``val_loader``.
            distance_metric: Distance metric (``'cosine'`` or ``'euclidean'``).
            k_values: K values for recall@K.

        Returns:
            Dictionary of evaluation metrics.

        Raises:
            ValueError: If ``distance_metric`` is unsupported.
            VisionModelError: If the model objective is unknown.
        """
        if dataloader is None:
            dataloader = self.val_loader

        self.model.eval()
        self.head_layer.eval()

        query_emb_list: list[torch.Tensor] = []
        query_lbl_list: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in tqdm(
                dataloader, desc="Extracting query embeddings", leave=False
            ):
                images = batch["images"].to(self.device)
                labels = batch["labels"]
                embeddings = self._extract_batch_features(images)
                query_emb_list.append(embeddings.cpu())
                query_lbl_list.append(labels)

        query_embeddings = torch.cat(query_emb_list, dim=0)
        query_labels = torch.cat(query_lbl_list, dim=0)

        if self.objective == "classification":
            outputs = self.head_layer(query_embeddings.to(self.device))
            _, predicted = outputs.max(1)
            predicted = predicted.cpu()
            correct = int((predicted == query_labels).sum().item())
            accuracy = 100.0 * correct / len(query_labels)
            return {
                "accuracy": accuracy,
                "correct": correct,
                "total": len(query_labels),
                "method": "classification",
            }

        if self.objective == "metric_learning":
            if distance_metric == "cosine":
                distance: Any = CosineSimilarity()
            elif distance_metric == "euclidean":
                distance = LpDistance(p=2, normalize_embeddings=False)
            else:
                raise ValueError(f"Unsupported distance metric: '{distance_metric}'")

            ref_emb_list: list[torch.Tensor] = []
            ref_lbl_list: list[torch.Tensor] = []
            with torch.no_grad():
                for batch in tqdm(
                    self.train_loader,
                    desc="Extracting reference embeddings",
                    leave=False,
                ):
                    images = batch["images"].to(self.device)
                    labels = batch["labels"]
                    embeddings = self._extract_batch_features(images)
                    ref_emb_list.append(embeddings.cpu())
                    ref_lbl_list.append(labels)

            reference_embeddings = torch.cat(ref_emb_list, dim=0)
            reference_labels = torch.cat(ref_lbl_list, dim=0)

            if distance_metric == "cosine":
                query_embeddings = functional.normalize(query_embeddings, p=2, dim=1)
                reference_embeddings = functional.normalize(
                    reference_embeddings, p=2, dim=1
                )

            dist_matrix = distance(query_embeddings, reference_embeddings)
            results: dict[str, Any] = {
                "method": "metric_learning_inference",
                "distance_metric": distance_metric,
                "num_reference": len(reference_labels),
                "num_query": len(query_labels),
            }

            max_k = min(max(k_values), len(reference_labels))
            _, indices = torch.topk(dist_matrix, k=max_k, dim=1, largest=False)

            for k in k_values:
                effective_k = min(k, max_k)
                topk_indices = indices[:, :effective_k]
                topk_labels = reference_labels[topk_indices]
                correct_mask = (topk_labels == query_labels.unsqueeze(1)).any(dim=1)
                results[f"recall@{k}"] = correct_mask.float().mean().item() * 100.0

            results["accuracy"] = results.get("recall@1", 0.0)
            return results

        raise VisionModelError(f"Unknown objective: '{self.objective}'")

    def save_model(self, save_path: str | Path, **kwargs: Any) -> None:
        """Save the full model checkpoint to disk.

        Args:
            save_path: Directory in which to write the checkpoint file.
            **kwargs: Extra metadata stored in the checkpoint.
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        model_path = save_path / DEFAULT_WEIGHTS_FILENAME

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "head_layer_state_dict": self.head_layer.state_dict(),
            "model_config": {
                "name": self.name,
                "model_name": self.model_name,
                "weights": self.weights,
                "embedding_dim": self.embedding_dim,
                "num_classes": self.dataset.get_num_classes_for_training(),
                "num_views": self.dataset.num_views,
            },
            "metadata": kwargs,
        }

        torch.save(checkpoint, model_path)
        logger.info(f"Model saved to: {model_path}")

    def load_model(self, load_path: str | Path) -> dict[str, Any]:
        """Load a previously saved checkpoint.

        Args:
            load_path: Directory containing the checkpoint file.

        Returns:
            Checkpoint metadata dictionary.

        Raises:
            VisionModelError: If the checkpoint cannot be found or loaded.
        """
        load_path = Path(load_path)
        model_path = load_path / DEFAULT_WEIGHTS_FILENAME

        if not model_path.exists():
            raise VisionModelError(f"No checkpoint found at: {model_path}")

        try:
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.head_layer.load_state_dict(checkpoint["head_layer_state_dict"])

            config = checkpoint.get("model_config", {})
            num_training_classes = self.dataset.get_num_classes_for_training()
            if config.get("num_classes") != num_training_classes:
                logger.warning(
                    f"Class count mismatch: checkpoint={config.get('num_classes')}, "
                    f"current={num_training_classes}"
                )

            logger.info(f"Model loaded from: {model_path}")
            metadata: dict[str, Any] = checkpoint.get("metadata", {})
            return metadata

        except Exception as exc:
            raise VisionModelError(f"Failed to load model: {exc}") from exc

    def _save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        epoch: int,
        accuracy: float,
        suffix: str = "",
    ) -> None:
        """Save an intermediate training checkpoint.

        Args:
            checkpoint_dir: Directory in which to write the checkpoint.
            epoch: Current epoch index.
            accuracy: Metric value to record.
            suffix: Optional filename suffix.
        """
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            f"checkpoint_epoch_{epoch}_{suffix}.pth"
            if suffix
            else f"checkpoint_epoch_{epoch}.pth"
        )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "head_layer_state_dict": self.head_layer.state_dict(),
            "accuracy": accuracy,
            "model_config": {
                "name": self.name,
                "model_name": self.model_name,
                "embedding_dim": self.embedding_dim,
            },
        }
        torch.save(checkpoint, checkpoint_dir / filename)

    def _save_resumable_checkpoint(
        self,
        *,
        checkpoint_dir: str | Path,
        epoch: int,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: torch.amp.GradScaler | None,
        best_val_loss: float,
        best_epoch: int,
        patience_counter: int,
        history: dict[str, list[Any]],
    ) -> Path:
        """Persist a full resumable training state as ``latest_checkpoint.pth``."""
        target_dir = Path(checkpoint_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / "latest_checkpoint.pth"
        checkpoint: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "head_layer_state_dict": self.head_layer.state_dict(),
            "criterion_state_dict": criterion.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None and hasattr(scheduler, "state_dict")
                else None
            ),
            "scaler_state_dict": (scaler.state_dict() if scaler is not None else None),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "model_config": {
                "name": self.name,
                "model_name": self.model_name,
                "embedding_dim": self.embedding_dim,
            },
        }
        torch.save(checkpoint, path)
        return path

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized multi-view embeddings averaged over views.

        Args:
            images: Input tensor of shape ``[B, C, H, W]`` or ``[B, V, C, H, W]``.

        Returns:
            L2-normalized embeddings of shape ``[B, D]``.
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)

        batch_size, num_views, channels, height, width = images.shape
        images_reshaped = images.view(batch_size * num_views, channels, height, width)

        self.model.eval()
        with torch.no_grad():
            embeddings: torch.Tensor = self.model(images_reshaped)

        embeddings = embeddings.view(batch_size, num_views, -1).mean(dim=1)
        normalized: torch.Tensor = functional.normalize(embeddings, p=2, dim=1)
        return normalized

    def get_model_info(self) -> dict[str, Any]:
        """Return a summary dictionary of model configuration and size.

        Returns:
            Dictionary of model metadata and parameter counts.
        """
        return {
            "name": self.name,
            "model_name": self.model_name,
            "provider": self.provider,
            "weights": self.weights,
            "use_lora": self.use_lora,
            "device": str(self.device),
            "batch_size": self.batch_size,
            "embedding_dim": self.embedding_dim,
            "num_classes": self.dataset.get_num_classes_for_training(),
            "num_total_classes": self.dataset.get_total_num_classes(),
            "num_views": self.dataset.num_views,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
            "model_size_mb": sum(
                p.numel() * p.element_size() for p in self.parameters()
            )
            / (1024**2),
        }

    def __str__(self) -> str:
        """Return a human-readable summary of the model.

        Returns:
            Formatted summary string.
        """
        info = self.get_model_info()
        return (
            f"MultiViewVisionModel(\n"
            f"  name='{info['name']}',\n"
            f"  base_model='{info['model_name']}',\n"
            f"  device='{info['device']}',\n"
            f"  classes={info['num_classes']},\n"
            f"  views={info['num_views']},\n"
            f"  batch_size={info['batch_size']},\n"
            f"  parameters={info['total_parameters']:,}\n"
            f")"
        )

    def __repr__(self) -> str:
        """Return a concise string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return f"MultiViewVisionModel(name='{self.name}', model='{self.model_name}')"


def create_vision_model(
    model_name: str,
    dataset_dict: dict[str, Any],
    device: torch.device | None = None,
    weights: str = "DEFAULT",
    batch_size: int = DEFAULT_BATCH_SIZE,
    **kwargs: Any,
) -> MultiViewVisionModel:
    """Create and return a ``MultiViewVisionModel`` instance.

    Args:
        model_name: Torchvision model identifier.
        dataset_dict: Dictionary containing dataset and DataLoaders.
        device: Compute device. Defaults to CUDA if available, else CPU.
        weights: Pretrained weights identifier.
        batch_size: Batch size.
        **kwargs: Extra keyword arguments forwarded to ``MultiViewVisionModel``.

    Returns:
        Initialized ``MultiViewVisionModel``.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    name = kwargs.pop("name", f"{model_name.title()}_MultiView")

    return MultiViewVisionModel(
        name=name,
        model_name=model_name,
        weights=weights,
        device=device,
        dataset_dict=dataset_dict,
        batch_size=batch_size,
        **kwargs,
    )
