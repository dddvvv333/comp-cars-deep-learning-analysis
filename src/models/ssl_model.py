"""Self-supervised learning (SSL) vision trainer for unlabeled vehicle images.

Supports three SSL paradigms over any backbone from
:mod:`src.models.backbone_factory`:

- **SimCLR**: Symmetric NT-Xent contrastive learning with a 2-layer MLP projector.
- **BYOL**: Bootstrap Your Own Latent with EMA momentum target encoder and
  predictor head (stable at modest batch sizes on single T4/L4 GPUs).
- **DINO**: Multi-crop student-teacher self-distillation with centering and
  sharpening.
"""

from __future__ import annotations

import copy
import math
import signal
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from src.config.defaults import (
    DEFAULT_SSL_CENTER_MOMENTUM,
    DEFAULT_SSL_EMA_MOMENTUM,
    DEFAULT_SSL_HIDDEN_DIM,
    DEFAULT_SSL_METHOD,
    DEFAULT_SSL_OUT_DIM,
    DEFAULT_SSL_PROJ_DIM,
    DEFAULT_SSL_STUDENT_TEMP,
    DEFAULT_SSL_TEACHER_TEMP,
    DEFAULT_SSL_TEMPERATURE,
    DEFAULT_WEIGHTS,
)
from src.utils.logging import get_logger, log_metrics

from .backbone_factory import BackboneResult, build_vision_backbone
from .base import resolve_amp_dtype, setup_amp_scaler

__all__ = [
    "SelfSupervisedVisionModel",
    "SSLModelError",
    "create_ssl_model",
]

logger = get_logger(__name__)

_VALID_SSL_METHODS: frozenset[str] = frozenset({"simclr", "byol", "dino"})


class SSLModelError(Exception):
    """Domain-specific exception for self-supervised vision model errors."""


class _MLPProjector(nn.Module):
    """Two-layer MLP projection head with BatchNorm and ReLU."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class _DINOHead(nn.Module):
    """DINO projection head: 2-layer MLP -> L2-normalize -> Linear."""

    def __init__(
        self, in_dim: int, hidden_dim: int, bottleneck_dim: int, out_dim: int
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x)
        h = functional.normalize(h, dim=-1, p=2)
        out: torch.Tensor = self.last_layer(h)
        return out


def _is_trial_pruned(exc: BaseException) -> bool:
    """Return True if ``exc`` is an ``optuna.TrialPruned`` exception."""
    return type(exc).__name__ == "TrialPruned"


class SelfSupervisedVisionModel(nn.Module):
    """Self-supervised trainer wrapping any vision backbone factory output."""

    def __init__(
        self,
        model_name: str,
        ssl_method: str = DEFAULT_SSL_METHOD,
        weights: str | None = DEFAULT_WEIGHTS,
        pooling: str = "cls",
        device: torch.device | str | None = None,
        proj_dim: int = DEFAULT_SSL_PROJ_DIM,
        hidden_dim: int = DEFAULT_SSL_HIDDEN_DIM,
        temperature: float = DEFAULT_SSL_TEMPERATURE,
        ema_momentum: float = DEFAULT_SSL_EMA_MOMENTUM,
        out_dim: int = DEFAULT_SSL_OUT_DIM,
        student_temp: float = DEFAULT_SSL_STUDENT_TEMP,
        teacher_temp: float = DEFAULT_SSL_TEACHER_TEMP,
        center_momentum: float = DEFAULT_SSL_CENTER_MOMENTUM,
        backbone_override: BackboneResult | None = None,
    ) -> None:
        """Initialize the SSL model.

        Args:
            model_name: Backbone specifier passed to ``build_vision_backbone``.
            ssl_method: One of ``"simclr"``, ``"byol"``, or ``"dino"``.
            weights: Pretrained weights identifier (or ``None`` for scratch).
            pooling: Pooling mode for HuggingFace ViT/DINOv2 backbones.
            device: Compute device (defaults to CUDA if available, else CPU).
            proj_dim: Projector output / bottleneck dimension.
            hidden_dim: Hidden width for projector/predictor MLPs.
            temperature: NT-Xent softmax temperature (SimCLR).
            ema_momentum: Base momentum for EMA target updates (BYOL/DINO).
            out_dim: Output prototype dimension (DINO).
            student_temp: Student softmax temperature (DINO).
            teacher_temp: Teacher softmax temperature (DINO).
            center_momentum: EMA momentum for DINO teacher centering buffer.
            backbone_override: Optional pre-built :class:`BackboneResult`.

        Raises:
            ValueError: If ``ssl_method`` or numeric hyperparameters are invalid.
        """
        super().__init__()
        method = ssl_method.strip().lower()
        if method not in _VALID_SSL_METHODS:
            raise ValueError(
                f"Unsupported ssl_method '{ssl_method}'. "
                f"Expected one of {sorted(_VALID_SSL_METHODS)}."
            )
        if proj_dim <= 0 or hidden_dim <= 0 or out_dim <= 0:
            raise ValueError("proj_dim, hidden_dim, and out_dim must be > 0.")
        if temperature <= 0 or student_temp <= 0 or teacher_temp <= 0:
            raise ValueError(
                "temperature, student_temp, and teacher_temp must be > 0."
            )
        if not (0.0 <= ema_momentum < 1.0):
            raise ValueError("ema_momentum must be in [0, 1).")
        if not (0.0 <= center_momentum < 1.0):
            raise ValueError("center_momentum must be in [0, 1).")

        self.model_name = model_name
        self.ssl_method = method
        self.weights = weights
        self.pooling = pooling
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.temperature = float(temperature)
        self.ema_momentum = float(ema_momentum)
        self.out_dim = int(out_dim)
        self.student_temp = float(student_temp)
        self.teacher_temp = float(teacher_temp)
        self.center_momentum = float(center_momentum)

        backbone_res = (
            backbone_override
            if backbone_override is not None
            else build_vision_backbone(model_name, weights=weights, pooling=pooling)
        )
        self.backbone: nn.Module = backbone_res.module
        self.embedding_dim = backbone_res.embedding_dim
        self.provider = backbone_res.provider

        self.projector: nn.Module | None = None
        self.predictor: nn.Module | None = None
        self.head: nn.Module | None = None
        self.target_backbone: nn.Module | None = None
        self.target_projector: nn.Module | None = None
        self.target_head: nn.Module | None = None

        if self.ssl_method == "simclr":
            self.projector = _MLPProjector(
                self.embedding_dim, self.hidden_dim, self.proj_dim
            )
        elif self.ssl_method == "byol":
            self.projector = _MLPProjector(
                self.embedding_dim, self.hidden_dim, self.proj_dim
            )
            self.predictor = _MLPProjector(
                self.proj_dim, self.hidden_dim, self.proj_dim
            )
            self.target_backbone = copy.deepcopy(self.backbone)
            self.target_projector = copy.deepcopy(self.projector)
            for param in self.target_backbone.parameters():
                param.requires_grad_(False)
            for param in self.target_projector.parameters():
                param.requires_grad_(False)
        else:  # dino
            self.head = _DINOHead(
                self.embedding_dim, self.hidden_dim, self.proj_dim, self.out_dim
            )
            self.target_backbone = copy.deepcopy(self.backbone)
            self.target_head = copy.deepcopy(self.head)
            for param in self.target_backbone.parameters():
                param.requires_grad_(False)
            for param in self.target_head.parameters():
                param.requires_grad_(False)
            self.register_buffer("center", torch.zeros(1, self.out_dim))

        self.to(self.device)

    def _simclr_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute symmetric NT-Xent loss between two projected batches."""
        batch_size = z1.shape[0]
        if batch_size < 2:
            return functional.mse_loss(
                functional.normalize(z1, dim=-1),
                functional.normalize(z2, dim=-1),
            )
        z1_n = functional.normalize(z1, dim=-1)
        z2_n = functional.normalize(z2, dim=-1)
        reps = torch.cat([z1_n, z2_n], dim=0)  # [2B, D]
        logits = torch.matmul(reps, reps.T) / self.temperature
        mask = torch.eye(2 * batch_size, device=logits.device, dtype=torch.bool)
        logits = logits.masked_fill(mask, float("-inf"))
        targets = torch.cat(
            [
                torch.arange(batch_size, 2 * batch_size, device=logits.device),
                torch.arange(0, batch_size, device=logits.device),
            ],
            dim=0,
        )
        return functional.cross_entropy(logits, targets)

    def _byol_loss(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute symmetric normalized MSE loss between predictions & targets."""
        p1_n = functional.normalize(p1, dim=-1)
        p2_n = functional.normalize(p2, dim=-1)
        t1_n = functional.normalize(t1.detach(), dim=-1)
        t2_n = functional.normalize(t2.detach(), dim=-1)
        loss_1 = 2.0 - 2.0 * (p1_n * t2_n).sum(dim=-1)
        loss_2 = 2.0 - 2.0 * (p2_n * t1_n).sum(dim=-1)
        return 0.5 * (loss_1 + loss_2).mean()

    def _dino_loss(
        self,
        student_outs: list[torch.Tensor],
        teacher_outs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute DINO cross-entropy loss across multi-crop views."""
        center: torch.Tensor = self.center  # type: ignore[assignment]
        total_loss = torch.zeros((), device=self.device)
        n_terms = 0
        for iq, t_out in enumerate(teacher_outs):
            t_probs = functional.softmax(
                (t_out.detach() - center) / self.teacher_temp, dim=-1
            )
            for iv, s_out in enumerate(student_outs):
                if iv == iq:
                    continue
                s_log_probs = functional.log_softmax(
                    s_out / self.student_temp, dim=-1
                )
                total_loss = (
                    total_loss + torch.sum(-t_probs * s_log_probs, dim=-1).mean()
                )
                n_terms += 1

        loss = total_loss / max(n_terms, 1)
        with torch.no_grad():
            batch_center = torch.cat(teacher_outs, dim=0).mean(dim=0, keepdim=True)
            center.mul_(self.center_momentum).add_(
                batch_center * (1.0 - self.center_momentum)
            )
        return loss

    @torch.no_grad()
    def _update_ema(self, momentum: float) -> None:
        """Update target backbone and target head/projector via EMA."""
        if self.target_backbone is not None:
            for online_p, target_p in zip(
                self.backbone.parameters(),
                self.target_backbone.parameters(),
                strict=True,
            ):
                target_p.data.mul_(momentum).add_(online_p.data, alpha=1.0 - momentum)

        if self.ssl_method == "byol" and self.projector is not None:
            assert self.target_projector is not None
            for online_p, target_p in zip(
                self.projector.parameters(),
                self.target_projector.parameters(),
                strict=True,
            ):
                target_p.data.mul_(momentum).add_(online_p.data, alpha=1.0 - momentum)
        elif self.ssl_method == "dino" and self.head is not None:
            assert self.target_head is not None
            for online_p, target_p in zip(
                self.head.parameters(),
                self.target_head.parameters(),
                strict=True,
            ):
                target_p.data.mul_(momentum).add_(online_p.data, alpha=1.0 - momentum)

    def _compute_batch_loss(self, batch: Any) -> torch.Tensor:
        """Run one forward SSL step on a list of augmented view tensors."""
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise SSLModelError(
                "SSL dataloader must yield a list/tuple of at least 2 view tensors."
            )
        views = [v.to(self.device, non_blocking=True) for v in batch]

        if self.ssl_method == "simclr":
            assert self.projector is not None
            z1 = self.projector(self.backbone(views[0]))
            z2 = self.projector(self.backbone(views[1]))
            return self._simclr_loss(z1, z2)

        if self.ssl_method == "byol":
            assert (
                self.projector is not None
                and self.predictor is not None
                and self.target_backbone is not None
                and self.target_projector is not None
            )
            p1 = self.predictor(self.projector(self.backbone(views[0])))
            p2 = self.predictor(self.projector(self.backbone(views[1])))
            with torch.no_grad():
                t1 = self.target_projector(self.target_backbone(views[0]))
                t2 = self.target_projector(self.target_backbone(views[1]))
            return self._byol_loss(p1, p2, t1, t2)

        # dino
        assert (
            self.head is not None
            and self.target_backbone is not None
            and self.target_head is not None
        )
        student_outs = [self.head(self.backbone(v)) for v in views]
        with torch.no_grad():
            teacher_outs = [
                self.target_head(self.target_backbone(v)) for v in views[:2]
            ]
        return self._dino_loss(student_outs, teacher_outs)

    def _save_resume_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        scaler: torch.amp.GradScaler | None,
        best_loss: float,
        best_epoch: int,
        history: dict[str, Any],
    ) -> None:
        """Persist a resumable SSL training checkpoint."""
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "history": history,
            "ssl_method": self.ssl_method,
            "model_name": self.model_name,
        }
        torch.save(payload, checkpoint_path)
        logger.info("Saved SSL checkpoint to %s (epoch %d)", checkpoint_path, epoch + 1)

    def _trainable_parameters(self) -> list[nn.Parameter]:
        """Return all parameters with ``requires_grad=True``."""
        return [p for p in self.parameters() if p.requires_grad]

    def _cosine_ema_momentum(self, step: int, total_steps: int) -> float:
        """Cosine schedule from ``self.ema_momentum`` to ``1.0``."""
        if total_steps <= 1:
            return self.ema_momentum
        progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
        return 1.0 - (1.0 - self.ema_momentum) * (
            0.5 * (math.cos(math.pi * progress) + 1.0)
        )

    def train_ssl(
        self,
        dataloader: DataLoader[Any],
        epochs: int = 10,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 1,
        use_amp: bool = False,
        amp_dtype: str = "float16",
        gradient_clip_value: float | None = 1.0,
        checkpoint_dir: str | Path | None = None,
        resume_from: str | Path | None = None,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Run self-supervised pretraining over an unlabeled DataLoader.

        Args:
            dataloader: Yields lists/tuples of augmented view tensors.
            epochs: Total training epochs.
            lr: Peak AdamW learning rate.
            weight_decay: AdamW weight decay.
            warmup_epochs: Number of linear warmup epochs.
            use_amp: Enable Automatic Mixed Precision on CUDA.
            amp_dtype: ``"float16"``, ``"bfloat16"``, or ``"auto"``.
            gradient_clip_value: Optional max gradient norm.
            checkpoint_dir: Optional directory for resumable/Spot checkpoints.
            resume_from: Explicit checkpoint path or ``"auto"``.
            epoch_callback: Optional callback invoked after each epoch.

        Returns:
            Dictionary with ``train_loss``, ``best_loss``, ``best_epoch``, and
            ``ssl_method``.
        """
        if epochs <= 0:
            raise ValueError("epochs must be > 0.")

        enabled_amp, scaler = setup_amp_scaler(
            self.device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        resolved_dtype = resolve_amp_dtype(self.device, amp_dtype)
        optimizer = torch.optim.AdamW(
            self._trainable_parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        effective_warmup = max(0, min(warmup_epochs, epochs - 1))
        scheduler: torch.optim.lr_scheduler.LRScheduler
        if effective_warmup > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=effective_warmup,
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, epochs - effective_warmup),
                eta_min=lr * 0.01,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[effective_warmup],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=lr * 0.01
            )

        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        latest_ckpt = ckpt_dir / "latest_ssl_checkpoint.pth" if ckpt_dir else None

        history: dict[str, Any] = {
            "train_loss": [],
            "best_loss": float("inf"),
            "best_epoch": 0,
            "ssl_method": self.ssl_method,
        }
        best_loss = float("inf")
        best_epoch = 0
        best_backbone_state: dict[str, torch.Tensor] | None = None
        start_epoch = 0

        resume_path: Path | None = None
        if resume_from is not None:
            if str(resume_from) == "auto":
                if latest_ckpt is not None and latest_ckpt.exists():
                    resume_path = latest_ckpt
            else:
                candidate = Path(resume_from)
                if candidate.exists():
                    resume_path = candidate
                else:
                    raise SSLModelError(f"Resume checkpoint not found: {candidate}")

        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location=self.device, weights_only=True)
            self.load_state_dict(ckpt["model_state_dict"])
            if ckpt.get("optimizer_state_dict"):
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scheduler_state_dict"):
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scaler is not None and ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            best_loss = float(ckpt.get("best_loss", float("inf")))
            best_epoch = int(ckpt.get("best_epoch", 0))
            if isinstance(ckpt.get("history"), dict):
                history = ckpt["history"]
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            logger.info(
                "Resumed SSL training from %s at epoch %d/%d",
                resume_path,
                start_epoch + 1,
                epochs,
            )

        stop_requested = False
        prev_sigterm: Any = None
        installed_sigterm = False

        def _handle_sigterm(signum: int, frame: Any) -> None:
            nonlocal stop_requested
            logger.warning("SIGTERM received; will checkpoint SSL state after epoch.")
            stop_requested = True

        total_steps = max(1, epochs * max(1, len(dataloader)))
        global_step = start_epoch * max(1, len(dataloader))

        try:
            if threading.current_thread() is threading.main_thread():
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sigterm)
                installed_sigterm = True

            for epoch in range(start_epoch, epochs):
                self.train()
                epoch_loss = 0.0
                num_batches = 0

                for batch in dataloader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=resolved_dtype,
                        enabled=enabled_amp,
                    ):
                        loss = self._compute_batch_loss(batch)

                    if scaler is not None:
                        scaler.scale(loss).backward()
                        if gradient_clip_value is not None:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                self._trainable_parameters(), gradient_clip_value
                            )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        if gradient_clip_value is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self._trainable_parameters(), gradient_clip_value
                            )
                        optimizer.step()

                    if self.ssl_method in ("byol", "dino"):
                        mom = self._cosine_ema_momentum(global_step, total_steps)
                        self._update_ema(mom)

                    epoch_loss += float(loss.detach().item())
                    num_batches += 1
                    global_step += 1

                scheduler.step()
                mean_loss = epoch_loss / max(num_batches, 1)
                current_lr = float(optimizer.param_groups[0]["lr"])

                history["train_loss"].append(mean_loss)
                if mean_loss < best_loss:
                    best_loss = mean_loss
                    best_epoch = epoch
                    best_backbone_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.backbone.state_dict().items()
                    }
                history["best_loss"] = best_loss
                history["best_epoch"] = best_epoch

                log_metrics(
                    {"train_loss": mean_loss, "lr": current_lr},
                    epoch=epoch + 1,
                    phase="ssl",
                    prefix=f"SSL Epoch {epoch + 1}/{epochs}",
                    logger=logger,
                )

                if latest_ckpt is not None:
                    self._save_resume_checkpoint(
                        latest_ckpt,
                        epoch=epoch,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        best_loss=best_loss,
                        best_epoch=best_epoch,
                        history=history,
                    )

                if epoch_callback is not None:
                    epoch_callback(
                        epoch,
                        {"train_loss": mean_loss, "val_loss": mean_loss},
                    )

                if stop_requested:
                    logger.warning("Stopping SSL training early after SIGTERM.")
                    break

        except Exception as exc:
            if _is_trial_pruned(exc):
                raise
            if isinstance(exc, SSLModelError):
                raise
            raise SSLModelError(f"SSL training failed: {exc}") from exc
        finally:
            if installed_sigterm and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

        if best_backbone_state is not None:
            self.backbone.load_state_dict(
                {k: v.to(self.device) for k, v in best_backbone_state.items()}
            )
        return history

    def save_backbone(self, path: str | Path) -> Path:
        """Save only the SSL-pretrained backbone weights and metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "backbone_state_dict": self.backbone.state_dict(),
            "model_name": self.model_name,
            "provider": self.provider,
            "embedding_dim": self.embedding_dim,
            "ssl_method": self.ssl_method,
            "pooling": self.pooling,
        }
        torch.save(payload, target)
        logger.info("Saved SSL backbone checkpoint to %s", target)
        return target

    @torch.no_grad()
    def extract_embeddings(self, dataloader: DataLoader[Any]) -> torch.Tensor:
        """Extract CPU feature vectors from dict, single-view, or multi-view loaders."""
        self.backbone.eval()
        features: list[torch.Tensor] = []

        for batch in dataloader:
            if isinstance(batch, dict) and "images" in batch:
                images = batch["images"]
                if not isinstance(images, torch.Tensor):
                    raise SSLModelError(
                        "Unsupported batch['images'] type in extract_embeddings()."
                    )
                if images.ndim == 5:
                    bsz, n_views, ch, h, w = images.shape
                    flat = images.reshape(bsz * n_views, ch, h, w).to(
                        self.device, non_blocking=True
                    )
                    emb = (
                        self.backbone(flat)
                        .reshape(bsz, n_views, -1)
                        .mean(dim=1)
                    )
                elif images.ndim == 4:
                    emb = self.backbone(images.to(self.device, non_blocking=True))
                else:
                    raise SSLModelError(
                        "Expected 4-D or 5-D batch['images'] tensor in "
                        "extract_embeddings()."
                    )
            elif isinstance(batch, (list, tuple)) and len(batch) >= 1:
                first = batch[0]
                if isinstance(first, (list, tuple)):
                    view_embs = [
                        self.backbone(v.to(self.device, non_blocking=True))
                        for v in first
                    ]
                    emb = torch.stack(view_embs, dim=0).mean(dim=0)
                elif isinstance(first, torch.Tensor) and first.ndim == 4:
                    emb = self.backbone(first.to(self.device, non_blocking=True))
                else:
                    raise SSLModelError(
                        "Unsupported batch structure in extract_embeddings()."
                    )
            elif isinstance(batch, torch.Tensor) and batch.ndim == 4:
                emb = self.backbone(batch.to(self.device, non_blocking=True))
            else:
                raise SSLModelError(
                    "Unsupported batch type in extract_embeddings()."
                )
            features.append(emb.detach().cpu())

        if not features:
            return torch.empty((0, self.embedding_dim), dtype=torch.float32)
        return torch.cat(features, dim=0)


def create_ssl_model(
    model_name: str,
    ssl_method: str = DEFAULT_SSL_METHOD,
    **kwargs: Any,
) -> SelfSupervisedVisionModel:
    """Factory helper constructing a :class:`SelfSupervisedVisionModel`."""
    return SelfSupervisedVisionModel(
        model_name=model_name,
        ssl_method=ssl_method,
        **kwargs,
    )
