"""Self-supervised learning (SSL) image augmentation pipelines.

Provides two-view augmentations for contrastive/siamese objectives (SimCLR,
BYOL) and multi-crop augmentations for teacher-student self-distillation
(DINO).
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from torchvision.transforms import v2

from src.config.defaults import (
    DEFAULT_RESIZE,
    GRAYSCALE_MEAN,
    GRAYSCALE_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

__all__ = [
    "MultiCropSSLTransform",
    "TwoViewSSLTransform",
    "create_ssl_transform",
]


def _normalize_stats(grayscale: bool) -> tuple[list[float], list[float]]:
    """Return channel normalization statistics matching ``grayscale`` mode."""
    if grayscale:
        return GRAYSCALE_MEAN, GRAYSCALE_STD
    return IMAGENET_MEAN, IMAGENET_STD


def _build_ssl_view_pipeline(
    size: tuple[int, int],
    *,
    crop_scale: tuple[float, float],
    grayscale: bool = False,
    color_jitter_strength: float = 0.8,
    blur_p: float = 0.5,
) -> v2.Compose:
    """Build a single stochastic SSL view transform pipeline."""
    mean, std = _normalize_stats(grayscale)
    ops: list[Any] = [
        v2.RandomResizedCrop(
            size=size,
            scale=crop_scale,
            interpolation=v2.InterpolationMode.BICUBIC,
            antialias=True,
        ),
        v2.RandomHorizontalFlip(p=0.5),
    ]
    if grayscale:
        ops.append(v2.Grayscale(num_output_channels=3))
        if color_jitter_strength > 0:
            ops.append(
                v2.RandomApply(
                    [
                        v2.ColorJitter(
                            brightness=0.4 * color_jitter_strength,
                            contrast=0.4 * color_jitter_strength,
                            saturation=0.0,
                            hue=0.0,
                        )
                    ],
                    p=0.8,
                )
            )
    else:
        if color_jitter_strength > 0:
            ops.append(
                v2.RandomApply(
                    [
                        v2.ColorJitter(
                            brightness=0.4 * color_jitter_strength,
                            contrast=0.4 * color_jitter_strength,
                            saturation=0.4 * color_jitter_strength,
                            hue=0.1 * color_jitter_strength,
                        )
                    ],
                    p=0.8,
                )
            )
        ops.append(v2.RandomGrayscale(p=0.2))

    if blur_p > 0:
        ops.append(
            v2.RandomApply(
                [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))],
                p=blur_p,
            )
        )

    ops.extend(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )
    return v2.Compose(ops)


class TwoViewSSLTransform:
    """Generates two differently augmented views of the same PIL image."""

    def __init__(
        self,
        image_size: tuple[int, int] = DEFAULT_RESIZE,
        *,
        crop_scale: tuple[float, float] = (0.2, 1.0),
        grayscale: bool = False,
        color_jitter_strength: float = 0.8,
        blur_p: float = 0.5,
    ) -> None:
        """Initialize the two-view SSL transform pipeline.

        Args:
            image_size: Target ``(height, width)`` of each augmented view.
            crop_scale: Area fraction range for ``RandomResizedCrop``.
            grayscale: Convert output views to 3-channel grayscale.
            color_jitter_strength: Multiplier for color jitter intensity.
            blur_p: Probability of applying Gaussian blur to each view.
        """
        self.image_size: tuple[int, int] = (int(image_size[0]), int(image_size[1]))
        self.crop_scale = crop_scale
        self.grayscale = bool(grayscale)
        self.view1_transform = _build_ssl_view_pipeline(
            self.image_size,
            crop_scale=crop_scale,
            grayscale=self.grayscale,
            color_jitter_strength=color_jitter_strength,
            blur_p=blur_p,
        )
        self.view2_transform = _build_ssl_view_pipeline(
            self.image_size,
            crop_scale=crop_scale,
            grayscale=self.grayscale,
            color_jitter_strength=color_jitter_strength,
            blur_p=0.1 if blur_p > 0 else 0.0,
        )

    def __call__(self, image: Image.Image) -> list[torch.Tensor]:
        """Return ``[view1, view2]`` tensors for the input PIL image."""
        return [
            self.view1_transform(image),
            self.view2_transform(image),
        ]


class MultiCropSSLTransform:
    """Generates 2 global crops and ``n_local_crops`` local crops (DINO)."""

    def __init__(
        self,
        global_size: tuple[int, int] = DEFAULT_RESIZE,
        local_size: int | tuple[int, int] = 96,
        *,
        n_local_crops: int = 4,
        global_crop_scale: tuple[float, float] = (0.4, 1.0),
        local_crop_scale: tuple[float, float] = (0.05, 0.4),
        grayscale: bool = False,
        color_jitter_strength: float = 0.8,
        blur_p: float = 0.5,
    ) -> None:
        """Initialize multi-crop SSL augmentations.

        Args:
            global_size: Target ``(height, width)`` for the 2 global views.
            local_size: Target size (int or ``(height, width)``) for local views.
            n_local_crops: Number of local crops to generate per image.
            global_crop_scale: Area fraction range for global crops.
            local_crop_scale: Area fraction range for local crops.
            grayscale: Convert output crops to 3-channel grayscale.
            color_jitter_strength: Multiplier for color jitter intensity.
            blur_p: Probability of applying Gaussian blur.

        Raises:
            ValueError: If ``n_local_crops < 1``.
        """
        if n_local_crops < 1:
            raise ValueError("n_local_crops must be >= 1")
        self.global_size: tuple[int, int] = (
            int(global_size[0]),
            int(global_size[1]),
        )
        self.local_size: tuple[int, int] = (
            (local_size, local_size)
            if isinstance(local_size, int)
            else (int(local_size[0]), int(local_size[1]))
        )
        self.n_local_crops = int(n_local_crops)
        self.grayscale = bool(grayscale)
        self.global_transform = _build_ssl_view_pipeline(
            self.global_size,
            crop_scale=global_crop_scale,
            grayscale=self.grayscale,
            color_jitter_strength=color_jitter_strength,
            blur_p=blur_p,
        )
        self.local_transform = _build_ssl_view_pipeline(
            self.local_size,
            crop_scale=local_crop_scale,
            grayscale=self.grayscale,
            color_jitter_strength=color_jitter_strength,
            blur_p=blur_p,
        )

    def __call__(self, image: Image.Image) -> list[torch.Tensor]:
        """Return ``[global1, global2, local1, ..., localN]`` tensors."""
        crops: list[torch.Tensor] = [
            self.global_transform(image),
            self.global_transform(image),
        ]
        for _ in range(self.n_local_crops):
            crops.append(self.local_transform(image))
        return crops


def create_ssl_transform(
    method: str,
    image_size: tuple[int, int] = DEFAULT_RESIZE,
    grayscale: bool = False,
    n_local_crops: int = 4,
    local_size: int = 96,
) -> TwoViewSSLTransform | MultiCropSSLTransform:
    """Create the appropriate SSL transform pipeline for a method.

    Args:
        method: One of ``"simclr"``, ``"byol"``, or ``"dino"``.
        image_size: Global image ``(height, width)``.
        grayscale: Whether to produce 3-channel grayscale views.
        n_local_crops: Number of local crops for DINO.
        local_size: Spatial size of local crops for DINO.

    Returns:
        Configured ``TwoViewSSLTransform`` or ``MultiCropSSLTransform``.

    Raises:
        ValueError: If ``method`` is unsupported.
    """
    normalized = method.strip().lower()
    if normalized in ("simclr", "byol"):
        return TwoViewSSLTransform(
            image_size=image_size,
            grayscale=grayscale,
        )
    if normalized == "dino":
        return MultiCropSSLTransform(
            global_size=image_size,
            local_size=local_size,
            n_local_crops=n_local_crops,
            grayscale=grayscale,
        )
    raise ValueError(
        f"Unsupported SSL method '{method}'. Expected 'simclr', 'byol', or 'dino'."
    )
