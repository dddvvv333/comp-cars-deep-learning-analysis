"""Image-transformation configuration for the CompCars project.

Provides a dataclass to configure and build torchvision transformation
pipelines with optional augmentation and bounding-box cropping support.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

import torch
from torchvision.transforms import v2

from src.config.defaults import (
    DEFAULT_AUGMENT,
    DEFAULT_AUGMENTATION_PROFILE,
    DEFAULT_COLOR_JITTER_BRIGHTNESS,
    DEFAULT_COLOR_JITTER_CONTRAST,
    DEFAULT_COLOR_JITTER_HUE,
    DEFAULT_COLOR_JITTER_SATURATION,
    DEFAULT_GRAYSCALE,
    DEFAULT_NORMALIZE,
    DEFAULT_RANDOM_ERASING_P,
    DEFAULT_RESIZE,
    DEFAULT_ROTATION_DEGREES,
    DEFAULT_USE_BBOX,
    GRAYSCALE_MEAN,
    GRAYSCALE_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.utils.logging import get_logger

__all__ = [
    "AUGMENTATION_PROFILES",
    "TransformConfig",
    "create_standard_transform",
]

AUGMENTATION_PROFILES: frozenset[str] = frozenset(
    {"standard", "detail_invariant", "reid_preserving"}
)

logger = get_logger(__name__)


@dataclass
class TransformConfig:
    """Configuration dataclass that builds and applies a torchvision transform pipeline.

    Attributes:
        grayscale: Convert the image to grayscale while keeping 3 output channels
            for compatibility with pretrained PyTorch models.
        resize: Target ``(height, width)`` size. No resizing when ``None``.
        normalize: Apply normalization using ImageNet or grayscale statistics.
        use_bbox: Enable bounding-box cropping when ``bbox`` is provided.
        augment: Apply training augmentations.
    """

    grayscale: bool = DEFAULT_GRAYSCALE
    resize: tuple[int, int] | None = DEFAULT_RESIZE
    normalize: bool = DEFAULT_NORMALIZE
    use_bbox: bool = DEFAULT_USE_BBOX
    augment: bool = DEFAULT_AUGMENT
    augmentation_profile: str = DEFAULT_AUGMENTATION_PROFILE
    _cached_transform: v2.Compose | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cached_key: tuple[Any, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate parameters immediately after construction."""
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """Validate configuration parameter types.

        Raises:
            ValueError: If any parameter has an unexpected type.
        """
        if self.grayscale is not None and not isinstance(self.grayscale, bool):
            raise ValueError("grayscale must be a boolean")

        if self.resize is not None and not isinstance(self.resize, (tuple, list)):
            raise ValueError("resize must be a tuple or list of two integers")

        if self.normalize is not None and not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean")

        if self.use_bbox is not None and not isinstance(self.use_bbox, bool):
            raise ValueError("use_bbox must be a boolean")

        if self.augment is not None and not isinstance(self.augment, bool):
            raise ValueError("augment must be a boolean")

        if self.augmentation_profile not in AUGMENTATION_PROFILES:
            raise ValueError(
                f"Unsupported augmentation_profile '{self.augmentation_profile}'. "
                f"Expected one of {sorted(AUGMENTATION_PROFILES)}."
            )

    def _get_transforms(self) -> v2.Compose:
        """Build (or return cached) composed transform pipeline.

        Returns:
            Composed torchvision v2 transform pipeline.
        """
        key: tuple[Any, ...] = (
            self.grayscale,
            tuple(self.resize) if self.resize is not None else None,
            self.normalize,
            self.augment,
            self.augmentation_profile,
        )
        if self._cached_transform is not None and self._cached_key == key:
            return self._cached_transform

        transform_list: list[Any] = []

        if self.grayscale:
            transform_list.append(v2.Grayscale(num_output_channels=3))

        if self.resize is not None:
            transform_list.append(v2.Resize(self.resize))

        if self.augment:
            if self.augmentation_profile == "detail_invariant":
                transform_list.append(v2.RandomHorizontalFlip(p=0.5))
                transform_list.append(
                    v2.RandomApply(
                        [
                            v2.RandomPerspective(
                                distortion_scale=0.15,
                                p=1.0,
                            )
                        ],
                        p=0.3,
                    )
                )
                transform_list.append(
                    v2.RandomApply(
                        [
                            v2.RandomAffine(
                                degrees=8,
                                translate=(0.06, 0.06),
                                scale=(0.9, 1.1),
                                interpolation=v2.InterpolationMode.BILINEAR,
                            )
                        ],
                        p=0.5,
                    )
                )
                transform_list.append(
                    v2.RandomApply(
                        [
                            v2.ColorJitter(
                                brightness=0.35,
                                contrast=0.35,
                                saturation=0.35,
                                hue=0.1,
                            )
                        ],
                        p=0.7,
                    )
                )
                if not self.grayscale:
                    transform_list.append(v2.RandomGrayscale(p=0.15))
                transform_list.append(
                    v2.RandomApply(
                        [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
                        p=0.4,
                    )
                )
            elif self.augmentation_profile == "reid_preserving":
                transform_list.extend(
                    [
                        v2.RandomHorizontalFlip(p=0.5),
                        v2.RandomApply(
                            [
                                v2.ColorJitter(
                                    brightness=0.1,
                                    contrast=0.1,
                                    saturation=0.0,
                                    hue=0.0,
                                )
                            ],
                            p=0.4,
                        ),
                    ]
                )
            else:
                transform_list.extend(
                    [
                        v2.RandomHorizontalFlip(p=0.3),
                        v2.RandomApply(
                            [
                                v2.RandomRotation(
                                    degrees=DEFAULT_ROTATION_DEGREES,
                                    interpolation=v2.InterpolationMode.BILINEAR,
                                )
                            ],
                            p=0.3,
                        ),
                        v2.RandomApply(
                            [
                                v2.RandomAffine(
                                    degrees=0,
                                    translate=(0.03, 0.03),
                                    scale=(0.97, 1.03),
                                    shear=None,
                                    interpolation=v2.InterpolationMode.BILINEAR,
                                )
                            ],
                            p=0.3,
                        ),
                        v2.RandomApply(
                            [
                                v2.ColorJitter(
                                    brightness=DEFAULT_COLOR_JITTER_BRIGHTNESS,
                                    contrast=DEFAULT_COLOR_JITTER_CONTRAST,
                                    saturation=DEFAULT_COLOR_JITTER_SATURATION,
                                    hue=DEFAULT_COLOR_JITTER_HUE,
                                )
                            ],
                            p=0.5,
                        ),
                        v2.RandomApply(
                            [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))],
                            p=0.3,
                        ),
                    ]
                )

        transform_list.extend([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

        if self.augment:
            if self.augmentation_profile == "detail_invariant":
                transform_list.extend(
                    [
                        v2.RandomErasing(
                            p=0.5,
                            scale=(0.02, 0.15),
                            ratio=(0.5, 2.0),
                            value="random",
                        ),
                        v2.RandomErasing(
                            p=0.3,
                            scale=(0.02, 0.10),
                            ratio=(0.5, 2.0),
                            value=0,
                        ),
                    ]
                )
            elif self.augmentation_profile == "reid_preserving":
                transform_list.append(
                    v2.RandomErasing(
                        p=0.15,
                        scale=(0.02, 0.06),
                        ratio=(0.5, 2.0),
                        value="random",
                    )
                )
            else:
                transform_list.append(
                    v2.RandomErasing(
                        p=DEFAULT_RANDOM_ERASING_P,
                        scale=(0.02, 0.08),
                        ratio=(0.5, 2.0),
                        value="random",
                    )
                )

        if self.normalize:
            if self.grayscale:
                transform_list.append(
                    v2.Normalize(mean=GRAYSCALE_MEAN, std=GRAYSCALE_STD)
                )
            else:
                transform_list.append(
                    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
                )

        composed = v2.Compose(transform_list)
        self._cached_transform = composed
        self._cached_key = key
        return composed

    def _apply_bbox_crop(
        self,
        image: Any,
        bbox: list[Any] | tuple[Any, ...] | str,
    ) -> Any:
        """Crop an image using a bounding box.

        Args:
            image: PIL image to crop.
            bbox: Bounding box ``[x_min, y_min, x_max, y_max]`` as a sequence
                or string representation of one.

        Returns:
            Cropped PIL image when valid; the original image otherwise.
        """
        try:
            if image is None:
                logger.warning("Image is None - skipping bbox crop")
                return image

            if isinstance(bbox, str):
                try:
                    bbox = ast.literal_eval(bbox)
                except (ValueError, SyntaxError) as exc:
                    logger.warning(
                        f"Could not parse bbox string '{bbox}': {exc} "
                        "- using full image"
                    )
                    return image

            if not isinstance(bbox, (list, tuple)):
                logger.warning(
                    f"bbox must be a list or tuple, got {type(bbox)} - using full image"
                )
                return image

            if len(bbox) != 4:
                logger.warning(
                    f"bbox must have 4 coordinates, got {len(bbox)} in {bbox} "
                    "- using full image"
                )
                return image

            try:
                x_min, y_min, x_max, y_max = (float(v) for v in bbox)
            except (ValueError, TypeError) as exc:
                logger.warning(
                    f"Could not convert bbox coordinates {bbox}: {exc} "
                    "- using full image"
                )
                return image

            try:
                img_width, img_height = image.size
            except AttributeError:
                logger.warning(
                    f"Image has no 'size' attribute (type: {type(image)}) "
                    "- using full image"
                )
                return image

            x_min = max(0, min(x_min, img_width - 1))
            y_min = max(0, min(y_min, img_height - 1))
            x_max = max(x_min + 1, min(x_max, img_width))
            y_max = max(y_min + 1, min(y_max, img_height))

            if x_min >= x_max or y_min >= y_max:
                logger.warning(
                    f"Invalid bbox after clamping - original={bbox}, "
                    f"adjusted=[{x_min}, {y_min}, {x_max}, {y_max}] - using full image"
                )
                return image

            return image.crop((int(x_min), int(y_min), int(x_max), int(y_max)))

        except Exception as exc:
            logger.warning(
                f"Unexpected error during bbox crop (bbox={bbox}): "
                f"{type(exc).__name__}: {exc} - using full image"
            )
            return image

    def __call__(
        self,
        image: Any,
        bbox: list[Any] | tuple[Any, ...] | str | None = None,
    ) -> Any:
        """Apply the configured transform pipeline to an image.

        Args:
            image: Input image (PIL Image, tensor, etc.).
            bbox: Optional bounding box ``[x_min, y_min, x_max, y_max]`` for
                cropping.

        Returns:
            Transformed image tensor.

        Raises:
            RuntimeError: If an error prevents the image from being processed.
        """
        try:
            if self.use_bbox and bbox is not None:
                image = self._apply_bbox_crop(image, bbox)

            transform = self._get_transforms()
            result = transform(image)
            if not isinstance(result, torch.Tensor):
                raise TypeError(
                    f"Unsupported image type for transform: {type(image).__name__}"
                )
            return result

        except Exception as exc:
            error_msg = (
                f"Critical error while applying transforms: "
                f"{type(exc).__name__}: {exc}. "
                f"Config: grayscale={self.grayscale}, resize={self.resize}, "
                f"normalize={self.normalize}, use_bbox={self.use_bbox}, "
                f"augment={self.augment}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg) from exc

    def __repr__(self) -> str:
        """Return an unambiguous string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return (
            f"{self.__class__.__name__}("
            f"grayscale={self.grayscale}, "
            f"resize={self.resize}, "
            f"normalize={self.normalize}, "
            f"use_bbox={self.use_bbox}, "
            f"augment={self.augment})"
        )


def create_standard_transform(
    size: tuple[int, int] = DEFAULT_RESIZE,
    grayscale: bool = DEFAULT_GRAYSCALE,
    use_bbox: bool = DEFAULT_USE_BBOX,
    augment: bool = DEFAULT_AUGMENT,
    augmentation_profile: str = DEFAULT_AUGMENTATION_PROFILE,
) -> TransformConfig:
    """Create a standard ``TransformConfig`` with sensible defaults.

    Args:
        size: Target ``(height, width)`` for resizing.
        grayscale: Whether to convert images to grayscale.
        use_bbox: Whether to enable bounding-box cropping.
        augment: Whether to apply training augmentation.
        augmentation_profile: Augmentation regime (``'standard'``,
            ``'detail_invariant'``, or ``'reid_preserving'``).

    Returns:
        Configured ``TransformConfig`` instance.
    """
    return TransformConfig(
        grayscale=grayscale,
        resize=size,
        normalize=True,
        use_bbox=use_bbox,
        augment=augment,
        augmentation_profile=augmentation_profile,
    )
