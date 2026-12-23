"""Offline unit tests for ``src.config``."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from src.config import TransformConfig, create_standard_transform
from src.defaults import (
    DEFAULT_AUGMENT,
    DEFAULT_GRAYSCALE,
    DEFAULT_NORMALIZE,
    DEFAULT_RESIZE,
    DEFAULT_USE_BBOX,
)


class TestTransformConfigDefaults:
    """Verify that ``TransformConfig()`` mirrors ``src.defaults``."""

    @pytest.mark.unit
    def test_defaults_match_module_constants(self) -> None:
        """All default fields match values in ``src.defaults``."""
        cfg = TransformConfig()
        assert cfg.grayscale == DEFAULT_GRAYSCALE
        assert cfg.resize == DEFAULT_RESIZE
        assert cfg.normalize == DEFAULT_NORMALIZE
        assert cfg.use_bbox == DEFAULT_USE_BBOX
        assert cfg.augment == DEFAULT_AUGMENT


class TestTransformConfigValidation:
    """Verify parameter validation raises ``ValueError`` for invalid types."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"grayscale": "yes"}, "grayscale"),
            ({"resize": 224}, "resize"),
            ({"normalize": 1}, "normalize"),
            ({"use_bbox": "true"}, "use_bbox"),
            ({"augment": 0}, "augment"),
        ],
    )
    def test_invalid_parameter_types_raise(
        self,
        kwargs: dict[str, object],
        match: str,
    ) -> None:
        """Passing invalid types raises ``ValueError``."""
        with pytest.raises(ValueError, match=match):
            TransformConfig(**kwargs)


class TestTransformConfigCall:
    """Verify transform execution on synthetic images."""

    @pytest.mark.unit
    def test_default_pipeline_returns_float_tensor(
        self,
        sample_image: Image.Image,
    ) -> None:
        """Default pipeline returns a 3-channel floating-point tensor."""
        result = TransformConfig()(sample_image)
        h, w = DEFAULT_RESIZE
        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, h, w)
        assert result.is_floating_point()

    @pytest.mark.unit
    def test_rgb_normalize_and_no_resize(self, sample_image: Image.Image) -> None:
        """RGB normalization without resizing preserves spatial dimensions."""
        config = TransformConfig(
            grayscale=False,
            resize=None,
            normalize=True,
            augment=False,
        )
        result = config(sample_image)
        w, h = sample_image.size
        assert result.shape == (3, h, w)

    @pytest.mark.unit
    def test_augment_produces_expected_shape(self, sample_image: Image.Image) -> None:
        """Augmentation transforms preserve configured output dimensions."""
        config = TransformConfig(resize=(32, 32), augment=True)
        result = config(sample_image)
        assert result.shape == (3, 32, 32)

    @pytest.mark.unit
    def test_transform_pipeline_caching_and_invalidation(self) -> None:
        """Compiled transform is cached and rebuilt only when config changes."""
        config = TransformConfig(resize=(32, 32), augment=False)
        first = config._get_transforms()
        second = config._get_transforms()
        assert first is second

        config.resize = (64, 64)
        rebuilt = config._get_transforms()
        assert rebuilt is not first

    @pytest.mark.unit
    def test_critical_transform_error_raises_runtime_error(self) -> None:
        """Unprocessable inputs raise ``RuntimeError``."""
        config = TransformConfig(use_bbox=False)
        with pytest.raises(RuntimeError, match="Critical error"):
            config(object())


class TestTransformConfigBbox:
    """Verify bounding-box cropping and fallback handling."""

    @pytest.mark.unit
    def test_valid_bbox_crops_image(self, sample_image: Image.Image) -> None:
        """A valid bbox changes pixel contents relative to the uncropped image."""
        config_no_bbox = TransformConfig(
            use_bbox=False, resize=(32, 32), normalize=False, augment=False
        )
        config_bbox = TransformConfig(
            use_bbox=True, resize=(32, 32), normalize=False, augment=False
        )
        uncropped = config_no_bbox(sample_image)
        cropped = config_bbox(sample_image, bbox=[0, 0, 32, 32])
        assert uncropped.shape == cropped.shape
        assert not torch.allclose(uncropped, cropped)

    @pytest.mark.unit
    def test_bbox_string_format_accepted(self, sample_image: Image.Image) -> None:
        """String-encoded bbox lists are parsed and applied."""
        config = TransformConfig(use_bbox=True, resize=(32, 32), normalize=False)
        result = config(sample_image, bbox="[0, 0, 48, 48]")
        assert isinstance(result, torch.Tensor)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "bbox",
        [
            "not_a_valid_bbox",
            "123",
            [1, 2, 3],
            ["a", "b", "c", "d"],
        ],
    )
    def test_invalid_bbox_falls_back_to_full_image(
        self,
        sample_image: Image.Image,
        bbox: object,
    ) -> None:
        """Malformed bounding boxes fall back to the original image."""
        config = TransformConfig(use_bbox=True, resize=(32, 32), normalize=False)
        cropped = config._apply_bbox_crop(sample_image, bbox)
        assert cropped is sample_image

    @pytest.mark.unit
    def test_apply_bbox_none_image_and_missing_size(self) -> None:
        """None images and objects without ``.size`` return unchanged."""
        config = TransformConfig()
        assert config._apply_bbox_crop(None, [0, 0, 10, 10]) is None
        sentinel = object()
        assert config._apply_bbox_crop(sentinel, [0, 0, 10, 10]) is sentinel

    @pytest.mark.unit
    def test_apply_bbox_exception_fallback(self) -> None:
        """Unexpected crop exceptions return the original image."""

        class BrokenImage:
            size = (10, 10)

            def crop(self, box: tuple[int, int, int, int]) -> None:
                raise OSError("crop failure")

        img = BrokenImage()
        assert TransformConfig()._apply_bbox_crop(img, [0, 0, 5, 5]) is img

    @pytest.mark.unit
    def test_bbox_ignored_when_use_bbox_false(
        self,
        sample_image: Image.Image,
    ) -> None:
        """Passing a bbox when ``use_bbox=False`` leaves output unchanged."""
        config = TransformConfig(
            use_bbox=False, resize=(32, 32), normalize=False, augment=False
        )
        assert torch.allclose(
            config(sample_image),
            config(sample_image, bbox=[0, 0, 16, 16]),
        )


class TestTransformConfigReprAndFactory:
    """Verify ``__repr__`` and ``create_standard_transform``."""

    @pytest.mark.unit
    def test_repr_contains_fields(self) -> None:
        """``repr`` includes class name and key configuration values."""
        text = repr(TransformConfig(grayscale=True, resize=(64, 64)))
        assert "TransformConfig" in text
        assert "grayscale=True" in text
        assert "resize=(64, 64)" in text

    @pytest.mark.unit
    def test_create_standard_transform_forwards_arguments(
        self,
        sample_image: Image.Image,
    ) -> None:
        """Factory forwards arguments and always enables normalization."""
        cfg = create_standard_transform(
            size=(32, 32), grayscale=False, use_bbox=False, augment=True
        )
        assert isinstance(cfg, TransformConfig)
        assert cfg.resize == (32, 32)
        assert cfg.grayscale is False
        assert cfg.use_bbox is False
        assert cfg.augment is True
        assert cfg.normalize is True
        assert cfg(sample_image).shape == (3, 32, 32)
