"""Shared pytest fixtures for offline testing of the CompCars codebase."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.io
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")


class DummyVisionBackbone(nn.Module):
    """Lightweight backbone mimicking torchvision model interfaces."""

    def __init__(self, feature_dim: int = 8, head_attr: str = "fc") -> None:
        """Initialize the dummy backbone.

        Args:
            feature_dim: Output embedding dimensionality.
            head_attr: Attribute name exposing the classification head.
        """
        super().__init__()
        self.conv = nn.Conv2d(3, feature_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        setattr(self, head_attr, nn.Linear(feature_dim, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute pooled features from input images.

        Args:
            x: Input image tensor ``[B, 3, H, W]``.

        Returns:
            Feature tensor ``[B, feature_dim]``.
        """
        return self.flatten(self.pool(self.conv(x)))


class DummyEncoderLayer(nn.Module):
    """Minimal transformer-style layer for testing freeze/unfreeze helpers."""

    def __init__(self, dim: int = 8) -> None:
        """Initialize the encoder layer.

        Args:
            dim: Feature dimensionality.
        """
        super().__init__()
        self.linear = nn.Linear(dim, dim)


class DummyEncoder(nn.Module):
    """Container holding a list of dummy encoder layers."""

    def __init__(self, num_layers: int = 2, dim: int = 8) -> None:
        """Initialize the encoder container.

        Args:
            num_layers: Number of dummy layers.
            dim: Feature dimensionality.
        """
        super().__init__()
        self.layers = nn.ModuleList([DummyEncoderLayer(dim) for _ in range(num_layers)])


class DummyTextModel(nn.Module):
    """Lightweight substitute for CLIP's text encoder."""

    def __init__(self, dim: int = 8) -> None:
        """Initialize the dummy text model.

        Args:
            dim: Feature dimensionality.
        """
        super().__init__()
        self.encoder = DummyEncoder(num_layers=2, dim=dim)
        self.final_layer_norm = nn.LayerNorm(dim)


class DummyVisionModel(nn.Module):
    """Lightweight substitute for CLIP's vision encoder."""

    def __init__(self, dim: int = 8) -> None:
        """Initialize the dummy vision model.

        Args:
            dim: Feature dimensionality.
        """
        super().__init__()
        self.encoder = DummyEncoder(num_layers=2, dim=dim)
        self.post_layernorm = nn.LayerNorm(dim)


class DummyCLIPBackbone(nn.Module):
    """Minimal substitute for HuggingFace ``CLIPModel``."""

    def __init__(self, dim: int = 8) -> None:
        """Initialize the dummy CLIP backbone.

        Args:
            dim: Shared image-text embedding dimensionality.
        """
        super().__init__()
        self.text_model = DummyTextModel(dim=dim)
        self.vision_model = DummyVisionModel(dim=dim)
        self.text_projection = nn.Linear(dim, dim, bias=False)
        self.visual_projection = nn.Linear(dim, dim, bias=False)
        self.image_conv = nn.Conv2d(3, dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Compute image embeddings.

        Args:
            pixel_values: Input image tensor ``[B, 3, H, W]``.

        Returns:
            Image embedding tensor ``[B, dim]``.
        """
        features = self.pool(self.image_conv(pixel_values)).flatten(1)
        return self.visual_projection(features)

    def get_text_features(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Compute text embeddings.

        Args:
            input_ids: Token ID tensor ``[B, L]``.
            **kwargs: Ignored processor outputs.

        Returns:
            Text embedding tensor ``[B, dim]``.
        """
        base = input_ids.float().mean(dim=1, keepdim=True)
        projected = base.expand(-1, self.text_projection.in_features)
        return self.text_projection(projected)


class DummyBatchEncoding(dict[str, Any]):
    """Dictionary supporting ``.to(device)`` like HuggingFace BatchEncoding."""

    def to(self, device: torch.device) -> DummyBatchEncoding:
        """Move tensor entries to ``device``.

        Args:
            device: Target PyTorch device.

        Returns:
            Self with tensors moved to ``device``.
        """
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                self[key] = value.to(device)
        return self


class DummyCLIPProcessor:
    """Minimal substitute for HuggingFace ``CLIPProcessor``."""

    def __call__(
        self,
        text: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 77,
    ) -> DummyBatchEncoding:
        """Tokenize text descriptions into synthetic integer tensors.

        Args:
            text: Input text descriptions.
            return_tensors: Ignored tensor format specifier.
            padding: Ignored padding flag.
            truncation: Ignored truncation flag.
            max_length: Ignored max token length.

        Returns:
            ``DummyBatchEncoding`` containing ``input_ids``.
        """
        lengths = torch.tensor(
            [[float(len(t)), float(i + 1)] for i, t in enumerate(text)],
            dtype=torch.long,
        )
        return DummyBatchEncoding(input_ids=lengths)


class SyntheticBatchDataset(Dataset[dict[str, Any]]):
    """In-memory PyTorch dataset emitting deterministic synthetic batches."""

    def __init__(
        self,
        num_samples: int = 8,
        num_classes: int = 2,
        num_views: int = 1,
        image_size: int = 16,
    ) -> None:
        """Initialize the synthetic dataset.

        Args:
            num_samples: Total number of samples.
            num_classes: Number of distinct class labels.
            num_views: Number of camera views per sample.
            image_size: Square spatial size of generated images.
        """
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.num_views = num_views
        self.regular_classes = list(range(num_classes))
        self.oneshot_classes: list[int] = []
        self.images = torch.randn(num_samples, num_views, 3, image_size, image_size)
        if num_views == 1:
            self.images = self.images.squeeze(1)
        self.labels = torch.tensor(
            [i % num_classes for i in range(num_samples)], dtype=torch.long
        )
        self.texts = [f"The front view image of a Car {i}." for i in range(num_samples)]

    def get_num_classes_for_training(self) -> int:
        """Return the number of training classes.

        Returns:
            Number of regular classes.
        """
        return self.num_classes

    def get_total_num_classes(self) -> int:
        """Return the total number of classes.

        Returns:
            Total class count.
        """
        return self.num_classes

    def __len__(self) -> int:
        """Return sample count.

        Returns:
            Number of samples.
        """
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a synthetic sample dictionary.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with ``images``, ``labels``, and ``text_description``.
        """
        return {
            "images": self.images[idx],
            "labels": self.labels[idx],
            "text_description": self.texts[idx],
        }


@pytest.fixture(autouse=True)
def _suppress_plt_show(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent matplotlib windows from blocking test execution."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)


@pytest.fixture(scope="session")
def sample_image() -> Image.Image:
    """Create a synthetic 64x64 RGB image with distinct colored quadrants.

    Returns:
        PIL RGB image suitable for crop and transform verification.
    """
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:32, :32] = [255, 0, 0]
    arr[:32, 32:] = [0, 255, 0]
    arr[32:, :32] = [0, 0, 255]
    arr[32:, 32:] = [255, 255, 0]
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def synthetic_compcars_dir(tmp_path: Path) -> Path:
    """Create a minimal valid CompCars directory hierarchy under ``tmp_path``.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        Root path of the synthetic CompCars dataset.
    """
    root = tmp_path / "compcars"
    images_dir = root / "image"
    labels_dir = root / "label"
    misc_dir = root / "misc"
    misc_dir.mkdir(parents=True)

    (misc_dir / "attributes.txt").write_text(
        "model_id maximum_speed displacement door_number seat_number type\n"
        "1 200 2.0 4 5 1\n"
        "2 220 3.0 2 4 0\n",
        encoding="utf-8",
    )

    make_names = np.array([[np.array(["Toyota"])], [np.array([])]], dtype=object)
    model_names = np.array([[np.array(["Corolla"])], [np.array([])]], dtype=object)
    scipy.io.savemat(
        misc_dir / "make_model_name.mat",
        {"make_names": make_names, "model_names": model_names},
    )
    types_arr = np.array([["Sedan"]], dtype=object)
    scipy.io.savemat(misc_dir / "car_type.mat", {"types": types_arr})

    valid_img = images_dir / "1" / "1" / "2020" / "001.jpg"
    valid_img.parent.mkdir(parents=True)
    valid_img.write_bytes(b"fake")
    valid_lbl = labels_dir / "1" / "1" / "2020" / "001.txt"
    valid_lbl.parent.mkdir(parents=True)
    valid_lbl.write_text("1\n0\n10 20 100 120\n", encoding="utf-8")

    filtered_img = images_dir / "1" / "1" / "2020" / "002.jpg"
    filtered_img.write_bytes(b"fake")
    filtered_lbl = labels_dir / "1" / "1" / "2020" / "002.txt"
    filtered_lbl.write_text("3\n0\n0 0 50 50\n", encoding="utf-8")

    no_label_img = images_dir / "1" / "1" / "2020" / "003.jpg"
    no_label_img.write_bytes(b"fake")

    bad_path_img = images_dir / "1" / "004.jpg"
    bad_path_img.parent.mkdir(parents=True, exist_ok=True)
    bad_path_img.write_bytes(b"fake")
    bad_path_lbl = labels_dir / "1" / "004.txt"
    bad_path_lbl.parent.mkdir(parents=True, exist_ok=True)
    bad_path_lbl.write_text("1\n0\n0 0 50 50\n", encoding="utf-8")

    bad_lbl_img = images_dir / "1" / "1" / "2020" / "005.jpg"
    bad_lbl_img.write_bytes(b"fake")
    bad_lbl = labels_dir / "1" / "1" / "2020" / "005.txt"
    bad_lbl.write_text("not_an_int\n0\n0 0 1 1\n", encoding="utf-8")

    return root


@pytest.fixture
def synthetic_dataset_df(tmp_path: Path) -> pd.DataFrame:
    """Create a synthetic CompCars DataFrame with real tiny JPEG files on disk.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        DataFrame with regular and one-shot classes across front and rear views.
    """
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    class_specs = [
        ("Toyota", "Corolla", "2020", "Sedan", 6),
        ("Honda", "Civic", "2021", "Sedan", 6),
        ("Ford", "Mustang", "2022", "", 2),
    ]
    idx = 0
    for make, model, year, car_type, count_per_view in class_specs:
        for view in ("front", "rear"):
            for _ in range(count_per_view):
                path = img_dir / f"car_{idx}.jpg"
                color = ((idx * 37) % 255, (idx * 71) % 255, (idx * 17) % 255)
                Image.new("RGB", (24, 24), color=color).save(path)
                rows.append(
                    {
                        "image_name": f"car_{idx}",
                        "image_path": str(path),
                        "released_year": year,
                        "viewpoint": view,
                        "bbox": "[0, 0, 24, 24]",
                        "make": make,
                        "model": model,
                        "type": car_type,
                    }
                )
                idx += 1

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_dataset_dict() -> dict[str, Any]:
    """Build a lightweight dataset dictionary for model unit tests.

    Returns:
        Dictionary with ``dataset``, ``train_loader``, ``val_loader``,
        and ``test_loader``.
    """
    train_ds = SyntheticBatchDataset(num_samples=8, num_classes=2, num_views=1)
    val_ds = SyntheticBatchDataset(num_samples=8, num_classes=2, num_views=1)
    test_ds = SyntheticBatchDataset(num_samples=4, num_classes=2, num_views=1)
    return {
        "dataset": train_ds,
        "train_loader": DataLoader(train_ds, batch_size=4, shuffle=False),
        "val_loader": DataLoader(val_ds, batch_size=4, shuffle=False),
        "test_loader": DataLoader(test_ds, batch_size=4, shuffle=False),
    }


@pytest.fixture
def dummy_clip_components() -> tuple[DummyCLIPBackbone, DummyCLIPProcessor]:
    """Return lightweight CLIP backbone and processor substitutes.

    Returns:
        Tuple of ``(DummyCLIPBackbone, DummyCLIPProcessor)``.
    """
    return DummyCLIPBackbone(dim=8), DummyCLIPProcessor()
