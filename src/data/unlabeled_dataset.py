"""Unlabeled vehicle image dataset for self-supervised learning (SSL).

Loads raw vehicle images from a directory tree, explicit path sequence, CSV
file, or DataFrame without requiring any class or text labels.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.utils.logging import get_logger

__all__ = [
    "UnlabeledVehicleDataset",
    "create_unlabeled_dataloader",
]

logger = get_logger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


def _resolve_path(raw_path: str | Path, data_root: Path | None) -> Path:
    """Resolve an image path optionally relative to ``data_root``."""
    path = Path(raw_path)
    if not path.is_absolute() and data_root is not None:
        return data_root / path
    return path


def _crop_with_bbox(image: Image.Image, bbox: Any) -> Image.Image:
    """Crop a PIL image to ``[x1, y1, x2, y2]`` with safe bounds clamping."""
    if bbox is None or (isinstance(bbox, float) and pd.isna(bbox)):
        return image
    if isinstance(bbox, str):
        try:
            bbox = ast.literal_eval(bbox)
        except (ValueError, SyntaxError):
            logger.warning("Could not parse bbox '%s'; using full image", bbox)
            return image
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return image
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (ValueError, TypeError):
        return image

    width, height = image.size
    x1_c = max(0, min(int(x1), width - 1))
    y1_c = max(0, min(int(y1), height - 1))
    x2_c = max(x1_c + 1, min(int(x2), width))
    y2_c = max(y1_c + 1, min(int(y2), height))
    return image.crop((x1_c, y1_c, x2_c, y2_c))


class UnlabeledVehicleDataset(Dataset[list[torch.Tensor]]):
    """Dataset yielding augmented views of unlabeled vehicle images."""

    def __init__(
        self,
        *,
        image_dir: str | Path | None = None,
        image_paths: Sequence[str | Path] | None = None,
        csv_path: str | Path | None = None,
        df: pd.DataFrame | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        data_root: str | Path | None = None,
        use_bbox: bool = False,
    ) -> None:
        """Initialize the unlabeled vehicle dataset.

        At least one image source (``image_dir``, ``image_paths``, ``csv_path``,
        or ``df``) must be provided.

        Args:
            image_dir: Directory scanned recursively for image files.
            image_paths: Explicit sequence of image file paths.
            csv_path: Path to CSV containing an ``image_path`` column.
            df: DataFrame containing an ``image_path`` column.
            transform: Callable applied to each loaded RGB PIL image.
            data_root: Optional root prefix for relative paths.
            use_bbox: Whether to apply optional ``bbox`` crops from CSV/DF.

        Raises:
            ValueError: If no source is provided or no images are discovered.
        """
        if all(src is None for src in (image_dir, image_paths, csv_path, df)):
            raise ValueError(
                "Provide at least one of 'image_dir', 'image_paths', "
                "'csv_path', or 'df'."
            )

        root = Path(data_root) if data_root is not None else None
        paths: list[Path] = []
        bboxes: list[Any] = []

        if image_dir is not None:
            base = Path(image_dir)
            if not base.exists():
                raise ValueError(f"image_dir does not exist: {base}")
            discovered = sorted(
                p
                for p in base.rglob("*")
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            )
            paths.extend(discovered)
            bboxes.extend([None] * len(discovered))

        if image_paths is not None:
            for p in image_paths:
                paths.append(_resolve_path(p, root))
                bboxes.append(None)

        source_df: pd.DataFrame | None = None
        if csv_path is not None:
            source_df = pd.read_csv(csv_path)
        elif df is not None:
            source_df = df

        if source_df is not None:
            if "image_path" not in source_df.columns:
                raise ValueError("DataFrame/CSV must contain an 'image_path' column.")
            has_bbox = "bbox" in source_df.columns
            for row_idx in range(len(source_df)):
                raw_img = source_df["image_path"].iloc[row_idx]
                paths.append(_resolve_path(str(raw_img), root))
                bboxes.append(
                    source_df["bbox"].iloc[row_idx] if has_bbox else None
                )

        if not paths:
            raise ValueError("No unlabeled images found in the provided source(s).")

        self.image_paths: list[Path] = paths
        self.bboxes: list[Any] = bboxes
        self.transform = transform
        self.use_bbox = bool(use_bbox)
        logger.info("Initialized UnlabeledVehicleDataset with %d images", len(paths))

    def __len__(self) -> int:
        """Return total number of unlabeled images."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Any:
        """Load an image, optionally crop bbox, and apply ``transform``."""
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.use_bbox and self.bboxes[idx] is not None:
            rgb = _crop_with_bbox(rgb, self.bboxes[idx])
        if self.transform is not None:
            return self.transform(rgb)
        return rgb


def create_unlabeled_dataloader(
    *,
    image_dir: str | Path | None = None,
    image_paths: Sequence[str | Path] | None = None,
    csv_path: str | Path | None = None,
    df: pd.DataFrame | None = None,
    transform: Callable[[Image.Image], Any] | None = None,
    data_root: str | Path | None = None,
    use_bbox: bool = False,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader[Any]:
    """Create a shuffled ``DataLoader`` over an ``UnlabeledVehicleDataset``."""
    dataset = UnlabeledVehicleDataset(
        image_dir=image_dir,
        image_paths=image_paths,
        csv_path=csv_path,
        df=df,
        transform=transform,
        data_root=data_root,
        use_bbox=use_bbox,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(dataset) >= batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
