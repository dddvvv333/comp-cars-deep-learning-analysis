"""Camera-aware vehicle Re-Identification (Re-ID) dataset adapter.

Supports VeRi-776, VehicleID, VERI-Wild, or custom CSVs containing
``vehicle_id``, ``camera_id``, and ``image_path`` columns, exporting
``camera_ids.npy`` for strict cross-camera evaluation.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config.defaults import DEFAULT_SEED
from src.utils.json_utils import safe_json_dump
from src.utils.logging import get_logger

__all__ = [
    "VehicleReIDDataset",
    "create_reid_dataloaders",
    "save_reid_metadata",
]

logger = get_logger(__name__)

_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"vehicle_id", "camera_id", "image_path"}
)
_VALID_SPLITS: frozenset[str] = frozenset({"train", "query", "gallery"})


def _crop_bbox(image: Image.Image, bbox: Any) -> Image.Image:
    """Apply optional ``[x1, y1, x2, y2]`` bbox cropping safely."""
    if bbox is None or (isinstance(bbox, float) and pd.isna(bbox)):
        return image
    if isinstance(bbox, str):
        try:
            bbox = ast.literal_eval(bbox)
        except (ValueError, SyntaxError):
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


def _partition_reid_dataframe(
    df: pd.DataFrame,
    split: str,
    train_id_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Select rows for ``split`` using an explicit column or ID-disjoint split."""
    if "split" in df.columns:
        return df[df["split"].astype(str).str.lower() == split].reset_index(drop=True)

    unique_ids = sorted(df["vehicle_id"].astype(str).unique().tolist())
    if len(unique_ids) < 2:
        raise ValueError(
            "At least 2 unique vehicle_id values are required for Re-ID splitting."
        )
    rng = np.random.default_rng(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)
    n_train = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_id_ratio))))
    train_ids = set(shuffled[:n_train])

    vid_series = df["vehicle_id"].astype(str)
    if split == "train":
        return df[vid_series.isin(train_ids)].reset_index(drop=True)

    unseen_df = df[~vid_series.isin(train_ids)].copy()
    query_indices: list[Any] = []
    gallery_indices: list[Any] = []

    for _vid, group in unseen_df.groupby(unseen_df["vehicle_id"].astype(str)):
        indices = list(group.index)
        if len(indices) == 1:
            query_indices.append(indices[0])
            continue
        # Prefer placing a sample from a camera that leaves other cameras in gallery
        query_idx = indices[0]
        cams = group["camera_id"].astype(str).tolist()
        if len(set(cams)) > 1:
            query_idx = indices[0]
        query_indices.append(query_idx)
        for idx in indices:
            if idx != query_idx:
                gallery_indices.append(idx)

    selected = query_indices if split == "query" else gallery_indices
    return unseen_df.loc[selected].reset_index(drop=True)


class VehicleReIDDataset(Dataset[dict[str, Any]]):
    """Camera-aware dataset yielding vehicle identity and camera metadata."""

    def __init__(
        self,
        *,
        df: pd.DataFrame | None = None,
        csv_path: str | Path | None = None,
        split: str = "train",
        transform: Callable[..., Any] | None = None,
        data_root: str | Path | None = None,
        use_bbox: bool = False,
        train_id_ratio: float = 0.7,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """Initialize the vehicle Re-ID dataset.

        Args:
            df: Source DataFrame with ``vehicle_id``, ``camera_id``, ``image_path``.
            csv_path: Alternative path to a Re-ID CSV file.
            split: One of ``"train"``, ``"query"``, or ``"gallery"``.
            transform: Optional image transform callable.
            data_root: Optional root directory for resolving relative paths.
            use_bbox: Whether to apply optional ``bbox`` column cropping.
            train_id_ratio: Fraction of unique IDs assigned to train split.
            seed: Deterministic seed for ID-disjoint splitting.

        Raises:
            ValueError: If source/split/columns are invalid or split is empty.
        """
        norm_split = split.strip().lower()
        if norm_split not in _VALID_SPLITS:
            raise ValueError(
                f"split must be one of {sorted(_VALID_SPLITS)}, got '{split}'."
            )
        if df is None and csv_path is None:
            raise ValueError("Provide either 'df' or 'csv_path'.")
        source_df = pd.read_csv(csv_path) if df is None and csv_path is not None else df
        assert source_df is not None

        missing = _REQUIRED_COLUMNS - set(source_df.columns)
        if missing:
            raise ValueError(
                f"Re-ID DataFrame missing required columns: {sorted(missing)}"
            )

        self.split = norm_split
        self.transform = transform
        self.data_root = Path(data_root) if data_root is not None else None
        self.use_bbox = bool(use_bbox)

        self.df = _partition_reid_dataframe(
            source_df, split=norm_split, train_id_ratio=train_id_ratio, seed=seed
        )
        if self.df.empty:
            raise ValueError(f"Re-ID split '{norm_split}' is empty.")

        self.class_names: list[str] = sorted(
            self.df["vehicle_id"].astype(str).unique().tolist()
        )
        self.vid_to_label: dict[str, int] = {
            vid: idx for idx, vid in enumerate(self.class_names)
        }
        cam_names = sorted(self.df["camera_id"].astype(str).unique().tolist())
        self.cam_to_id: dict[str, int] = {cam: idx for idx, cam in enumerate(cam_names)}
        self.has_bbox = "bbox" in self.df.columns
        logger.info(
            "VehicleReIDDataset(split=%s): %d samples, %d IDs, %d cameras",
            self.split,
            len(self.df),
            len(self.class_names),
            len(self.cam_to_id),
        )

    def _resolve_image_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute() and self.data_root is not None:
            return self.data_root / path
        return path

    def __len__(self) -> int:
        """Return total number of samples in this split."""
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load one sample with ``images``, ``labels``, and ``camera_id``."""
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(str(row["image_path"]))
        vid = str(row["vehicle_id"])
        cam = str(row["camera_id"])
        bbox = row["bbox"] if self.has_bbox else None

        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.use_bbox and bbox is not None:
            rgb = _crop_bbox(rgb, bbox)

        out_img: Any = self.transform(rgb) if self.transform is not None else rgb
        return {
            "images": out_img,
            "labels": self.vid_to_label[vid],
            "camera_id": self.cam_to_id[cam],
            "vehicle_id": vid,
            "image_path": str(img_path),
        }

    def get_split_metadata(self) -> dict[str, Any]:
        """Return numpy arrays and sample descriptors for evaluation export."""
        labels = np.array(
            [self.vid_to_label[str(v)] for v in self.df["vehicle_id"]], dtype=np.int64
        )
        camera_ids = np.array(
            [self.cam_to_id[str(c)] for c in self.df["camera_id"]], dtype=np.int64
        )
        vehicle_ids = [str(v) for v in self.df["vehicle_id"]]
        samples: list[dict[str, Any]] = []
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            samples.append(
                {
                    "image_path": str(self._resolve_image_path(str(row["image_path"]))),
                    "vehicle_id": vehicle_ids[idx],
                    "camera_id": int(camera_ids[idx]),
                    "label": int(labels[idx]),
                }
            )
        return {
            "split": self.split,
            "labels": labels,
            "camera_ids": camera_ids,
            "vehicle_ids": vehicle_ids,
            "class_names": list(self.class_names),
            "samples": samples,
        }


def save_reid_metadata(
    dataset: VehicleReIDDataset,
    output_dir: str | Path,
    *,
    prefix: str = "",
) -> dict[str, Path]:
    """Persist Re-ID labels, ``camera_ids.npy``, and split metadata JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dataset.get_split_metadata()

    labels_path = out / f"{prefix}labels.npy"
    cams_path = out / f"{prefix}camera_ids.npy"
    meta_path = out / f"{prefix}split_metadata.json"

    np.save(labels_path, meta["labels"])
    np.save(cams_path, meta["camera_ids"])
    safe_json_dump(
        {
            "split": meta["split"],
            "class_names": meta["class_names"],
            "vehicle_ids": meta["vehicle_ids"],
            "samples": meta["samples"],
        },
        meta_path,
    )
    return {
        "labels": labels_path,
        "camera_ids": cams_path,
        "split_metadata": meta_path,
    }


def create_reid_dataloaders(
    *,
    df: pd.DataFrame | None = None,
    csv_path: str | Path | None = None,
    train_transform: Callable[..., Any] | None = None,
    eval_transform: Callable[..., Any] | None = None,
    data_root: str | Path | None = None,
    use_bbox: bool = False,
    train_id_ratio: float = 0.7,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Create ID-disjoint ``train``, ``query``, and ``gallery`` DataLoaders."""
    train_ds = VehicleReIDDataset(
        df=df,
        csv_path=csv_path,
        split="train",
        transform=train_transform,
        data_root=data_root,
        use_bbox=use_bbox,
        train_id_ratio=train_id_ratio,
        seed=seed,
    )
    query_ds = VehicleReIDDataset(
        df=df,
        csv_path=csv_path,
        split="query",
        transform=eval_transform,
        data_root=data_root,
        use_bbox=use_bbox,
        train_id_ratio=train_id_ratio,
        seed=seed,
    )
    gallery_ds = VehicleReIDDataset(
        df=df,
        csv_path=csv_path,
        split="gallery",
        transform=eval_transform,
        data_root=data_root,
        use_bbox=use_bbox,
        train_id_ratio=train_id_ratio,
        seed=seed,
    )
    return {
        "train_dataset": train_ds,
        "query_dataset": query_ds,
        "gallery_dataset": gallery_ds,
        "train_loader": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(train_ds) >= batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "query_loader": DataLoader(
            query_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "gallery_loader": DataLoader(
            gallery_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
