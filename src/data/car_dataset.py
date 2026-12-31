"""Custom multi-view vehicle dataset with percentage-based train/val/test splits.

Handles long-tail class distributions by separating regular classes from
one-shot classes, builds textual descriptions for multimodal models, and wraps
``pytorch_metric_learning.samplers.MPerClassSampler``.
"""

from __future__ import annotations

import copy
import os
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_metric_learning.samplers import MPerClassSampler
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset, default_collate

from src.config.defaults import (
    CLASS_GRANULARITY_OPTIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLASS_GRANULARITY,
    DEFAULT_DESCRIPTION_INCLUDE,
    DEFAULT_DYNAMIC_TRAIN_PAIRING,
    DEFAULT_EVAL_PROMPT_PRESET,
    DEFAULT_K,
    DEFAULT_MIN_IMAGES,
    DEFAULT_MODEL_TYPE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_ONESHOT,
    DEFAULT_ONESHOT_RATIO,
    DEFAULT_P,
    DEFAULT_PROMPT_DROPOUT_PROB,
    DEFAULT_SEED,
    DEFAULT_SPLIT_STRATEGY,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_PROMPT_PRESET,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_TRANSFORM,
    DEFAULT_VAL_RATIO,
    DEFAULT_VIEWS,
    DESCRIPTION_OPTIONS,
    ERROR_INVALID_DESCRIPTION,
    ERROR_INVALID_MODEL_TYPE,
    MODEL_TYPES,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import (
    make_dataloader_worker_init_fn,
    make_torch_generator,
)

from .prompt_engineering import PromptBuilder, load_origin_map
from .transforms import TransformConfig, create_standard_transform

__all__ = [
    "CarDataset",
    "CarDatasetError",
    "MPerClassSamplerWrapper",
    "create_car_dataset",
    "robust_collate_fn",
]

logger = get_logger(__name__)


class CarDatasetError(Exception):
    """Domain-specific exception for vehicle dataset errors."""


class CarDataset(Dataset[dict[str, Any] | None]):
    """Custom multi-view vehicle dataset with percentage-based train/val/test splits.

    Attributes:
        df: DataFrame holding the dataset records.
        views: List of viewpoints to include.
        num_views: Number of configured views.
        class_granularity: ``'model'`` or ``'model+year'``.
        min_images: Minimum images required per class for regular splits.
        train_ratio: Fraction of data allocated to train.
        val_ratio: Fraction of data allocated to validation.
        test_ratio: Fraction of data allocated to test.
        seed: Random seed for reproducibility.
        transform: Torchvision transform applied to images.
        model_type: Output modality (``'vision'``, ``'textual'``, ``'multimodal'``).
        description_include: Text detail level for training descriptions.
        include_oneshot_in_test: Whether to add one-shot classes to the test set.
        oneshot_ratio: Fraction of one-shot samples included in the test set.
        regular_classes: Classes with enough images for regular splits.
        oneshot_classes: Classes with fewer than ``min_images`` images.
        label_encoder: Label encoder fitted on regular training classes only.
        label_encoder_full: Label encoder fitted on all classes.
        train_samples: Training samples.
        val_samples: Validation samples.
        test_samples: Test samples.
        oneshot_samples: One-shot samples.
        current_split: Active split (``'train'``, ``'val'``, ``'test'``, or ``None``).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        views: list[str] | None = None,
        class_granularity: str = DEFAULT_CLASS_GRANULARITY,
        min_images: int = DEFAULT_MIN_IMAGES,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        val_ratio: float = DEFAULT_VAL_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        seed: int = DEFAULT_SEED,
        transform: Any = DEFAULT_TRANSFORM,
        model_type: str = DEFAULT_MODEL_TYPE,
        description_include: str = DEFAULT_DESCRIPTION_INCLUDE,
        include_oneshot_in_test: bool = DEFAULT_ONESHOT,
        oneshot_ratio: float | None = DEFAULT_ONESHOT_RATIO,
        data_root: str | Path | None = None,
        split_strategy: str = DEFAULT_SPLIT_STRATEGY,
        dynamic_train_pairing: bool = DEFAULT_DYNAMIC_TRAIN_PAIRING,
        train_prompt_preset: str = DEFAULT_TRAIN_PROMPT_PRESET,
        eval_prompt_preset: str = DEFAULT_EVAL_PROMPT_PRESET,
        prompt_dropout_prob: float = DEFAULT_PROMPT_DROPOUT_PROB,
        custom_prompt_template: str | None = None,
        origin_map_path: str | Path | None = None,
    ) -> None:
        """Initialize the vehicle dataset with percentage-based splits.

        Args:
            df: DataFrame with vehicle metadata and image paths.
            views: Viewpoints to include; defaults to ``DEFAULT_VIEWS``.
            class_granularity: ``'model'`` or ``'model+year'``.
            min_images: Minimum images per class for train/val/test splits.
            train_ratio: Fraction allocated to train.
            val_ratio: Fraction allocated to validation.
            test_ratio: Fraction allocated to test.
            seed: Random seed for reproducibility.
            transform: Torchvision transform applied to images.
            model_type: Output modality.
            description_include: Text detail level for training descriptions.
            include_oneshot_in_test: Whether to add one-shot samples to test.
            oneshot_ratio: Fraction of one-shot samples to include in test.
            data_root: Optional root directory used to resolve relative or
                relocated ``image_path`` entries (falls back to
                ``COMPCARS_DATA_ROOT`` env var).
            split_strategy: ``'stratified'`` (per-class, per-view split) or
                ``'global'`` (legacy global shuffle split).
            dynamic_train_pairing: Whether to re-pair 1-to-1 views within each
                class at the start of every training epoch.
            train_prompt_preset: Prompt preset used for training descriptions.
            eval_prompt_preset: Prompt preset used for val/test descriptions.
            prompt_dropout_prob: Optional training attribute dropout probability.
            custom_prompt_template: Optional format string overriding train preset.
            origin_map_path: Optional YAML/JSON make-to-origin override path.

        Raises:
            CarDatasetError: On configuration or data errors.
            ValueError: If any parameter value is invalid.
        """
        self._validate_parameters(
            df,
            views,
            class_granularity,
            min_images,
            train_ratio,
            val_ratio,
            test_ratio,
            model_type,
            description_include,
        )

        self.df = df.copy()
        self.views = list(views) if views is not None else DEFAULT_VIEWS.copy()
        self.num_views = len(self.views)
        self.seed = seed
        self.class_granularity = class_granularity
        self.min_images = min_images
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.transform = transform
        self.model_type = model_type
        self.description_include = description_include
        self.include_oneshot_in_test = include_oneshot_in_test
        self.oneshot_ratio = oneshot_ratio if oneshot_ratio is not None else 1.0
        if split_strategy not in ("stratified", "global"):
            raise ValueError(
                "split_strategy must be 'stratified' or 'global', "
                f"got '{split_strategy}'"
            )
        self.split_strategy = split_strategy
        self.dynamic_train_pairing = bool(dynamic_train_pairing)
        self.train_prompt_preset = train_prompt_preset
        self.eval_prompt_preset = eval_prompt_preset
        self.prompt_dropout_prob = float(prompt_dropout_prob)
        self.prompt_builder = PromptBuilder(
            train_preset=train_prompt_preset,
            eval_preset=eval_prompt_preset,
            description_include=description_include,
            prompt_dropout_prob=prompt_dropout_prob,
            custom_template=custom_prompt_template,
            origin_map=load_origin_map(origin_map_path) if origin_map_path else None,
            seed=seed,
        )
        self._train_view_pools: dict[Any, dict[str, list[str]]] = {}
        self._train_class_order: list[Any] = []
        self._train_epoch: torch.Tensor = torch.tensor(0, dtype=torch.int64)
        self._cached_train_epoch: int = 0
        raw_data_root = (
            data_root if data_root is not None else os.environ.get("COMPCARS_DATA_ROOT")
        )
        self.data_root: Path | None = Path(raw_data_root) if raw_data_root else None
        self.current_split: str | None = None

        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0, atol=1e-6):
            raise ValueError(f"Ratios must sum to 1.0, got: {total_ratio}")

        random.seed(self.seed)
        np.random.seed(self.seed)

        logger.info(f"Initializing CarDataset with {len(self.df)} records")
        logger.info(f"Class granularity: {self.class_granularity}")
        logger.info(f"Configured views: {self.views}")
        logger.info(f"Minimum images per class: {self.min_images}")
        logger.info(
            f"Splits: strategy={self.split_strategy}, "
            f"train={train_ratio:.1%}, val={val_ratio:.1%}, "
            f"test={test_ratio:.1%}, "
            f"dynamic_train_pairing={self.dynamic_train_pairing}"
        )
        logger.info(
            f"One-shot in test: {'yes' if self.include_oneshot_in_test else 'no'}"
        )

        self._identify_classes()
        self.label_encoder = self._initialize_label_encoder()
        self.df = self._filter_dataframe()
        self._build_lookup_indices()
        self._create_data_splits()

        logger.info(
            f"Samples - Train: {len(self.train_samples)}, "
            f"Val: {len(self.val_samples)}, Test: {len(self.test_samples)}"
        )
        logger.info(
            f"One-shot classes: {len(self.oneshot_classes)} "
            f"({len(self.oneshot_samples)} samples)"
        )

    def _validate_parameters(
        self,
        df: pd.DataFrame,
        views: list[str] | None,
        class_granularity: str,
        min_images: int,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        model_type: str,
        description_include: str,
    ) -> None:
        """Validate all constructor parameters.

        Args:
            df: Input DataFrame.
            views: Requested viewpoints.
            class_granularity: Granularity option.
            min_images: Minimum images per regular class.
            train_ratio: Training split ratio.
            val_ratio: Validation split ratio.
            test_ratio: Test split ratio.
            model_type: Output modality.
            description_include: Text description detail level.

        Raises:
            CarDatasetError: On DataFrame or view errors.
            ValueError: If any parameter value is invalid.
        """
        required_columns = {"model", "released_year", "viewpoint", "image_path", "make"}
        if not required_columns.issubset(df.columns):
            missing = required_columns - set(df.columns)
            raise CarDatasetError(f"Missing columns in DataFrame: {missing}")

        if df.empty:
            raise CarDatasetError("DataFrame must not be empty")

        if class_granularity not in CLASS_GRANULARITY_OPTIONS:
            raise ValueError(
                f"class_granularity must be one of {CLASS_GRANULARITY_OPTIONS}"
            )
        if class_granularity == "vehicle_id" and "vehicle_id" not in df.columns:
            raise CarDatasetError(
                "DataFrame must contain 'vehicle_id' column for "
                "class_granularity='vehicle_id'"
            )

        if min_images < 2:
            raise ValueError("min_images must be >= 2")

        if not (0 < train_ratio < 1):
            raise ValueError("train_ratio must be between 0 and 1")
        if not (0 < val_ratio < 1):
            raise ValueError("val_ratio must be between 0 and 1")
        if not (0 < test_ratio < 1):
            raise ValueError("test_ratio must be between 0 and 1")

        if model_type not in MODEL_TYPES:
            raise ValueError(ERROR_INVALID_MODEL_TYPE.format(MODEL_TYPES))

        if description_include not in DESCRIPTION_OPTIONS:
            raise ValueError(ERROR_INVALID_DESCRIPTION.format(DESCRIPTION_OPTIONS))

        if views is not None:
            if not views or not isinstance(views, list):
                raise ValueError("views must be a non-empty list")
            available_views = set(df["viewpoint"].unique())
            invalid_views = set(views) - available_views
            if invalid_views:
                raise CarDatasetError(
                    f"Views not present in dataset: {invalid_views}. "
                    f"Available: {available_views}"
                )

    def _format_class_key(self, class_key: tuple[str, Any] | str) -> str:
        """Format a class key into its string label representation.

        Args:
            class_key: Either a ``(model, year)`` tuple or a model name string.

        Returns:
            Formatted class label string.
        """
        if self.class_granularity == "model+year" and isinstance(class_key, tuple):
            model, year = class_key
            return f"{model}_{year}"
        return str(class_key)

    def _get_granularity_cols(self) -> list[str]:
        """Return DataFrame column names defining the class key."""
        if self.class_granularity == "model+year":
            return ["model", "released_year"]
        if self.class_granularity == "make":
            return ["make"]
        if self.class_granularity == "vehicle_id":
            return ["vehicle_id"]
        return ["model"]

    def _identify_classes(self) -> None:
        """Partition classes into regular and one-shot groups.

        Raises:
            CarDatasetError: If no valid views or regular classes are found.
        """
        logger.info(
            f"Identifying classes with granularity '{self.class_granularity}'..."
        )

        group_cols = self._get_granularity_cols()
        group_cols_with_view = [*group_cols, "viewpoint"]

        counts = self.df.groupby(group_cols_with_view).size().unstack(fill_value=0)
        available_views = [v for v in self.views if v in counts.columns]

        if not available_views:
            raise CarDatasetError(
                f"None of the specified views exist in the dataset: {self.views}"
            )

        valid_classes = [
            class_key
            for class_key in counts.index
            if all(counts.loc[class_key, available_views] >= 1)
        ]

        logger.info(f"Classes with >= 1 image in all views: {len(valid_classes)}")

        self.regular_classes: list[Any] = []
        self.oneshot_classes: list[Any] = []

        for class_key in valid_classes:
            if all(counts.loc[class_key, available_views] >= self.min_images):
                self.regular_classes.append(class_key)
            else:
                self.oneshot_classes.append(class_key)

        logger.info(
            f"Regular classes (>= {self.min_images} imgs): {len(self.regular_classes)}"
        )
        logger.info(
            f"One-shot classes (< {self.min_images} imgs): {len(self.oneshot_classes)}"
        )

        if not self.regular_classes:
            raise CarDatasetError(
                f"No classes with at least {self.min_images} images in all views. "
                "Consider lowering min_images or adding more data."
            )

    def _initialize_label_encoder(self) -> LabelEncoder:
        """Initialize full and training-only label encoders.

        Returns:
            Label encoder fitted on regular training classes only.
        """
        all_classes = self.regular_classes + self.oneshot_classes

        label_encoder_full = LabelEncoder()
        label_encoder_full.fit([self._format_class_key(k) for k in all_classes])

        label_encoder_training = LabelEncoder()
        label_encoder_training.fit(
            [self._format_class_key(k) for k in self.regular_classes]
        )

        logger.info(
            f"Full LabelEncoder: {len(all_classes)} classes total "
            f"({len(self.regular_classes)} regular + "
            f"{len(self.oneshot_classes)} one-shot)"
        )
        logger.info(
            f"Training LabelEncoder: {len(self.regular_classes)} regular classes"
        )

        self.label_encoder_full = label_encoder_full
        return label_encoder_training

    def _filter_dataframe(self) -> pd.DataFrame:
        """Filter the DataFrame to retain only valid classes and views.

        Returns:
            Filtered DataFrame.
        """
        initial_size = len(self.df)
        all_valid_classes = set(self.regular_classes + self.oneshot_classes)

        df_filtered = self.df.copy()
        if self.class_granularity == "model+year":
            df_filtered["class_key"] = list(
                zip(
                    df_filtered["model"],
                    df_filtered["released_year"],
                    strict=True,
                )
            )
        elif self.class_granularity == "make":
            df_filtered["class_key"] = df_filtered["make"]
        elif self.class_granularity == "vehicle_id":
            df_filtered["class_key"] = df_filtered["vehicle_id"]
        else:
            df_filtered["class_key"] = df_filtered["model"]

        filtered_df = df_filtered[
            (df_filtered["class_key"].isin(all_valid_classes))
            & (df_filtered["viewpoint"].isin(self.views))
        ].drop("class_key", axis=1)

        logger.info(f"DataFrame filtered: {initial_size} -> {len(filtered_df)} records")
        return filtered_df

    def _build_lookup_indices(self) -> None:
        """Precompute O(1) lookup structures for sampling and item loading."""
        self._regular_classes_set: set[Any] = set(self.regular_classes)
        self._train_label_map: dict[str, int] = {
            str(cls): idx for idx, cls in enumerate(self.label_encoder.classes_)
        }
        self._full_label_map: dict[str, int] = {
            str(cls): idx for idx, cls in enumerate(self.label_encoder_full.classes_)
        }

        has_type = "type" in self.df.columns
        types_iter = self.df["type"] if has_type else [""] * len(self.df)
        has_bbox = "bbox" in self.df.columns
        bbox_iter: Any = self.df["bbox"] if has_bbox else [None] * len(self.df)
        attr_cols = [
            c
            for c in ("door_number", "seat_number", "displacement", "maximum_speed")
            if c in self.df.columns
        ]
        self._image_metadata: dict[str, dict[str, Any]] = {}
        self._class_view_paths: dict[Any, dict[str, list[str]]] = {}
        views_set = set(self.views)

        has_vid = "vehicle_id" in self.df.columns
        vid_iter: Any = self.df["vehicle_id"] if has_vid else [None] * len(self.df)

        for row_idx, (make, car_type, model, year, view, path, bbox, vid) in enumerate(
            zip(
                self.df["make"],
                types_iter,
                self.df["model"],
                self.df["released_year"],
                self.df["viewpoint"],
                self.df["image_path"],
                bbox_iter,
                vid_iter,
                strict=True,
            )
        ):
            if path not in self._image_metadata:
                if isinstance(bbox, (list, tuple)):
                    clean_bbox: Any = bbox
                elif bbox is None or (isinstance(bbox, float) and np.isnan(bbox)):
                    clean_bbox = None
                else:
                    clean_bbox = bbox
                meta_entry: dict[str, Any] = {
                    "make": make,
                    "type": car_type,
                    "model": model,
                    "released_year": year,
                    "viewpoint": view,
                    "bbox": clean_bbox,
                }
                if has_vid:
                    meta_entry["vehicle_id"] = vid
                for col in attr_cols:
                    meta_entry[col] = self.df[col].iloc[row_idx]
                self._image_metadata[path] = meta_entry
            if view in views_set:
                if self.class_granularity == "model+year":
                    key: Any = (model, year)
                elif self.class_granularity == "make":
                    key = make
                elif self.class_granularity == "vehicle_id":
                    key = vid
                else:
                    key = model
                view_map = self._class_view_paths.setdefault(key, {})
                view_map.setdefault(view, []).append(path)

    def _create_text_descriptor(self, image_paths: str | list[str]) -> str:
        """Build a textual description for one or more image paths.

        Args:
            image_paths: Image path or list of image paths to describe.

        Returns:
            Text description of the vehicle.

        Raises:
            CarDatasetError: If an image path is not found in the DataFrame.
            ValueError: If ``current_split`` is invalid.
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        try:
            rows = []
            for path in image_paths:
                meta = self._image_metadata.get(path)
                if meta is None:
                    raise CarDatasetError(f"Image not found in dataset: {path}")
                rows.append(meta)
        except Exception as exc:
            raise CarDatasetError(f"Error retrieving image information: {exc}") from exc

        viewpoints = [str(row["viewpoint"]) for row in rows]
        return self.prompt_builder.build(
            rows[0], viewpoints, split=str(self.current_split)
        )

    @staticmethod
    def _split_list_by_ratios(
        items: list[str],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        rng: random.Random,
    ) -> tuple[list[str], list[str], list[str]]:
        """Split a list of paths deterministically into train/val/test."""
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n == 0:
            return [], [], []

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        # Guarantee at least 1 sample in each non-zero split when feasible.
        if n >= 3 and train_ratio > 0 and val_ratio > 0 and test_ratio > 0:
            counts = [n_train, n_val, n_test]
            for i in range(3):
                if counts[i] == 0:
                    donor = max(range(3), key=lambda j: counts[j])
                    if counts[donor] > 1:
                        counts[donor] -= 1
                        counts[i] += 1
            n_train, n_val, n_test = counts
        elif n == 2 and train_ratio > 0 and val_ratio > 0:
            n_train, n_val, n_test = 1, 1, 0

        return (
            shuffled[:n_train],
            shuffled[n_train : n_train + n_val],
            shuffled[n_train + n_val : n_train + n_val + n_test],
        )

    def _pair_view_pools(
        self,
        class_key: tuple[str, Any] | str,
        view_pools: dict[str, list[str]],
        rng: random.Random,
    ) -> list[tuple[Any, list[str]]]:
        """Pair per-view image pools into strict 1-to-1 multi-view tuples."""
        shuffled: dict[str, list[str]] = {}
        for view in self.views:
            paths = list(view_pools.get(view, []))
            if not paths:
                return []
            rng.shuffle(paths)
            shuffled[view] = paths

        min_images = min(len(shuffled[v]) for v in self.views)
        if min_images == 0:
            return []

        return [
            (class_key, [shuffled[v][i] for v in self.views])
            for i in range(min_images)
        ]

    def _create_data_splits(self) -> None:
        """Create train, validation, and test splits by percentage."""
        logger.info(
            f"Creating percentage-based splits (strategy={self.split_strategy})..."
        )
        rng = random.Random(self.seed)

        self._train_view_pools = {}
        if self.split_strategy == "stratified":
            self.train_samples = []
            self.val_samples = []
            self.test_samples = []
            for class_key in self.regular_classes:
                view_map = self._class_view_paths.get(class_key, {})
                train_pool: dict[str, list[str]] = {}
                val_pool: dict[str, list[str]] = {}
                test_pool: dict[str, list[str]] = {}
                for view in self.views:
                    tr, va, te = self._split_list_by_ratios(
                        list(view_map.get(view, [])),
                        self.train_ratio,
                        self.val_ratio,
                        self.test_ratio,
                        rng,
                    )
                    train_pool[view] = tr
                    val_pool[view] = va
                    test_pool[view] = te
                self._train_view_pools[class_key] = train_pool
                self.train_samples.extend(
                    self._pair_view_pools(class_key, train_pool, rng)
                )
                self.val_samples.extend(
                    self._pair_view_pools(class_key, val_pool, rng)
                )
                self.test_samples.extend(
                    self._pair_view_pools(class_key, test_pool, rng)
                )
            rng.shuffle(self.train_samples)
            rng.shuffle(self.val_samples)
            rng.shuffle(self.test_samples)
        else:
            all_samples: list[tuple[Any, list[str]]] = []
            for class_key in self.regular_classes:
                all_samples.extend(self._create_samples_for_class(class_key))

            rng.shuffle(all_samples)

            n_total = len(all_samples)
            n_train = int(n_total * self.train_ratio)
            n_val = int(n_total * self.val_ratio)

            self.train_samples = all_samples[:n_train]
            self.val_samples = all_samples[n_train : n_train + n_val]
            self.test_samples = all_samples[n_train + n_val :]

            for class_key, image_paths in self.train_samples:
                cls_pool = self._train_view_pools.setdefault(class_key, {})
                for view, path in zip(self.views, image_paths, strict=True):
                    cls_pool.setdefault(view, []).append(path)

        self._train_class_order = [cls for cls, _ in self.train_samples]
        self._cached_train_epoch = 0

        self.oneshot_samples: list[tuple[Any, list[str]]] = []
        for class_key in self.oneshot_classes:
            self.oneshot_samples.extend(self._create_samples_for_class(class_key))

        if self.include_oneshot_in_test and self.oneshot_samples:
            n_oneshot = int(len(self.oneshot_samples) * self.oneshot_ratio)
            selected_oneshot = rng.sample(self.oneshot_samples, n_oneshot)
            self.test_samples.extend(selected_oneshot)
            logger.info(f"Added {n_oneshot} one-shot samples to test set")

    def reshuffle_train_pairs(self, epoch: int) -> None:
        """Re-pair training views within each class for the given epoch.

        Preserves the exact ``class_key`` at every index in
        ``self.train_samples`` so ``MPerClassSamplerWrapper`` remains aligned.
        No-op when ``dynamic_train_pairing`` is disabled.
        """
        if not self.dynamic_train_pairing or not self._train_view_pools:
            return
        epoch_int = int(epoch)
        self._train_epoch.fill_(epoch_int)
        self._rebuild_train_samples_for_epoch(epoch_int)

    def _rebuild_train_samples_for_epoch(self, epoch: int) -> None:
        """Deterministically rebuild per-class 1-to-1 train pairs for ``epoch``."""
        rng = random.Random(self.seed + epoch)
        class_pair_queues: dict[Any, list[list[str]]] = {}
        for class_key, pool in self._train_view_pools.items():
            pairs = self._pair_view_pools(class_key, pool, rng)
            class_pair_queues[class_key] = [paths for _, paths in pairs]

        class_cursors: dict[Any, int] = {}
        rebuilt: list[tuple[Any, list[str]]] = []
        for class_key in self._train_class_order:
            cursor = class_cursors.get(class_key, 0)
            queue = class_pair_queues.get(class_key, [])
            if cursor < len(queue):
                rebuilt.append((class_key, queue[cursor]))
                class_cursors[class_key] = cursor + 1
        if len(rebuilt) == len(self.train_samples):
            self.train_samples = rebuilt
        self._cached_train_epoch = epoch

    def _create_samples_for_class(
        self,
        class_key: tuple[str, Any] | str,
    ) -> list[tuple[Any, list[str]]]:
        """Build multi-view sample tuples for a single class.

        Args:
            class_key: Class identifier tuple or string.

        Returns:
            List of ``(class_key, image_paths)`` sample tuples.
        """
        view_map = self._class_view_paths.get(class_key)
        if not view_map:
            return []

        view_images: dict[str, list[str]] = {}
        for view in self.views:
            paths = list(view_map.get(view, []))
            if paths:
                random.shuffle(paths)
            view_images[view] = paths

        min_images = min(
            (len(view_images[v]) for v in self.views if view_images[v]),
            default=0,
        )
        if min_images == 0:
            return []

        return [
            (
                class_key,
                [view_images[v][i] for v in self.views if i < len(view_images[v])],
            )
            for i in range(min_images)
            if len([v for v in self.views if i < len(view_images[v])])
            == len(self.views)
        ]

    def set_split(self, split: str) -> None:
        """Activate a dataset split.

        Args:
            split: One of ``'train'``, ``'val'``, or ``'test'``.

        Raises:
            ValueError: If ``split`` is not valid.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val' or 'test', got: '{split}'")
        self.current_split = split
        if split == "train" and self.dynamic_train_pairing:
            self._train_epoch.share_memory_()
        logger.debug(f"Dataset switched to '{split}' split")

    def get_num_classes_for_training(self) -> int:
        """Return the number of regular classes used during training.

        Returns:
            Number of regular classes.
        """
        return len(self.regular_classes)

    def get_total_num_classes(self) -> int:
        """Return the total number of classes including one-shot classes.

        Returns:
            Total number of classes.
        """
        return len(self.regular_classes) + len(self.oneshot_classes)

    def get_label_encoder_for_evaluation(self) -> LabelEncoder:
        """Return the label encoder fitted on all classes.

        Returns:
            Full ``LabelEncoder`` for evaluation and clustering.
        """
        return self.label_encoder_full

    def get_current_samples(self) -> list[tuple[Any, list[str]]]:
        """Return the samples for the currently active split.

        Returns:
            List of samples for the active split.

        Raises:
            ValueError: If no valid split is active.
        """
        if self.current_split == "train":
            return self.train_samples
        if self.current_split == "val":
            return self.val_samples
        if self.current_split == "test":
            return self.test_samples
        raise ValueError(f"Invalid split: '{self.current_split}'")

    def get_split_metadata(self, split: str = "val") -> dict[str, Any]:
        """Return labels, class names, and sample paths for a dataset split.

        Designed to persist Stage 1 split metadata so Stage 2 CPU clustering
        can run without reconstructing ``CarDataset`` or PyTorch DataLoaders.

        Args:
            split: Target split (``'train'``, ``'val'``, or ``'test'``).

        Returns:
            Dictionary with ``split``, ``labels`` (``np.ndarray``),
            ``class_names`` (``list[str]``), and ``samples``
            (``list[list[Any]]`` of ``[class_label_str, image_paths]``).

        Raises:
            ValueError: If ``split`` is not valid.
        """
        if split == "train":
            samples = self.train_samples
        elif split == "val":
            samples = self.val_samples
        elif split == "test":
            samples = self.test_samples
        else:
            raise ValueError(f"split must be 'train', 'val' or 'test', got: '{split}'")

        use_full_encoder = split == "test" and self.include_oneshot_in_test
        encoder = self.label_encoder_full if use_full_encoder else self.label_encoder
        labels: list[int] = []
        serialized_samples: list[list[Any]] = []
        for class_key, image_paths in samples:
            label_str = self._format_class_key(class_key)
            if use_full_encoder:
                labels.append(self._full_label_map[label_str])
            elif class_key in self._regular_classes_set:
                labels.append(self._train_label_map[label_str])
            else:
                raise ValueError(
                    f"One-shot class {class_key} encountered outside the test split"
                )
            serialized_samples.append([label_str, list(image_paths)])

        return {
            "split": split,
            "labels": np.asarray(labels, dtype=np.int64),
            "class_names": [str(cls) for cls in encoder.classes_],
            "samples": serialized_samples,
        }

    def __len__(self) -> int:
        """Return the number of samples in the active split.

        Returns:
            Sample count for the active split.
        """
        return len(self.get_current_samples())

    def __getitem__(self, idx: int) -> dict[str, Any] | None:
        """Return a processed sample from the active split.

        Args:
            idx: Sample index.

        Returns:
            Sample dictionary, or ``None`` if loading failed.
        """
        try:
            return self._load_sample(idx)
        except Exception as exc:
            logger.error(f"Error loading sample {idx}: {exc}")
            return None

    def _resolve_image_path(self, img_path: str) -> Path:
        """Resolve an image path directly or relative to ``self.data_root``."""
        path = Path(img_path)
        if path.exists():
            return path
        if self.data_root is not None:
            if not path.is_absolute():
                candidate = self.data_root / path
                if candidate.exists():
                    return candidate
            parts = path.parts
            if "image" in parts:
                idx = parts.index("image")
                candidate = self.data_root.joinpath(*parts[idx:])
                if candidate.exists():
                    return candidate
        return path

    def _load_sample(self, idx: int) -> dict[str, Any]:
        """Load and process a single sample from the active split.

        Args:
            idx: Sample index.

        Returns:
            Processed sample dictionary.

        Raises:
            ValueError: If a one-shot class is encountered outside the test split.
        """
        if self.current_split == "train" and self.dynamic_train_pairing:
            cur_epoch = int(self._train_epoch.item())
            if cur_epoch != self._cached_train_epoch:
                self._rebuild_train_samples_for_epoch(cur_epoch)

        samples = self.get_current_samples()
        class_key, image_paths = samples[idx]
        label_str = self._format_class_key(class_key)

        use_full_encoder = self.current_split == "test" and self.include_oneshot_in_test
        if use_full_encoder:
            label = self._full_label_map[label_str]
        elif class_key in self._regular_classes_set:
            label = self._train_label_map[label_str]
        else:
            raise ValueError(
                f"One-shot class {class_key} encountered outside the test split"
            )

        images: list[Any] = []
        for img_path in image_paths:
            resolved_path = self._resolve_image_path(img_path)
            bbox = self._image_metadata.get(img_path, {}).get("bbox")
            try:
                with Image.open(resolved_path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    if self.transform:
                        if isinstance(self.transform, TransformConfig):
                            img = self.transform(img, bbox=bbox)
                        else:
                            img = self.transform(img)
                    images.append(img)
            except Exception as exc:
                logger.error(f"Error loading image {resolved_path}: {exc}")
                raise

        images_tensor = images[0] if len(images) == 1 else torch.stack(images)

        sample: dict[str, Any] = {
            "images": images_tensor,
            "labels": torch.tensor(label, dtype=torch.long),
            "class_key": class_key,
            "image_paths": image_paths,
        }

        if self.model_type in ("textual", "multimodal"):
            sample["text_description"] = self._create_text_descriptor(image_paths)

        return sample

    def get_dataset_statistics(self) -> dict[str, Any]:
        """Return a statistical summary of the dataset.

        Returns:
            Dictionary containing class counts, split sizes, and settings.
        """
        oneshot_count = len(self.oneshot_samples) if self.include_oneshot_in_test else 0
        test_classes = (
            "regular + oneshot" if self.include_oneshot_in_test else "regular only"
        )
        return {
            "total_samples": (
                len(self.train_samples) + len(self.val_samples) + len(self.test_samples)
            ),
            "num_training_classes": len(self.regular_classes),
            "num_total_classes": len(self.regular_classes) + len(self.oneshot_classes),
            "num_regular_classes": len(self.regular_classes),
            "num_oneshot_classes": len(self.oneshot_classes),
            "num_views": self.num_views,
            "views": self.views,
            "class_granularity": self.class_granularity,
            "min_images": self.min_images,
            "seed": self.seed,
            "split_strategy": self.split_strategy,
            "dynamic_train_pairing": self.dynamic_train_pairing,
            "description_strategy": {
                "train": f"detailed ({self.description_include})",
                "val": "partial (make + type)",
                "test": "partial (make + type)",
            },
            "splits": {
                "train": {
                    "samples": len(self.train_samples),
                    "ratio": self.train_ratio,
                    "classes": "regular only",
                },
                "val": {
                    "samples": len(self.val_samples),
                    "ratio": self.val_ratio,
                    "classes": "regular only",
                },
                "test": {
                    "samples": len(self.test_samples),
                    "ratio": self.test_ratio,
                    "includes_oneshot": self.include_oneshot_in_test,
                    "oneshot_samples": oneshot_count,
                    "classes": test_classes,
                },
            },
        }

    def __str__(self) -> str:
        """Return a human-readable summary of the dataset.

        Returns:
            Multi-line summary string.
        """
        stats = self.get_dataset_statistics()
        lines = [
            "=" * 70,
            "CarDataset Summary",
            "=" * 70,
            f"Classes: {stats['num_training_classes']} training | "
            f"{stats['num_total_classes']} total "
            f"(+ {stats['num_oneshot_classes']} oneshot)",
            f"Granularity: {stats['class_granularity']}",
            f"Views: {stats['views']} (n={stats['num_views']})",
            f"Min images per class: {stats['min_images']}",
            f"Seed: {stats['seed']} (reproducible)",
            "\nText Descriptions:",
            f"  Train: {stats['description_strategy']['train']}",
            f"  Val:   {stats['description_strategy']['val']}",
            f"  Test:  {stats['description_strategy']['test']}",
            "\nData Splits:",
            f"  Train:  {stats['splits']['train']['samples']:6d} samples "
            f"({stats['splits']['train']['ratio']:.1%}) - "
            f"{stats['splits']['train']['classes']}",
            f"  Val:    {stats['splits']['val']['samples']:6d} samples "
            f"({stats['splits']['val']['ratio']:.1%}) - "
            f"{stats['splits']['val']['classes']}",
            f"  Test:   {stats['splits']['test']['samples']:6d} samples "
            f"({stats['splits']['test']['ratio']:.1%}) - "
            f"{stats['splits']['test']['classes']}",
        ]
        if stats["splits"]["test"]["includes_oneshot"]:
            lines.append(
                f"    includes {stats['splits']['test']['oneshot_samples']} "
                "one-shot samples"
            )
        lines.append("=" * 70)
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return a concise string representation for debugging.

        Returns:
            Formatted representation string.
        """
        return (
            f"CarDataset(regular_classes={len(self.regular_classes)}, "
            f"oneshot_classes={len(self.oneshot_classes)}, "
            f"views={len(self.views)})"
        )


class MPerClassSamplerWrapper:
    """Wrap ``MPerClassSampler`` for use with ``CarDataset`` sample tuples."""

    def __init__(
        self,
        samples: list[tuple[Any, ...]],
        m: int = DEFAULT_K,
        batch_size: int | None = None,
        length_before_new_iter: int | None = None,
    ) -> None:
        """Initialize the sampler wrapper.

        Args:
            samples: List of ``(class_key, image_paths)`` tuples.
            m: Number of samples per class per batch.
            batch_size: Total batch size. Defaults to ``min(4, num_classes) * m``.
            length_before_new_iter: Iterator length before reset.
        """
        self.samples = samples
        self.labels: list[int] = []
        self.class_key_to_label: dict[Any, int] = {}

        current_label = 0
        for sample in samples:
            class_key = sample[0]
            if class_key not in self.class_key_to_label:
                self.class_key_to_label[class_key] = current_label
                current_label += 1
            self.labels.append(self.class_key_to_label[class_key])

        num_classes = len(set(self.labels))
        if batch_size is None:
            batch_size = min(4, num_classes) * m
        if length_before_new_iter is None:
            length_before_new_iter = len(self.labels)

        self.sampler = MPerClassSampler(
            labels=self.labels,
            m=m,
            batch_size=batch_size,
            length_before_new_iter=length_before_new_iter,
        )

        logger.info(
            f"MPerClassSamplerWrapper: {num_classes} classes, "
            f"{len(self.labels)} samples, m={m}, batch_size={batch_size}"
        )

    def __iter__(self) -> Iterator[int]:
        """Yield individual sample indices.

        Returns:
            Iterator over integer sample indices.
        """
        return iter(self.sampler)

    def __len__(self) -> int:
        """Return the number of indices yielded per iteration.

        Returns:
            Sampler length.
        """
        return int(len(self.sampler))


def robust_collate_fn(batch: list[dict[str, Any] | None]) -> Any:
    """Collate a batch while dropping ``None`` entries from failed loads.

    Args:
        batch: List of sample dictionaries or ``None`` values.

    Returns:
        Collated batch containing only valid samples.

    Raises:
        RuntimeError: If every sample in the batch failed to load.
    """
    valid_batch = [s for s in batch if s is not None]

    if not valid_batch:
        raise RuntimeError("All samples in the batch failed to load")

    if len(valid_batch) < len(batch):
        logger.warning(
            f"Dropped {len(batch) - len(valid_batch)} invalid sample(s) from batch"
        )

    return default_collate(valid_batch)


def create_car_dataset(
    df: pd.DataFrame,
    views: list[str] | None = None,
    min_images: int = DEFAULT_MIN_IMAGES,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    train_transform: Any = None,
    val_transform: Any = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
    sampling_strategy: str = "standard",
    p_classes: int = DEFAULT_P,
    k_samples: int = DEFAULT_K,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = None,
    **dataset_kwargs: Any,
) -> dict[str, Any]:
    """Create a ``CarDataset`` with percentage-based splits and DataLoaders.

    Args:
        df: DataFrame with dataset records.
        views: Viewpoints to include.
        min_images: Minimum images per class for regular classes.
        train_ratio: Fraction allocated to training.
        val_ratio: Fraction allocated to validation.
        test_ratio: Fraction allocated to test.
        train_transform: Transform applied to training images.
        val_transform: Transform applied to validation and test images.
        batch_size: DataLoader batch size.
        num_workers: Number of DataLoader worker processes.
        seed: Random seed.
        sampling_strategy: ``'standard'`` or ``'pk'``.
        p_classes: Classes per batch when using ``'pk'`` sampling.
        k_samples: Samples per class when using ``'pk'`` sampling.
        persistent_workers: Keep worker processes alive across epochs when
            ``num_workers > 0`` (defaults to ``True``).
        prefetch_factor: Batches prefetched per worker when ``num_workers > 0``
            (defaults to ``2``).
        **dataset_kwargs: Extra keyword arguments forwarded to ``CarDataset``.

    Returns:
        Dictionary with ``dataset``, ``train_loader``, ``val_loader``,
        ``test_loader``, and ``train_sampler``.

    Raises:
        ValueError: If ``sampling_strategy`` is unsupported.
    """
    valid_strategies = ("standard", "pk")
    if sampling_strategy not in valid_strategies:
        raise ValueError(f"sampling_strategy must be one of {valid_strategies}")

    base_dataset = CarDataset(
        df=df,
        views=views,
        min_images=min_images,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        transform=None,
        seed=seed,
        **dataset_kwargs,
    )

    if train_transform is None:
        train_transform = create_standard_transform(augment=True)
    if val_transform is None:
        val_transform = create_standard_transform(augment=False)

    train_dataset = copy.deepcopy(base_dataset)
    train_dataset.transform = train_transform
    train_dataset.set_split("train")

    use_pin_memory = torch.cuda.is_available()
    worker_init_fn = make_dataloader_worker_init_fn(seed)
    generator = make_torch_generator(seed)
    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = (
            True if persistent_workers is None else bool(persistent_workers)
        )
        worker_kwargs["prefetch_factor"] = (
            2 if prefetch_factor is None else int(prefetch_factor)
        )

    train_sampler: MPerClassSamplerWrapper | None
    if sampling_strategy == "standard":
        train_sampler = None
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            collate_fn=robust_collate_fn,
            worker_init_fn=worker_init_fn,
            generator=generator,
            **worker_kwargs,
        )
        logger.info(f"Train loader: standard shuffle, batch_size={batch_size}")
    else:
        train_sampler = MPerClassSamplerWrapper(
            base_dataset.train_samples,
            m=k_samples,
            batch_size=p_classes * k_samples,
            length_before_new_iter=len(base_dataset.train_samples),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=p_classes * k_samples,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            collate_fn=robust_collate_fn,
            worker_init_fn=worker_init_fn,
            **worker_kwargs,
        )
        logger.info(
            f"Train loader: P x K sampling (MPerClassSampler), "
            f"P={p_classes}, K={k_samples}, batch_size={p_classes * k_samples}"
        )

    val_dataset = copy.deepcopy(base_dataset)
    val_dataset.transform = val_transform
    val_dataset.set_split("val")
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        collate_fn=robust_collate_fn,
        worker_init_fn=worker_init_fn,
        **worker_kwargs,
    )

    test_dataset = copy.deepcopy(base_dataset)
    test_dataset.transform = val_transform
    test_dataset.set_split("test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        collate_fn=robust_collate_fn,
        worker_init_fn=worker_init_fn,
        **worker_kwargs,
    )

    logger.info(
        "Transforms - train: with augmentation | val/test: without augmentation"
    )

    return {
        "dataset": base_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_sampler": train_sampler,
    }
