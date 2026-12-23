"""Offline unit tests for ``src.data``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.preprocessing import LabelEncoder

import src.data as data_pkg
from src.config.defaults import (
    DEFAULT_AUGMENT,
    DEFAULT_GRAYSCALE,
    DEFAULT_NORMALIZE,
    DEFAULT_RESIZE,
    DEFAULT_USE_BBOX,
)
from src.data import (
    CarDataset,
    CarDatasetError,
    CompCarsDatasetError,
    DataFrameMaker,
    MPerClassSamplerWrapper,
    TransformConfig,
    create_car_dataset,
    create_compcars_dataset,
    create_standard_transform,
    robust_collate_fn,
)


class TestDataFrameMaker:
    """Verify ``DataFrameMaker`` with synthetic CompCars trees."""

    @pytest.mark.unit
    def test_missing_base_path_raises(self, tmp_path: Path) -> None:
        """Missing base path raises ``CompCarsDatasetError``."""
        with pytest.raises(CompCarsDatasetError):
            DataFrameMaker(tmp_path / "missing")

    @pytest.mark.unit
    def test_missing_required_subfolder_raises(self, tmp_path: Path) -> None:
        """Missing required subdirectories raise ``CompCarsDatasetError``."""
        root = tmp_path / "incomplete"
        (root / "image").mkdir(parents=True)
        with pytest.raises(CompCarsDatasetError, match="Missing required"):
            DataFrameMaker(root)

    @pytest.mark.unit
    def test_missing_metadata_files_raise(self, synthetic_compcars_dir: Path) -> None:
        """Missing metadata files raise ``CompCarsDatasetError``."""
        for filename in ("attributes.txt", "make_model_name.mat", "car_type.mat"):
            path = synthetic_compcars_dir / "misc" / filename
            backup = path.read_bytes()
            path.unlink()
            maker = DataFrameMaker(synthetic_compcars_dir)
            with pytest.raises(CompCarsDatasetError):
                maker._load_metadata()
            path.write_bytes(backup)

    @pytest.mark.unit
    def test_save_and_summary_before_build_raise(
        self,
        synthetic_compcars_dir: Path,
        tmp_path: Path,
    ) -> None:
        """Calling save or summary before build raises ``CompCarsDatasetError``."""
        maker = DataFrameMaker(synthetic_compcars_dir)
        assert "not built" in repr(maker)
        with pytest.raises(CompCarsDatasetError):
            maker.save_dataset(tmp_path / "out.csv")
        with pytest.raises(CompCarsDatasetError):
            maker.get_dataset_summary()

    @pytest.mark.unit
    def test_apply_mappings_before_build_raises(
        self,
        synthetic_compcars_dir: Path,
    ) -> None:
        """Applying mappings without loaded metadata raises ``CompCarsDatasetError``."""
        maker = DataFrameMaker(synthetic_compcars_dir)
        with pytest.raises(CompCarsDatasetError):
            maker._apply_mappings()

    @pytest.mark.unit
    def test_build_dataset_save_and_summary(
        self,
        synthetic_compcars_dir: Path,
        tmp_path: Path,
    ) -> None:
        """Full build, save, and summary succeed on synthetic dataset tree."""
        maker = DataFrameMaker(synthetic_compcars_dir)
        df = maker.build_dataset()
        assert len(df) == 1
        assert df.iloc[0]["viewpoint"] == "front"
        assert df.iloc[0]["make"] == "Toyota"
        assert df.iloc[0]["model"] == "Corolla"
        assert df.iloc[0]["type"] == "Sedan"
        assert "built" in repr(maker)

        summary = maker.get_dataset_summary()
        assert summary["total_images"] == 1
        assert "columns" in summary

        out_csv = tmp_path / "nested" / "dataset.csv"
        maker.save_dataset(out_csv)
        assert out_csv.exists()
        assert len(pd.read_csv(out_csv)) == 1

    @pytest.mark.unit
    def test_build_dataset_no_valid_images_raises(
        self,
        synthetic_compcars_dir: Path,
    ) -> None:
        """Empty valid image set raises ``CompCarsDatasetError``."""
        maker = DataFrameMaker(synthetic_compcars_dir)
        with pytest.raises(CompCarsDatasetError, match="No valid images"):
            maker.build_dataset(viewpoint_filter={99})

    @pytest.mark.unit
    def test_create_compcars_dataset_factory(
        self,
        synthetic_compcars_dir: Path,
        tmp_path: Path,
    ) -> None:
        """Factory builds and saves the dataset CSV in one call."""
        out_csv = tmp_path / "factory.csv"
        df = create_compcars_dataset(synthetic_compcars_dir, out_csv)
        assert out_csv.exists()
        assert len(df) == 1

    @pytest.mark.unit
    def test_log_dataset_stats_noop_when_none(
        self,
        synthetic_compcars_dir: Path,
    ) -> None:
        """``_log_dataset_stats`` safely returns when ``dataset_df`` is ``None``."""
        maker = DataFrameMaker(synthetic_compcars_dir)
        maker._log_dataset_stats()


class TestCarDatasetValidation:
    """Verify ``CarDataset`` constructor validation."""

    @pytest.mark.unit
    def test_missing_columns_and_empty_df_raise(self) -> None:
        """Missing columns or empty DataFrame raise ``CarDatasetError``."""
        with pytest.raises(CarDatasetError):
            CarDataset(df=pd.DataFrame())
        df = pd.DataFrame(
            [
                {
                    "model": "A",
                    "released_year": "2020",
                    "viewpoint": "front",
                    "image_path": "a.jpg",
                    "make": "M",
                }
            ]
        ).iloc[:0]
        with pytest.raises(CarDatasetError, match="empty"):
            CarDataset(df=df)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("kwargs", "exc_type"),
        [
            ({"class_granularity": "brand"}, ValueError),
            ({"min_images": 1}, ValueError),
            ({"train_ratio": 1.2, "val_ratio": 0.1, "test_ratio": 0.1}, ValueError),
            ({"train_ratio": 0.5, "val_ratio": 0.0, "test_ratio": 0.5}, ValueError),
            ({"train_ratio": 0.5, "val_ratio": 0.5, "test_ratio": 0.0}, ValueError),
            ({"train_ratio": 0.5, "val_ratio": 0.5, "test_ratio": 0.5}, ValueError),
            ({"model_type": "audio"}, ValueError),
            ({"description_include": "invalid"}, ValueError),
            ({"views": []}, ValueError),
            ({"views": ["top"]}, CarDatasetError),
            ({"min_images": 100}, CarDatasetError),
        ],
    )
    def test_invalid_arguments_raise(
        self,
        synthetic_dataset_df: pd.DataFrame,
        kwargs: dict[str, object],
        exc_type: type[Exception],
    ) -> None:
        """Invalid configuration arguments raise expected exceptions."""
        with pytest.raises(exc_type):
            CarDataset(df=synthetic_dataset_df, **kwargs)


class TestCarDatasetBehavior:
    """Verify splits, item loading, text descriptions, and statistics."""

    @pytest.mark.unit
    def test_multiview_model_year_and_oneshot(
        self,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """Multi-view dataset supports ``model+year``, one-shot, and statistics."""
        ds = CarDataset(
            df=synthetic_dataset_df,
            views=["front", "rear"],
            class_granularity="model+year",
            min_images=5,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            transform=create_standard_transform(size=(16, 16), augment=False),
            model_type="multimodal",
            description_include="full",
            include_oneshot_in_test=True,
            oneshot_ratio=1.0,
        )
        assert ds.get_num_classes_for_training() == 2
        assert ds.get_total_num_classes() == 3
        assert isinstance(ds.get_label_encoder_for_evaluation(), LabelEncoder)

        ds.set_split("train")
        assert len(ds) == len(ds.train_samples)
        train_sample = ds[0]
        assert train_sample is not None
        assert train_sample["images"].shape == (2, 3, 16, 16)
        assert "from" in train_sample["text_description"]

        ds.set_split("val")
        val_sample = ds[0]
        assert val_sample is not None
        assert "vehicle" in val_sample["text_description"]

        ds.set_split("test")
        assert len(ds) == len(ds.test_samples)
        for idx in range(len(ds)):
            sample = ds[idx]
            assert sample is not None
            assert sample["labels"].dtype == torch.long

        stats = ds.get_dataset_statistics()
        assert stats["total_samples"] > 0
        assert "CarDataset Summary" in str(ds)
        assert "CarDataset(" in repr(ds)

    @pytest.mark.unit
    @pytest.mark.parametrize("desc_mode", ["", "make", "model", "full"])
    def test_text_descriptor_modes(
        self,
        synthetic_dataset_df: pd.DataFrame,
        desc_mode: str,
    ) -> None:
        """All training description modes generate valid strings."""
        ds = CarDataset(
            df=synthetic_dataset_df,
            views=["front"],
            class_granularity="model",
            min_images=5,
            model_type="textual",
            description_include=desc_mode,
        )
        ds.set_split("train")
        sample = ds[0]
        assert sample is not None
        assert sample["text_description"].endswith(".")

        ds.current_split = None
        with pytest.raises(ValueError, match="Invalid split"):
            ds._create_text_descriptor(sample["image_paths"])
        with pytest.raises(CarDatasetError, match="not found"):
            ds._create_text_descriptor("missing.jpg")

    @pytest.mark.unit
    def test_split_errors_and_failed_image_returns_none(
        self,
        synthetic_dataset_df: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Invalid split names raise and corrupt image loads return ``None``."""
        ds = CarDataset(
            df=synthetic_dataset_df,
            views=["front"],
            class_granularity="model",
            min_images=5,
        )
        with pytest.raises(ValueError, match="split"):
            ds.set_split("invalid")
        with pytest.raises(ValueError, match="Invalid split"):
            _ = len(ds)

        grayscale_path = tmp_path / "gray.jpg"
        Image.new("L", (16, 16), color=128).save(grayscale_path)
        ds.set_split("train")
        original_class_key, _ = ds.train_samples[0]
        ds.train_samples[0] = (original_class_key, [str(grayscale_path)])
        converted = ds[0]
        assert converted is not None

        ds.train_samples[0] = (original_class_key, [str(tmp_path / "missing.jpg")])
        assert ds[0] is None

        ds.include_oneshot_in_test = False
        ds.train_samples[0] = (ds.oneshot_classes[0], [str(grayscale_path)])
        assert ds[0] is None

    @pytest.mark.unit
    def test_create_samples_for_class_without_matching_view(
        self,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """Class with no matching views produces an empty sample list."""
        ds = CarDataset(
            df=synthetic_dataset_df,
            views=["front"],
            class_granularity="model",
            min_images=5,
        )
        assert ds._create_samples_for_class("NonExistentModel") == []


class TestSamplerCollateAndFactories:
    """Verify sampler wrapper, collate function, and factory helpers."""

    @pytest.mark.unit
    def test_m_per_class_sampler_and_pk_dataset(
        self,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """``create_car_dataset`` supports both standard and ``pk`` strategies."""
        result_std = create_car_dataset(
            df=synthetic_dataset_df,
            views=["front"],
            min_images=5,
            batch_size=4,
            sampling_strategy="standard",
        )
        assert result_std["train_sampler"] is None
        assert len(result_std["train_loader"]) > 0

        result_pk = create_car_dataset(
            df=synthetic_dataset_df,
            views=["front"],
            min_images=5,
            batch_size=4,
            sampling_strategy="pk",
            p_classes=2,
            k_samples=2,
        )
        sampler = result_pk["train_sampler"]
        assert isinstance(sampler, MPerClassSamplerWrapper)
        assert len(sampler) > 0
        indices = list(iter(sampler))
        assert all(0 <= idx < len(sampler.samples) for idx in indices)

        auto_sampler = MPerClassSamplerWrapper(result_pk["dataset"].train_samples, m=2)
        assert len(auto_sampler) > 0

    @pytest.mark.unit
    def test_invalid_sampling_strategy_raises(
        self,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """Unsupported sampling strategy raises ``ValueError``."""
        with pytest.raises(ValueError, match="sampling_strategy"):
            create_car_dataset(df=synthetic_dataset_df, sampling_strategy="invalid")

    @pytest.mark.unit
    def test_robust_collate_fn(self) -> None:
        """``robust_collate_fn`` filters ``None`` and fails on all-empty batch."""
        batch = [
            {"images": torch.zeros(3, 8, 8), "labels": torch.tensor(0)},
            None,
            {"images": torch.zeros(3, 8, 8), "labels": torch.tensor(1)},
        ]
        collated = robust_collate_fn(batch)
        assert collated["images"].shape[0] == 2

        with pytest.raises(RuntimeError, match="All samples"):
            robust_collate_fn([None, None])

    @pytest.mark.unit
    def test_get_split_metadata(
        self,
        synthetic_dataset_df: pd.DataFrame,
    ) -> None:
        """``get_split_metadata`` returns aligned labels, class names, and paths."""
        dataset = CarDataset(
            df=synthetic_dataset_df,
            views=["front"],
            min_images=5,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            include_oneshot_in_test=True,
            oneshot_ratio=1.0,
        )
        val_meta = dataset.get_split_metadata("val")
        assert val_meta["split"] == "val"
        assert isinstance(val_meta["labels"], np.ndarray)
        assert len(val_meta["labels"]) == len(dataset.val_samples)
        assert len(val_meta["samples"]) == len(dataset.val_samples)
        assert val_meta["class_names"] == [
            str(c) for c in dataset.label_encoder.classes_
        ]

        train_meta = dataset.get_split_metadata("train")
        assert len(train_meta["labels"]) == len(dataset.train_samples)

        test_meta = dataset.get_split_metadata("test")
        assert len(test_meta["labels"]) == len(dataset.test_samples)
        assert test_meta["class_names"] == [
            str(c) for c in dataset.label_encoder_full.classes_
        ]

        with pytest.raises(ValueError, match="split must be"):
            dataset.get_split_metadata("invalid")

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "symbol",
        [
            "DataFrameMaker",
            "CarDataset",
            "MPerClassSamplerWrapper",
            "TransformConfig",
            "CompCarsDatasetError",
            "CarDatasetError",
            "create_compcars_dataset",
            "create_car_dataset",
            "create_standard_transform",
            "robust_collate_fn",
        ],
    )
    def test_package_exports(self, symbol: str) -> None:
        """All documented symbols are exported from ``src.data``."""
        assert hasattr(data_pkg, symbol)


class TestTransformConfigDefaults:
    """Verify that ``TransformConfig()`` mirrors ``src.config.defaults``."""

    @pytest.mark.unit
    def test_defaults_match_module_constants(self) -> None:
        """All default fields match values in ``src.config.defaults``."""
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


class TestBugfixRegressions:
    """Tests for v2.2.1 dataset bugfixes: label collision, bbox, and data_root."""

    @pytest.mark.unit
    def test_oneshot_test_split_no_label_collision(
        self, synthetic_dataset_df: pd.DataFrame
    ) -> None:
        """All samples in a one-shot-enabled test split use label_encoder_full."""
        from src.data.car_dataset import CarDataset

        ds = CarDataset(
            df=synthetic_dataset_df,
            views=["front"],
            min_images=3,
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            include_oneshot_in_test=True,
            oneshot_ratio=1.0,
            seed=333,
        )
        meta = ds.get_split_metadata("test")
        ds.set_split("test")
        expected_map = {
            str(cls): idx for idx, cls in enumerate(ds.label_encoder_full.classes_)
        }
        assert meta["class_names"] == [str(c) for c in ds.label_encoder_full.classes_]
        for idx, (label_str, _paths) in enumerate(meta["samples"]):
            assert int(meta["labels"][idx]) == expected_map[label_str]
            loaded = ds[idx]
            assert loaded is not None
            assert int(loaded["labels"].item()) == expected_map[label_str]

    @pytest.mark.unit
    def test_use_bbox_passed_to_transform(self, tmp_path: Path) -> None:
        """``CarDataset`` passes stored ``bbox`` values to ``TransformConfig``."""
        import pandas as pd

        from src.data.car_dataset import CarDataset

        img_path = tmp_path / "img.jpg"
        Image.new("RGB", (40, 40), color=(255, 0, 0)).save(img_path)
        rows = []
        for i in range(4):
            rows.append(
                {
                    "image_name": f"img_{i}",
                    "image_path": str(img_path),
                    "released_year": "2020",
                    "viewpoint": "front",
                    "bbox": [5, 5, 25, 25],
                    "make": "MakeA",
                    "model": "ModelA",
                    "type": "Sedan",
                }
            )
        df = pd.DataFrame(rows)
        seen_bboxes: list[Any] = []

        class RecordingTransform(TransformConfig):
            def __call__(self, image: Any, bbox: Any = None) -> Any:
                seen_bboxes.append(bbox)
                return super().__call__(image, bbox=bbox)

        ds = CarDataset(
            df=df,
            views=["front"],
            min_images=2,
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            transform=RecordingTransform(
                use_bbox=True, resize=(16, 16), normalize=False, augment=False
            ),
            seed=333,
        )
        ds.set_split("val")
        sample = ds[0]
        assert sample is not None
        assert seen_bboxes == [[5, 5, 25, 25]]

    @pytest.mark.unit
    def test_data_root_resolves_relative_and_relocated_paths(
        self, tmp_path: Path
    ) -> None:
        """``data_root`` resolves relative and relocated ``image/...`` paths."""
        import pandas as pd

        from src.data.car_dataset import CarDataset

        img_file = tmp_path / "image" / "1" / "2" / "2020" / "a.jpg"
        img_file.parent.mkdir(parents=True)
        Image.new("RGB", (20, 20), color=(0, 128, 0)).save(img_file)

        rel_path = "image/1/2/2020/a.jpg"
        old_abs = "/old/machine/image/1/2/2020/a.jpg"
        df = pd.DataFrame(
            [
                {
                    "image_name": f"img_{i}",
                    "image_path": rel_path if i % 2 == 0 else old_abs,
                    "released_year": "2020",
                    "viewpoint": "front",
                    "make": "MakeA",
                    "model": "ModelA",
                    "type": "Sedan",
                }
                for i in range(4)
            ]
        )
        ds = CarDataset(
            df=df,
            views=["front"],
            min_images=2,
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            data_root=tmp_path,
            seed=333,
        )
        assert ds._resolve_image_path(rel_path) == img_file
        assert ds._resolve_image_path(old_abs) == img_file

    @pytest.mark.unit
    def test_dataframe_maker_relative_paths(self, synthetic_compcars_dir: Path) -> None:
        """``DataFrameMaker.build_dataset(relative_paths=True)`` stores rel paths."""
        from src.data.dataframe_maker import DataFrameMaker

        maker = DataFrameMaker(synthetic_compcars_dir)
        df = maker.build_dataset(relative_paths=True)
        assert not df.empty
        assert all(not Path(p).is_absolute() for p in df["image_path"])
        assert all(p.startswith("image/") for p in df["image_path"])

    @pytest.mark.unit
    def test_stratified_splits_and_dynamic_train_pairing(
        self, tmp_path: Path
    ) -> None:
        """Stratified splits isolate images per class; train re-pairs per epoch."""
        from src.data.car_dataset import CarDataset

        rows = []
        for cls_idx in range(3):
            for view in ("front", "rear"):
                for img_idx in range(10):
                    p = tmp_path / f"c{cls_idx}_{view}_{img_idx}.jpg"
                    Image.new("RGB", (8, 8), color=(cls_idx * 40, 10, 10)).save(p)
                    rows.append(
                        {
                            "image_name": p.name,
                            "image_path": str(p),
                            "released_year": "2020",
                            "viewpoint": view,
                            "make": f"Make{cls_idx}",
                            "model": f"Model{cls_idx}",
                            "type": "Sedan",
                        }
                    )
        df = pd.DataFrame(rows)

        ds = CarDataset(
            df=df,
            views=["front", "rear"],
            min_images=5,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=333,
            include_oneshot_in_test=False,
            split_strategy="stratified",
            dynamic_train_pairing=True,
        )

        # Every regular class appears in all 3 splits with zero image overlap.
        train_classes = {c for c, _ in ds.train_samples}
        val_classes = {c for c, _ in ds.val_samples}
        test_classes = {c for c, _ in ds.test_samples}
        assert train_classes == val_classes == test_classes
        assert len(train_classes) == 3

        train_imgs = {p for _, paths in ds.train_samples for p in paths}
        val_imgs = {p for _, paths in ds.val_samples for p in paths}
        test_imgs = {p for _, paths in ds.test_samples for p in paths}
        assert not (train_imgs & val_imgs)
        assert not (train_imgs & test_imgs)
        assert not (val_imgs & test_imgs)

        # Re-pairing preserves class order and keeps val/test static.
        val_before = list(ds.val_samples)
        test_before = list(ds.test_samples)
        order_before = [c for c, _ in ds.train_samples]
        pairs_e0 = [tuple(paths) for _, paths in ds.train_samples]

        ds.reshuffle_train_pairs(1)
        order_e1 = [c for c, _ in ds.train_samples]
        pairs_e1 = [tuple(paths) for _, paths in ds.train_samples]

        assert order_e1 == order_before
        assert pairs_e1 != pairs_e0
        assert ds.val_samples == val_before
        assert ds.test_samples == test_before

        # Deterministic for the same epoch.
        ds.reshuffle_train_pairs(0)
        reshuffled_e0 = [tuple(paths) for _, paths in ds.train_samples]
        ds.reshuffle_train_pairs(1)
        assert [tuple(paths) for _, paths in ds.train_samples] == pairs_e1
        ds.reshuffle_train_pairs(0)
        assert [tuple(paths) for _, paths in ds.train_samples] == reshuffled_e0

        stats = ds.get_dataset_statistics()
        assert stats["split_strategy"] == "stratified"
        assert stats["dynamic_train_pairing"] is True

        # Disabled dynamic pairing is a no-op.
        ds_static = CarDataset(
            df=df,
            views=["front", "rear"],
            min_images=5,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=333,
            include_oneshot_in_test=False,
            split_strategy="global",
            dynamic_train_pairing=False,
        )
        static_before = list(ds_static.train_samples)
        ds_static.reshuffle_train_pairs(5)
        assert ds_static.train_samples == static_before

        with pytest.raises(ValueError, match="split_strategy"):
            CarDataset(df=df, views=["front"], split_strategy="invalid")
