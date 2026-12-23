"""Offline unit tests for ``src.data``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.preprocessing import LabelEncoder

import src.data as data_pkg
from src.config import create_standard_transform
from src.data import (
    CarDataset,
    CarDatasetError,
    CompCarsDatasetError,
    DataFrameMaker,
    MPerClassSamplerWrapper,
    create_car_dataset,
    create_compcars_dataset,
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
    @pytest.mark.parametrize(
        "symbol",
        [
            "DataFrameMaker",
            "CarDataset",
            "MPerClassSamplerWrapper",
            "CompCarsDatasetError",
            "CarDatasetError",
            "create_compcars_dataset",
            "create_car_dataset",
            "robust_collate_fn",
        ],
    )
    def test_package_exports(self, symbol: str) -> None:
        """All documented symbols are exported from ``src.data``."""
        assert hasattr(data_pkg, symbol)
