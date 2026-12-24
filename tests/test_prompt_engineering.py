"""Offline tests for multimodal prompt engineering and enriched attributes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from src.data.car_dataset import CarDataset
from src.data.dataframe_maker import DataFrameMaker
from src.data.prompt_engineering import (
    MAKE_ORIGIN_MAP,
    PromptBuilder,
    load_origin_map,
)
from src.models import create_clip_model
from src.models.clip_model import CLIPModel, CLIPProcessor
from tests.conftest import DummyCLIPBackbone, DummyCLIPProcessor

_SAMPLE_META = {
    "make": "BMW",
    "model": "M3",
    "released_year": "2014",
    "type": "sedan",
    "door_number": 4,
    "seat_number": 5,
    "displacement": 3.0,
}


@pytest.mark.unit
def test_prompt_builder_all_presets_and_legacy_parity() -> None:
    """Standard preset reproduces legacy v3.2.0 strings; rich presets add details."""
    pb_std = PromptBuilder(
        train_preset="standard",
        eval_preset="standard_partial",
        description_include="full",
    )
    assert (
        pb_std.build(_SAMPLE_META, ["front"], split="train")
        == "The front view image of a BMW M3 vehicle from 2014 type sedan."
    )
    assert (
        pb_std.build(_SAMPLE_META, ["front", "rear"], split="val")
        == "The front and rear view images of a BMW vehicle type sedan."
    )

    assert PromptBuilder(train_preset="minimal").build(
        _SAMPLE_META, ["front"], split="train"
    ) == "BMW M3"
    assert PromptBuilder(eval_preset="generic").build(
        _SAMPLE_META, ["front"], split="test"
    ) == "A photograph of a vehicle."

    rich_origin = PromptBuilder(train_preset="rich_origin").build(
        _SAMPLE_META, ["front"], split="train"
    )
    assert "German" in rich_origin and "BMW M3" in rich_origin

    rich_attr = PromptBuilder(train_preset="rich_attributes").build(
        _SAMPLE_META, ["front"], split="train"
    )
    assert "4 doors" in rich_attr
    assert "5 seats" in rich_attr
    assert "3.0L engine" in rich_attr

    nat = PromptBuilder(train_preset="natural_descriptive").build(
        _SAMPLE_META, ["front"], split="train"
    )
    assert "photograph of a 2014 German BMW M3 sedan" in nat

    custom = PromptBuilder(
        custom_template="{origin} {make} {model} ({view})"
    ).build(_SAMPLE_META, ["front"], split="train")
    assert custom == "German BMW M3 (front)"


@pytest.mark.unit
def test_prompt_builder_ensemble_determinism_dropout_and_validation() -> None:
    """Ensemble draws are reproducible per seed and dropout omits optional tokens."""
    p1 = PromptBuilder(train_preset="ensemble", seed=333)
    p2 = PromptBuilder(train_preset="ensemble", seed=333)
    seq1 = [p1.build(_SAMPLE_META, ["front"], split="train") for _ in range(5)]
    seq2 = [p2.build(_SAMPLE_META, ["front"], split="train") for _ in range(5)]
    assert seq1 == seq2

    dropped = PromptBuilder(
        train_preset="rich_attributes", prompt_dropout_prob=1.0, seed=333
    ).build(_SAMPLE_META, ["front"], split="train")
    assert "2014" not in dropped
    assert "German" not in dropped
    assert "doors" not in dropped

    with pytest.raises(ValueError, match="train_preset"):
        PromptBuilder(train_preset="unknown")
    with pytest.raises(ValueError, match="eval_preset"):
        PromptBuilder(eval_preset="unknown")
    with pytest.raises(ValueError, match="prompt_dropout_prob"):
        PromptBuilder(prompt_dropout_prob=1.5)


@pytest.mark.unit
def test_load_origin_map_override(tmp_path: Path) -> None:
    """Custom JSON origin map merges cleanly on top of MAKE_ORIGIN_MAP."""
    assert MAKE_ORIGIN_MAP["toyota"] == "Japanese"
    override_file = tmp_path / "origins.json"
    override_file.write_text(json.dumps({"CustomMake": "Chilean"}), encoding="utf-8")
    merged = load_origin_map(override_file)
    assert merged["custommake"] == "Chilean"
    assert merged["audi"] == "German"

    with pytest.raises(FileNotFoundError):
        load_origin_map(tmp_path / "missing.json")


@pytest.mark.unit
def test_car_dataset_honors_prompt_presets_and_attributes(
    synthetic_dataset_df: pd.DataFrame,
) -> None:
    """CarDataset forwards enriched attribute columns to PromptBuilder."""
    df = synthetic_dataset_df.copy()
    df["door_number"] = 4
    df["seat_number"] = 5
    df["displacement"] = 2.0

    ds = CarDataset(
        df=df,
        views=["front"],
        min_images=5,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        model_type="multimodal",
        train_prompt_preset="rich_attributes",
        eval_prompt_preset="generic",
    )
    ds.set_split("train")
    train_desc = ds._create_text_descriptor(ds.train_samples[0][1])
    assert "4 doors" in train_desc and "5 seats" in train_desc

    ds.set_split("val")
    val_desc = ds._create_text_descriptor(ds.val_samples[0][1])
    assert val_desc == "A photograph of a vehicle."


@pytest.mark.unit
def test_clip_encode_text_ensemble(
    synthetic_dataset_dict: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """encode_text_ensemble returns L2-normalized class prototypes [C, D]."""
    monkeypatch.setattr(
        CLIPModel,
        "from_pretrained",
        staticmethod(lambda _name, use_safetensors=True: DummyCLIPBackbone(dim=8)),
    )
    monkeypatch.setattr(
        CLIPProcessor,
        "from_pretrained",
        staticmethod(lambda _name: DummyCLIPProcessor()),
    )
    model = create_clip_model(
        model_name="clip-vit-base-patch32",
        dataset_dict=synthetic_dataset_dict,
        device=torch.device("cpu"),
    )
    protos = model.encode_text_ensemble([_SAMPLE_META, _SAMPLE_META])
    assert protos.shape == (2, 8)
    norms = protos.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


@pytest.mark.unit
def test_dataframe_maker_include_vehicle_attributes(tmp_path: Path) -> None:
    """DataFrameMaker optionally preserves CompCars attributes.txt columns."""
    import numpy as np
    import scipy.io

    root = tmp_path / "compcars"
    img_dir = root / "image" / "1" / "1" / "2014"
    lbl_dir = root / "label" / "1" / "1" / "2014"
    misc_dir = root / "misc"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    misc_dir.mkdir(parents=True)

    (img_dir / "img1.jpg").write_bytes(b"fake")
    (lbl_dir / "img1.txt").write_text("1\n0\n0 0 100 100\n", encoding="utf-8")
    (misc_dir / "attributes.txt").write_text(
        "model_id maximum_speed displacement door_number seat_number type\n"
        "1 220 2.0 4 5 1\n",
        encoding="utf-8",
    )
    scipy.io.savemat(
        misc_dir / "make_model_name.mat",
        {
            "make_names": np.array([[np.array(["Audi"], dtype=object)]], dtype=object),
            "model_names": np.array([[np.array(["A4"], dtype=object)]], dtype=object),
        },
    )
    scipy.io.savemat(
        misc_dir / "car_type.mat",
        {"types": np.array([[np.array(["Sedan"], dtype=object)]], dtype=object)},
    )

    maker = DataFrameMaker(root)
    df = maker.build_dataset(include_vehicle_attributes=True)
    for col in ("door_number", "seat_number", "displacement", "maximum_speed"):
        assert col in df.columns
    assert int(df["door_number"].iloc[0]) == 4
