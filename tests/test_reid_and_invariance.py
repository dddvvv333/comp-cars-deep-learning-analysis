"""Unit tests for Phase 4 vehicle Re-ID, granularity, and invariance suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.config.loader import load_training_config
from src.config.schemas import ConfigError, TrainingConfig
from src.data.car_dataset import CarDataset, CarDatasetError
from src.data.reid_dataset import (
    VehicleReIDDataset,
    create_reid_dataloaders,
    save_reid_metadata,
)
from src.data.transforms import TransformConfig, create_standard_transform
from src.evaluation.invariance_probe import (
    PERTURBATION_REGISTRY,
    evaluate_granularity_hierarchy,
    evaluate_perturbation_invariance,
    run_invariance_probe,
)
from src.hpo.search_space import load_hpo_config
from src.models.backbone_factory import BackboneResult
from src.models.reid_head import (
    BNNeckHead,
    CenterLoss,
    CompositeReIDLoss,
    GeM2d,
    PartStripePool,
)
from src.pipeline.fine_tuning_pipeline import FineTuningPipeline
from src.reporting.cli import main as report_main


class _TinyCNN(nn.Module):
    """Minimal fast CNN returning [B, 16] features."""

    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


def _tiny_backbone(out_dim: int = 16) -> BackboneResult:
    return BackboneResult(
        module=_TinyCNN(out_dim),
        embedding_dim=out_dim,
        provider="tv",
        model_name="tiny_cnn",
        supports_spatial=False,
    )


def _write_images(root: Path, count: int, size: int = 32) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    paths: list[Path] = []
    for i in range(count):
        arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        p = root / f"img_{i}.jpg"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def _build_df(img_dir: Path, *, with_vehicle_id: bool = True) -> pd.DataFrame:
    paths = _write_images(img_dir, count=12, size=32)
    rows: list[dict[str, Any]] = []
    for i, path in enumerate(paths):
        cls_idx = i // 6
        row: dict[str, Any] = {
            "image_name": path.name,
            "image_path": str(path),
            "released_year": 2020 + cls_idx,
            "viewpoint": "front",
            "bbox": "[1, 1, 30, 30]",
            "make": f"Make{cls_idx}",
            "model": f"Model{cls_idx}",
            "type": "sedan" if cls_idx == 0 else "suv",
        }
        if with_vehicle_id:
            row["vehicle_id"] = f"veh_{i // 3}"
        rows.append(row)
    return pd.DataFrame(rows)


def test_gem_part_stripe_bnneck_and_losses() -> None:
    """Validate GeM2d, PartStripePool, BNNeckHead, CenterLoss, and composite loss."""
    gem = GeM2d(p=3.0)
    assert gem(torch.rand(4, 8, 6, 6) + 0.1).shape == (4, 8)
    assert gem(torch.rand(4, 9, 8) + 0.1).shape == (4, 8)
    assert gem(torch.rand(4, 8)).shape == (4, 8)
    with pytest.raises(ValueError, match="GeM2d expects"):
        gem(torch.rand(4))

    pool = PartStripePool(num_stripes=3, embedding_dim=8, out_dim=12)
    assert pool(torch.rand(4, 8, 6, 6) + 0.1).shape == (4, 12)
    assert pool(torch.rand(4, 9, 8) + 0.1).shape == (4, 12)
    assert pool(torch.rand(4, 8)).shape == (4, 12)
    assert pool(torch.rand(4, 12)).shape == (4, 12)
    assert pool(torch.rand(4, 8, 1, 1) + 0.1).shape == (4, 12)
    with pytest.raises(ValueError, match="num_stripes"):
        PartStripePool(0, 8)
    with pytest.raises(ValueError, match="embedding_dim"):
        PartStripePool(2, 0)
    with pytest.raises(ValueError, match="PartStripePool expects"):
        pool(torch.rand(4))

    head = BNNeckHead(embedding_dim=16, num_classes=4, num_stripes=1, use_gem=True)
    assert head.bottleneck.bias.requires_grad is False
    x = torch.randn(4, 16, requires_grad=True)
    out = head(x)
    assert set(out.keys()) == {"metric_features", "bn_features", "logits"}
    assert out["logits"].shape == (4, 4)
    feat_norm = head.extract_features(x, normalize=True)
    assert torch.allclose(feat_norm.norm(dim=1), torch.ones(4), atol=1e-4)
    feat_raw = head.extract_features(x, normalize=False)
    assert feat_raw.shape == (4, 16)

    head_no_gem = BNNeckHead(
        embedding_dim=16, num_classes=4, num_stripes=1, use_gem=False
    )
    assert isinstance(head_no_gem.pool, nn.Identity)

    head_stripes = BNNeckHead(embedding_dim=16, num_classes=4, num_stripes=3)
    assert isinstance(head_stripes.pool, PartStripePool)

    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    center = CenterLoss(num_classes=4, embedding_dim=16)
    assert torch.isfinite(center(x, labels))

    loss_fn = CompositeReIDLoss(
        num_classes=4,
        embedding_dim=16,
        metric_loss_type="contrastive",
        center_weight=0.01,
    )
    total = loss_fn(out, labels)
    assert torch.isfinite(total)
    assert loss_fn.last_components["center_loss"] >= 0.0
    total.backward()
    assert x.grad is not None

    loss_no_center = CompositeReIDLoss(
        num_classes=4,
        embedding_dim=16,
        metric_loss_type="contrastive",
        center_weight=0.0,
    )
    assert loss_no_center.center_loss is None
    total2 = loss_no_center(head(torch.randn(4, 16)), labels)
    assert torch.isfinite(total2)
    assert loss_no_center.last_components["center_loss"] == 0.0


def test_car_dataset_make_and_vehicle_id_granularities(tmp_path: Path) -> None:
    """Validate 'make' and 'vehicle_id' class granularities in CarDataset."""
    df = _build_df(tmp_path / "imgs", with_vehicle_id=True)

    ds_make = CarDataset(
        df=df,
        views=["front"],
        class_granularity="make",
        min_images=2,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
    )
    assert ds_make.get_num_classes_for_training() == 2

    ds_vid = CarDataset(
        df=df,
        views=["front"],
        class_granularity="vehicle_id",
        min_images=2,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
    )
    assert ds_vid.get_num_classes_for_training() == 4

    df_no_vid = _build_df(tmp_path / "imgs2", with_vehicle_id=False)
    with pytest.raises(CarDatasetError, match="vehicle_id"):
        CarDataset(df=df_no_vid, views=["front"], class_granularity="vehicle_id")


def test_reid_dataset_splitting_metadata_and_errors(tmp_path: Path) -> None:
    """Validate ID-disjoint splitting, explicit splits, bbox, and metadata export."""
    img_dir = tmp_path / "reid_imgs"
    paths = _write_images(img_dir, count=12, size=36)
    rows: list[dict[str, Any]] = []
    for i, path in enumerate(paths):
        vid = f"V{i // 3}"
        cam = f"C{i % 3}"
        rows.append(
            {
                "vehicle_id": vid,
                "camera_id": cam,
                "image_path": path.name,
                "bbox": "[2, 2, 32, 32]" if i % 2 == 0 else "bad",
            }
        )
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "reid.csv"
    df.to_csv(csv_path, index=False)

    tf = create_standard_transform(
        size=(24, 24), grayscale=False, augment=False, augmentation_profile="standard"
    )
    loaders = create_reid_dataloaders(
        csv_path=csv_path,
        train_transform=tf,
        eval_transform=tf,
        data_root=img_dir,
        use_bbox=True,
        train_id_ratio=0.5,
        batch_size=2,
        pin_memory=False,
    )
    train_ids = set(loaders["train_dataset"].class_names)
    query_ids = set(loaders["query_dataset"].class_names)
    gallery_ids = set(loaders["gallery_dataset"].class_names)
    assert train_ids.isdisjoint(query_ids)
    assert train_ids.isdisjoint(gallery_ids)
    assert query_ids == gallery_ids

    sample = loaders["train_dataset"][0]
    assert set(sample.keys()) == {
        "images",
        "labels",
        "camera_id",
        "vehicle_id",
        "image_path",
    }
    saved = save_reid_metadata(loaders["query_dataset"], tmp_path / "meta", prefix="q_")
    assert saved["camera_ids"].exists()
    assert saved["labels"].exists()
    assert saved["split_metadata"].exists()

    # Explicit split column path
    df_explicit = df.copy()
    df_explicit["split"] = ["train"] * 6 + ["query"] * 3 + ["gallery"] * 3
    ds_explicit = VehicleReIDDataset(
        df=df_explicit, split="query", data_root=img_dir, transform=None
    )
    assert len(ds_explicit) == 3

    # Error paths
    with pytest.raises(ValueError, match="split must be"):
        VehicleReIDDataset(df=df, split="invalid")
    with pytest.raises(ValueError, match="Provide either"):
        VehicleReIDDataset(split="train")
    with pytest.raises(ValueError, match="missing required columns"):
        VehicleReIDDataset(df=pd.DataFrame({"vehicle_id": ["V0"]}), split="train")
    with pytest.raises(ValueError, match="At least 2 unique"):
        VehicleReIDDataset(df=df.iloc[:2], split="train")
    with pytest.raises(ValueError, match="is empty"):
        VehicleReIDDataset(
            df=df_explicit[df_explicit["split"] == "train"], split="query"
        )


def test_augmentation_profiles_and_invalid_profile() -> None:
    """Validate standard, detail_invariant, and reid_preserving transforms."""
    img = Image.fromarray(np.full((48, 48, 3), 120, dtype=np.uint8))
    for profile in ("standard", "detail_invariant", "reid_preserving"):
        tf = create_standard_transform(
            size=(32, 32),
            grayscale=False,
            augment=True,
            augmentation_profile=profile,
        )
        out = tf(img)
        assert out.shape == (3, 32, 32)

    with pytest.raises(ValueError, match="augmentation_profile"):
        TransformConfig(augmentation_profile="unknown")


def test_reid_bnneck_pipeline_and_invariance_loss(tmp_path: Path) -> None:
    """Run Stage 1 pipeline with BNNeck, CompositeReIDLoss, and invariance loss."""
    df = _build_df(tmp_path / "pipe_imgs", with_vehicle_id=True)
    cfg = TrainingConfig.from_dict(
        {
            "objective": "metric_learning",
            "model_type": "vision",
            "model_name": "tiny_cnn",
            "augmentation_profile": "reid_preserving",
            "invariance_loss_weight": 0.1,
            "use_bnneck": True,
            "reid_num_stripes": 1,
            "reid_id_weight": 1.0,
            "reid_metric_weight": 1.0,
            "reid_center_weight": 0.001,
            "reid_label_smoothing": 0.1,
            "finetune_criterion": "contrastive",
            "image_size": [24, 24],
            "grayscale": False,
            "augment": True,
            "batch_size": 4,
            "p_classes": 2,
            "k_samples": 2,
            "pin_memory": False,
            "finetune_epochs": 2,
            "warmup_epochs": 1,
            "use_early_stopping": False,
            "use_amp": False,
            "device": "cpu",
            "min_images": 2,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
        }
    ).to_dict()

    with patch(
        "src.models.vision_model.build_vision_backbone",
        return_value=_tiny_backbone(16),
    ):
        pipe = FineTuningPipeline(cfg, df, experiment_name="reid_unit")
        results = pipe.run_full_pipeline(output_dir=tmp_path / "reid_exp")

    assert (tmp_path / "reid_exp" / "finetuned_embeddings.npy").exists()
    assert results["finetuning"]["total_epochs"] == 2
    assert isinstance(pipe.model.head_layer, BNNeckHead)


def test_invariance_probe_and_cli(tmp_path: Path) -> None:
    """Validate perturbations, granularity hierarchy, probe JSON, and CLI."""
    rng = np.random.default_rng(7)
    imgs = [
        Image.fromarray(rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8))
        for _ in range(6)
    ]
    labels = np.array([0, 0, 0, 1, 1, 1])

    for name, fn in PERTURBATION_REGISTRY.items():
        perturbed = fn(imgs[0], rng)
        assert isinstance(perturbed, Image.Image), name
        assert perturbed.size == imgs[0].size

    def _mean_rgb_embed(batch: Any) -> np.ndarray:
        return np.stack(
            [np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in batch],
            axis=0,
        )

    inv = evaluate_perturbation_invariance(_mean_rgb_embed, imgs, labels, seed=333)
    assert set(inv["perturbations"].keys()) == set(PERTURBATION_REGISTRY.keys())
    with pytest.raises(ValueError, match="Unknown perturbation"):
        evaluate_perturbation_invariance(
            _mean_rgb_embed, imgs, labels, perturbations=["bogus"]
        )

    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.1, 0.0],
            [0.9, 0.15, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.95, 0.0],
            [0.15, 0.9, 0.0],
        ],
        dtype=np.float32,
    )
    samples = [
        {
            "make": "A" if i < 3 else "B",
            "type": "sedan" if i < 3 else "suv",
            "model": "M1" if i < 3 else "M2",
            "released_year": 2020 if i < 3 else 2021,
            "vehicle_id": f"V{i // 2}",
        }
        for i in range(6)
    ]
    hierarchy = evaluate_granularity_hierarchy(embs, samples)
    assert "make" in hierarchy
    assert "model+year" in hierarchy
    assert "vehicle_id" in hierarchy
    assert hierarchy["make"]["cosine_margin"] > 0.5

    with pytest.raises(ValueError, match="Metadata length"):
        evaluate_granularity_hierarchy(embs, samples[:2])

    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    np.save(exp_dir / "finetuned_embeddings.npy", embs)
    (exp_dir / "split_metadata.json").write_text(
        json.dumps({"samples": samples}), encoding="utf-8"
    )
    report = run_invariance_probe(exp_dir, phase="finetuned")
    assert Path(report["output_path"]).exists()

    cli_out = tmp_path / "cli_probe.json"
    code = report_main(
        [
            "invariance-probe",
            "--experiment-dir",
            str(exp_dir),
            "--levels",
            "make,model+year",
            "--output",
            str(cli_out),
        ]
    )
    assert code == 0
    assert cli_out.exists()

    with pytest.raises(FileNotFoundError):
        run_invariance_probe(exp_dir, phase="baseline")


def test_reid_yaml_configs_and_schema_validation() -> None:
    """Validate Re-ID YAML configs and TrainingConfig error checks."""
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_training_config(repo_root / "configs" / "training" / "reid_bnneck.yaml")
    validated = TrainingConfig.from_dict(cfg)
    assert validated.use_bnneck is True
    assert validated.augmentation_profile == "reid_preserving"

    hpo_cfg = load_hpo_config(repo_root / "configs" / "hpo" / "hpo_reid.yaml")
    assert hpo_cfg["stage"] == "stage1"

    schema = TrainingConfig.to_json_schema()
    assert schema["properties"]["augmentation_profile"]["enum"] == [
        "detail_invariant",
        "reid_preserving",
        "standard",
    ]

    with pytest.raises(ConfigError, match="augmentation_profile"):
        TrainingConfig.from_dict({"augmentation_profile": "invalid"})
    with pytest.raises(ConfigError, match="invariance_loss_weight"):
        TrainingConfig.from_dict({"invariance_loss_weight": -0.1})
    with pytest.raises(ConfigError, match="reid_num_stripes"):
        TrainingConfig.from_dict({"reid_num_stripes": 0})
    with pytest.raises(ConfigError, match="Re-ID loss weights"):
        TrainingConfig.from_dict({"reid_center_weight": -1.0})
    with pytest.raises(ConfigError, match="reid_label_smoothing"):
        TrainingConfig.from_dict({"reid_label_smoothing": 1.0})
