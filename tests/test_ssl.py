"""Unit tests for Phase 3 self-supervised learning (SSL) modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.config.loader import load_training_config
from src.config.schemas import ConfigError, TrainingConfig
from src.data.ssl_transforms import (
    MultiCropSSLTransform,
    TwoViewSSLTransform,
    create_ssl_transform,
)
from src.data.unlabeled_dataset import (
    UnlabeledVehicleDataset,
    create_unlabeled_dataloader,
)
from src.hpo.search_space import load_hpo_config
from src.hpo.stage1_hpo import extract_stage1_objective
from src.models.backbone_factory import (
    BackboneFactoryError,
    BackboneResult,
    load_backbone_checkpoint,
)
from src.models.ssl_model import (
    SelfSupervisedVisionModel,
    SSLModelError,
    create_ssl_model,
)
from src.pipeline.fine_tuning_pipeline import FineTuningPipeline


class _TinyCNN(nn.Module):
    """Minimal fast CNN backbone returning [B, 16] features for any HxW >= 8."""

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


def _tiny_backbone_result(out_dim: int = 16) -> BackboneResult:
    return BackboneResult(
        module=_TinyCNN(out_dim),
        embedding_dim=out_dim,
        provider="tv",
        model_name="tiny_cnn",
        supports_spatial=False,
    )


def _write_synthetic_images(root: Path, count: int = 6, size: int = 48) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    rng = np.random.default_rng(42)
    for idx in range(count):
        arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        p = root / f"car_{idx}.jpg"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def _build_compcars_df(
    img_dir: Path, n_classes: int = 2, per_class: int = 6
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    paths = _write_synthetic_images(img_dir, count=n_classes * per_class, size=48)
    idx = 0
    for cls_idx in range(n_classes):
        for _sample_idx in range(per_class):
            rows.append(
                {
                    "image_name": paths[idx].name,
                    "image_path": str(paths[idx]),
                    "released_year": 2020 + cls_idx,
                    "viewpoint": "front",
                    "bbox": "[2, 2, 44, 44]",
                    "make": f"Make{cls_idx}",
                    "model": f"Model{cls_idx}",
                    "type": "sedan",
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_ssl_transforms_two_view_and_multicrop() -> None:
    """Validate two-view and multi-crop SSL transform outputs and errors."""
    img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))

    t_simclr = create_ssl_transform("simclr", image_size=(32, 32), grayscale=False)
    assert isinstance(t_simclr, TwoViewSSLTransform)
    v_sim = t_simclr(img)
    assert len(v_sim) == 2
    assert v_sim[0].shape == (3, 32, 32)
    assert v_sim[1].shape == (3, 32, 32)

    t_byol_gray = create_ssl_transform("byol", image_size=(32, 32), grayscale=True)
    v_byol = t_byol_gray(img)
    assert len(v_byol) == 2
    assert v_byol[0].shape == (3, 32, 32)

    t_dino = create_ssl_transform(
        "dino", image_size=(32, 32), grayscale=False, n_local_crops=3, local_size=16
    )
    assert isinstance(t_dino, MultiCropSSLTransform)
    crops = t_dino(img)
    assert len(crops) == 5
    assert crops[0].shape == (3, 32, 32)
    assert crops[1].shape == (3, 32, 32)
    assert crops[2].shape == (3, 16, 16)
    assert crops[4].shape == (3, 16, 16)

    with pytest.raises(ValueError, match="n_local_crops"):
        MultiCropSSLTransform(n_local_crops=0)
    with pytest.raises(ValueError, match="Unsupported SSL method"):
        create_ssl_transform("swav")


def test_unlabeled_dataset_sources_and_errors(tmp_path: Path) -> None:
    """Validate unlabeled dataset loading across directory, paths, CSV, and DF."""
    img_dir = tmp_path / "imgs"
    paths = _write_synthetic_images(img_dir, count=4, size=40)
    (img_dir / "ignore.txt").write_text("not an image", encoding="utf-8")

    # Directory discovery
    ds_dir = UnlabeledVehicleDataset(image_dir=img_dir)
    assert len(ds_dir) == 4
    assert isinstance(ds_dir[0], Image.Image)

    # Explicit image paths with data_root
    rel_paths = [p.name for p in paths]
    ds_paths = UnlabeledVehicleDataset(
        image_paths=rel_paths,
        data_root=img_dir,
        transform=TwoViewSSLTransform(image_size=(24, 24), blur_p=0.0),
    )
    sample = ds_paths[0]
    assert len(sample) == 2 and sample[0].shape == (3, 24, 24)

    # CSV & DataFrame with valid/invalid/missing bbox
    csv_path = tmp_path / "unlabeled.csv"
    df = pd.DataFrame(
        {
            "image_path": [p.name for p in paths],
            "bbox": ["[2, 2, 30, 30]", "bad_bbox", [0, 0, 10], float("nan")],
        }
    )
    df.to_csv(csv_path, index=False)
    ds_csv = UnlabeledVehicleDataset(
        csv_path=csv_path,
        data_root=img_dir,
        use_bbox=True,
    )
    assert ds_csv[0].size == (28, 28)
    assert ds_csv[1].size == (40, 40)
    assert ds_csv[2].size == (40, 40)
    assert ds_csv[3].size == (40, 40)

    df_bad_types = pd.DataFrame(
        {"image_path": [str(paths[0])], "bbox": [["x", "y", "z", "w"]]}
    )
    ds_bad_bbox = UnlabeledVehicleDataset(df=df_bad_types, use_bbox=True)
    assert ds_bad_bbox[0].size == (40, 40)

    # Error paths
    with pytest.raises(ValueError, match="Provide at least one"):
        UnlabeledVehicleDataset()
    with pytest.raises(ValueError, match="does not exist"):
        UnlabeledVehicleDataset(image_dir=tmp_path / "missing")
    with pytest.raises(ValueError, match="image_path"):
        UnlabeledVehicleDataset(df=pd.DataFrame({"foo": [1]}))
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No unlabeled images"):
        UnlabeledVehicleDataset(image_dir=empty_dir)

    loader = create_unlabeled_dataloader(
        image_dir=img_dir,
        transform=TwoViewSSLTransform(image_size=(24, 24)),
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    batch = next(iter(loader))
    assert len(batch) == 2 and batch[0].shape == (2, 3, 24, 24)


@pytest.mark.parametrize("method", ["simclr", "byol", "dino"])
def test_ssl_model_training_checkpoint_resume_and_export(
    tmp_path: Path, method: str
) -> None:
    """Train, resume, export, reload, and extract embeddings for each SSL method."""
    img_dir = tmp_path / f"imgs_{method}"
    _write_synthetic_images(img_dir, count=4, size=40)
    transform = create_ssl_transform(
        method,
        image_size=(24, 24),
        n_local_crops=2,
        local_size=12,
    )
    loader = create_unlabeled_dataloader(
        image_dir=img_dir,
        transform=transform,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )

    model = create_ssl_model(
        model_name="tiny_cnn",
        ssl_method=method,
        device="cpu",
        proj_dim=8,
        hidden_dim=16,
        out_dim=12,
        backbone_override=_tiny_backbone_result(16),
    )

    ema_before = (
        model.target_backbone.net[0].weight.detach().clone()
        if model.target_backbone is not None
        else None
    )
    center_before = model.center.detach().clone() if method == "dino" else None

    ckpt_dir = tmp_path / f"ckpt_{method}"
    seen_epochs: list[int] = []
    history = model.train_ssl(
        loader,
        epochs=2,
        lr=1e-3,
        warmup_epochs=1,
        checkpoint_dir=ckpt_dir,
        epoch_callback=lambda ep, _m: seen_epochs.append(ep),
    )
    assert history["ssl_method"] == method
    assert len(history["train_loss"]) == 2
    assert all(np.isfinite(loss) for loss in history["train_loss"])
    assert seen_epochs == [0, 1]
    assert (ckpt_dir / "latest_ssl_checkpoint.pth").exists()

    if ema_before is not None and model.target_backbone is not None:
        assert not torch.allclose(
            ema_before, model.target_backbone.net[0].weight.detach()
        )
    if center_before is not None:
        assert not torch.allclose(center_before, model.center.detach())

    # Resume for 1 additional epoch
    resumed = model.train_ssl(
        loader,
        epochs=3,
        lr=1e-3,
        warmup_epochs=1,
        checkpoint_dir=ckpt_dir,
        resume_from="auto",
    )
    assert len(resumed["train_loss"]) == 3

    # Save & reload backbone checkpoint
    backbone_path = model.save_backbone(tmp_path / f"{method}_backbone.pth")
    fresh = _TinyCNN(16)
    info = load_backbone_checkpoint(fresh, backbone_path, strict=True)
    assert info["ssl_method"] == method
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []

    # Embedding extraction: single-view, tuple, and multi-view CompCars batches
    x = torch.randn(4, 3, 24, 24)
    labels = torch.zeros(4, dtype=torch.long)
    emb_single = model.extract_embeddings(DataLoader(TensorDataset(x), batch_size=2))
    assert emb_single.shape == (4, 16)
    emb_tuple = model.extract_embeddings(
        DataLoader(TensorDataset(x, labels), batch_size=2)
    )
    assert emb_tuple.shape == (4, 16)
    mv_loader = [([x[:2], x[2:]], labels[:2])]
    emb_mv = model.extract_embeddings(mv_loader)  # type: ignore[arg-type]
    assert emb_mv.shape == (2, 16)
    emb_bare = model.extract_embeddings([x[:2]])  # type: ignore[arg-type]
    assert emb_bare.shape == (2, 16)
    emb_dict_5d = model.extract_embeddings(
        [{"images": torch.randn(2, 2, 3, 24, 24)}]
    )  # type: ignore[arg-type]
    assert emb_dict_5d.shape == (2, 16)


def test_ssl_model_validation_errors_and_pruning(tmp_path: Path) -> None:
    """Validate SSL constructor checks, batch errors, and TrialPruned propagation."""
    with pytest.raises(ValueError, match="Unsupported ssl_method"):
        SelfSupervisedVisionModel(
            "tiny", ssl_method="invalid", backbone_override=_tiny_backbone_result()
        )
    with pytest.raises(ValueError, match="proj_dim"):
        SelfSupervisedVisionModel(
            "tiny", proj_dim=0, backbone_override=_tiny_backbone_result()
        )
    with pytest.raises(ValueError, match="temperature"):
        SelfSupervisedVisionModel(
            "tiny", temperature=0.0, backbone_override=_tiny_backbone_result()
        )
    with pytest.raises(ValueError, match="ema_momentum"):
        SelfSupervisedVisionModel(
            "tiny", ema_momentum=1.0, backbone_override=_tiny_backbone_result()
        )
    with pytest.raises(ValueError, match="center_momentum"):
        SelfSupervisedVisionModel(
            "tiny", center_momentum=1.0, backbone_override=_tiny_backbone_result()
        )

    model = create_ssl_model(
        "tiny",
        ssl_method="simclr",
        device="cpu",
        proj_dim=8,
        hidden_dim=16,
        backbone_override=_tiny_backbone_result(),
    )
    # SimCLR single-sample batch loss fallback
    loss_b1 = model._simclr_loss(torch.randn(1, 8), torch.randn(1, 8))
    assert torch.isfinite(loss_b1)

    with pytest.raises(ValueError, match="epochs must be > 0"):
        model.train_ssl([], epochs=0)  # type: ignore[arg-type]
    with pytest.raises(SSLModelError, match="Resume checkpoint not found"):
        model.train_ssl([], epochs=1, resume_from=tmp_path / "nope.pth")  # type: ignore[arg-type]
    with pytest.raises(SSLModelError, match="at least 2 view tensors"):
        model._compute_batch_loss(torch.randn(2, 3, 16, 16))
    with pytest.raises(SSLModelError, match="Unsupported batch"):
        model.extract_embeddings(["bad"])  # type: ignore[arg-type]
    with pytest.raises(SSLModelError, match="Unsupported batch"):
        model.extract_embeddings([(123, 456)])  # type: ignore[arg-type]
    assert model.extract_embeddings([]).shape == (0, 16)  # type: ignore[arg-type]

    # Optuna TrialPruned must propagate cleanly
    x1 = torch.randn(2, 3, 24, 24)
    x2 = torch.randn(2, 3, 24, 24)

    def _prune(_ep: int, _m: dict[str, float]) -> None:
        raise optuna.TrialPruned()

    with pytest.raises(optuna.TrialPruned):
        model.train_ssl([[x1, x2]], epochs=2, epoch_callback=_prune)  # type: ignore[arg-type]


def test_load_backbone_checkpoint_raw_and_errors(tmp_path: Path) -> None:
    """Validate raw state dicts, partial mismatch warnings, and load errors."""
    model = _TinyCNN(16)
    raw_path = tmp_path / "raw.pth"
    torch.save(model.state_dict(), raw_path)
    target = _TinyCNN(16)
    info = load_backbone_checkpoint(target, raw_path, strict=True)
    assert info["missing_keys"] == [] and info["ssl_method"] is None

    # Mismatch warning path
    partial_path = tmp_path / "partial.pth"
    state = dict(model.state_dict())
    state["extra_key"] = torch.zeros(1)
    state.pop("net.4.bias")
    torch.save(state, partial_path)
    info_partial = load_backbone_checkpoint(target, partial_path, strict=False)
    assert "net.4.bias" in info_partial["missing_keys"]
    assert "extra_key" in info_partial["unexpected_keys"]

    with pytest.raises(FileNotFoundError):
        load_backbone_checkpoint(target, tmp_path / "missing.pth")

    not_dict = tmp_path / "list.pth"
    torch.save([1, 2, 3], not_dict)
    with pytest.raises(BackboneFactoryError, match="Expected dict"):
        load_backbone_checkpoint(target, not_dict)

    bad_state = tmp_path / "bad_state.pth"
    torch.save({"backbone_state_dict": "invalid"}, bad_state)
    with pytest.raises(BackboneFactoryError, match="Invalid"):
        load_backbone_checkpoint(target, bad_state)


def test_ssl_pipeline_and_warmstart_transfer(tmp_path: Path) -> None:
    """Run end-to-end SSL pipeline and warm-start a supervised vision model."""
    img_dir = tmp_path / "dataset_imgs"
    df = _build_compcars_df(img_dir, n_classes=2, per_class=6)
    ssl_out = tmp_path / "ssl_exp"

    ssl_cfg = TrainingConfig.from_dict(
        {
            "objective": "ssl",
            "ssl_method": "byol",
            "model_type": "vision",
            "model_name": "tiny_cnn",
            "image_size": [24, 24],
            "grayscale": False,
            "use_bbox": True,
            "batch_size": 2,
            "pin_memory": False,
            "finetune_epochs": 2,
            "warmup_epochs": 1,
            "use_amp": False,
            "device": "cpu",
            "min_images": 2,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "ssl_proj_dim": 8,
            "ssl_hidden_dim": 16,
        }
    ).to_dict()

    with patch(
        "src.models.ssl_model.build_vision_backbone",
        return_value=_tiny_backbone_result(16),
    ):
        pipe = FineTuningPipeline(ssl_cfg, df, experiment_name="ssl_unit")
        results = pipe.run_full_pipeline(output_dir=ssl_out)

    assert (ssl_out / "ssl_backbone.pth").exists()
    assert (ssl_out / "results.json").exists()
    assert (ssl_out / "finetuned_embeddings.npy").exists()
    assert (ssl_out / "finetuned_test_embeddings.npy").exists()
    assert results["summary"]["objective"] == "ssl"
    assert results["summary"]["ssl_method"] == "byol"

    # Warm-start a supervised Stage 1 model from ssl_backbone.pth
    sup_cfg = TrainingConfig.from_dict(
        {
            "objective": "metric_learning",
            "model_type": "vision",
            "model_name": "tiny_cnn",
            "pretrained_checkpoint": str(ssl_out / "ssl_backbone.pth"),
            "image_size": [24, 24],
            "grayscale": False,
            "batch_size": 4,
            "p_classes": 2,
            "k_samples": 2,
            "pin_memory": False,
            "finetune_epochs": 1,
            "device": "cpu",
            "min_images": 2,
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
        }
    ).to_dict()
    with patch(
        "src.models.vision_model.build_vision_backbone",
        return_value=_tiny_backbone_result(16),
    ):
        sup_pipe = FineTuningPipeline(sup_cfg, df, experiment_name="sup_warmstart")
        sup_pipe.create_dataset()
        sup_pipe.create_model()

    assert "pretrained_checkpoint" in sup_pipe.results
    assert sup_pipe.results["pretrained_checkpoint"]["ssl_method"] == "byol"


def test_ssl_yaml_configs_and_schema_validation() -> None:
    """Validate all SSL YAML configs and TrainingConfig schema guards."""
    repo_root = Path(__file__).resolve().parent.parent
    for name in ("ssl_simclr.yaml", "ssl_byol.yaml", "ssl_dino.yaml"):
        cfg_dict = load_training_config(repo_root / "configs" / "training" / name)
        validated = TrainingConfig.from_dict(cfg_dict)
        assert validated.objective == "ssl"

    hpo_cfg = load_hpo_config(repo_root / "configs" / "hpo" / "hpo_ssl.yaml")
    assert hpo_cfg["objective_metric"] == "train_loss"
    assert extract_stage1_objective({"train_loss": 1.25}, "train_loss") == 1.25

    schema = TrainingConfig.to_json_schema()
    assert schema["properties"]["ssl_method"]["enum"] == ["byol", "dino", "simclr"]

    with pytest.raises(ConfigError, match="ssl_method"):
        TrainingConfig.from_dict({"ssl_method": "barlow"})
    with pytest.raises(ConfigError, match="ssl_proj_dim"):
        TrainingConfig.from_dict({"ssl_proj_dim": 0})
    with pytest.raises(ConfigError, match="ssl_temperature"):
        TrainingConfig.from_dict({"ssl_temperature": -1.0})
    with pytest.raises(ConfigError, match="ssl_ema_momentum"):
        TrainingConfig.from_dict({"ssl_ema_momentum": 1.0})
    with pytest.raises(ConfigError, match="ssl_center_momentum"):
        TrainingConfig.from_dict({"ssl_center_momentum": 1.0})
    with pytest.raises(ConfigError, match="ssl_local_crops"):
        TrainingConfig.from_dict({"ssl_local_crops": 0})
    with pytest.raises(ConfigError, match="ssl_local_size"):
        TrainingConfig.from_dict({"ssl_local_size": 0})

    # Ensure YAML dump round-trip works for hpo_ssl.yaml base_config
    raw_hpo = yaml.safe_load(
        (repo_root / "configs" / "hpo" / "hpo_ssl.yaml").read_text(encoding="utf-8")
    )
    TrainingConfig.from_dict(raw_hpo["base_config"])
