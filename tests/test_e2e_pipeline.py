"""End-to-end synthetic integration test chaining Stage 1 -> Stage 2 CLIs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import yaml
from PIL import Image

from scripts.pipeline import embeddings as embeddings_cli
from scripts.pipeline import finetuning as finetuning_cli
from src.data.dataframe_maker import DataFrameMaker
from src.models.backbone_factory import tv_models
from tests.conftest import DummyVisionBackbone


def _build_synthetic_compcars_tree(root: Path) -> Path:
    """Create a minimal valid CompCars dataset tree with real RGB JPEGs."""
    images_dir = root / "image"
    labels_dir = root / "label"
    misc_dir = root / "misc"
    misc_dir.mkdir(parents=True)

    (misc_dir / "attributes.txt").write_text(
        "model_id maximum_speed displacement door_number seat_number type\n"
        "1 200 2.0 4 5 1\n"
        "2 220 3.0 2 4 1\n",
        encoding="utf-8",
    )
    make_names = np.array([[np.array(["Toyota"])], [np.array(["Honda"])]], dtype=object)
    model_names = np.array(
        [[np.array(["Corolla"])], [np.array(["Civic"])]], dtype=object
    )
    scipy.io.savemat(
        misc_dir / "make_model_name.mat",
        {"make_names": make_names, "model_names": model_names},
    )
    scipy.io.savemat(
        misc_dir / "car_type.mat",
        {"types": np.array([["Sedan"]], dtype=object)},
    )

    rng = np.random.default_rng(333)
    for model_idx, base_color in ((1, (200, 40, 40)), (2, (40, 80, 200))):
        for img_idx in range(1, 16):
            img_path = (
                images_dir
                / str(model_idx)
                / str(model_idx)
                / "2022"
                / (f"{img_idx:03d}.jpg")
            )
            lbl_path = (
                labels_dir
                / str(model_idx)
                / str(model_idx)
                / "2022"
                / (f"{img_idx:03d}.txt")
            )
            img_path.parent.mkdir(parents=True, exist_ok=True)
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            noise = rng.integers(-20, 21, size=(32, 32, 3))
            arr = np.clip(np.array(base_color) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_path)
            lbl_path.write_text("1\n0\n2 2 30 30\n", encoding="utf-8")

    return root


@pytest.mark.integration
def test_end_to_end_stage1_to_stage2_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DataFrameMaker -> Stage 1 CLI -> Stage 2 CLI produces valid artifacts."""
    monkeypatch.setattr(
        tv_models,
        "get_model",
        lambda _name, weights=None: DummyVisionBackbone(feature_dim=8),
    )

    dataset_root = _build_synthetic_compcars_tree(tmp_path / "compcars")
    csv_path = tmp_path / "dataset.csv"
    maker = DataFrameMaker(dataset_root)
    maker.build_dataset(relative_paths=True)
    maker.save_dataset(csv_path)

    train_cfg_path = tmp_path / "train.yaml"
    train_cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_type": "vision",
                "model_name": "resnet18",
                "objective": "classification",
                "views": ["front"],
                "min_images": 2,
                "train_ratio": 0.4,
                "val_ratio": 0.4,
                "test_ratio": 0.2,
                "batch_size": 2,
                "num_workers": 0,
                "seed": 333,
                "image_size": [24, 24],
                "grayscale": False,
                "use_bbox": True,
                "augment": False,
                "finetune_epochs": 1,
                "warmup_epochs": 0,
                "use_scheduler": False,
                "use_early_stopping": False,
                "use_amp": False,
                "finetune_criterion": "CrossEntropyLoss",
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )

    experiments_root = tmp_path / "experiments"
    exp_name = "e2e_synthetic"
    rc1 = finetuning_cli.main(
        [
            "--config",
            str(train_cfg_path),
            "--dataset",
            str(csv_path),
            "--data-root",
            str(dataset_root),
            "--save-dir",
            str(experiments_root),
            "--experiment-name",
            exp_name,
            "--device",
            "cpu",
            "--log-format",
            "json",
        ]
    )
    assert rc1 == 0

    stage1_dir = experiments_root / exp_name
    for expected in (
        "config.json",
        "results.json",
        "baseline_embeddings.npy",
        "finetuned_embeddings.npy",
        "finetuned_test_embeddings.npy",
        "labels.npy",
        "test_labels.npy",
        "split_metadata.json",
        "test_split_metadata.json",
        "run.log",
        "events.jsonl",
        "metrics.jsonl",
        "checkpoints/latest_checkpoint.pth",
        "model.pth/vision_model.pth",
    ):
        assert (stage1_dir / expected).exists(), f"Missing Stage 1 artifact: {expected}"

    stage1_results = json.loads((stage1_dir / "results.json").read_text("utf-8"))
    assert stage1_results["provenance"]["package_version"] == "3.2.0"

    cluster_cfg_path = tmp_path / "clustering.yaml"
    cluster_cfg_path.write_text(
        yaml.safe_dump(
            {
                "seed": 333,
                "reducer_methods": ["pca"],
                "reducer_trials": 2,
                "clustering_methods": ["agglomerative"],
                "clustering_trials": 20,
                "generate_visualizations": True,
                "n_clusters_to_visualize": 2,
                "max_classes_per_cluster_viz": 4,
            }
        ),
        encoding="utf-8",
    )

    stage2_dir = tmp_path / "results" / exp_name
    rc2 = embeddings_cli.main(
        [
            "--config",
            str(cluster_cfg_path),
            "--dataset",
            str(tmp_path / "missing.csv"),
            "--experiment-dir",
            str(stage1_dir),
            "--output-dir",
            str(stage2_dir),
            "--log-format",
            "json",
        ]
    )
    assert rc2 == 0

    for expected in (
        "results.json",
        "config.json",
        "labels.npy",
        "baseline_embeddings.npy",
        "finetuned_embeddings.npy",
        "baseline_reduced_embeddings.npz",
        "baseline_cluster_labels.npz",
        "finetuned_reduced_embeddings.npz",
        "finetuned_cluster_labels.npz",
        "run.log",
        "events.jsonl",
        "metrics.jsonl",
    ):
        assert (stage2_dir / expected).exists(), f"Missing Stage 2 artifact: {expected}"

    stage2_results = json.loads((stage2_dir / "results.json").read_text("utf-8"))
    assert stage2_results["provenance"]["package_version"] == "3.2.0"
    assert isinstance(
        stage2_results["baseline_analysis"]["reduction"]["scores"]["pca"], float
    )
    ft_analysis = stage2_results["finetuned_analysis"]
    assert "test_evaluation" in ft_analysis
    assert "retrieval_evaluation" in ft_analysis
    assert "mAP" in ft_analysis["retrieval_evaluation"]
    assert "verification" in ft_analysis["retrieval_evaluation"]
    assert "topology_metrics" in ft_analysis["reduction"]
    metrics_events = [
        json.loads(line)
        for line in (stage2_dir / "metrics.jsonl").read_text("utf-8").splitlines()
    ]
    assert any(ev.get("event") == "summary" for ev in metrics_events)
