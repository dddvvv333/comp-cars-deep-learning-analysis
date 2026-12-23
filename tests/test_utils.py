"""Offline unit tests for ``src.utils`` (pure I/O and JSON helpers)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import src.utils as utils_pkg
from src.utils import (
    NumpyJSONEncoder,
    collect_run_metadata,
    convert_numpy_keys,
    load_embedding_array,
    make_dataloader_worker_init_fn,
    make_torch_generator,
    safe_json_dump,
    safe_json_dumps,
    seed_everything,
    to_numpy,
)


class TestIOAndJSONUtils:
    """Verify I/O, array conversion, and JSON serialization helpers."""

    @pytest.mark.unit
    def test_to_numpy(self) -> None:
        """``to_numpy`` handles PyTorch tensors and Python sequences."""
        arr_t = to_numpy(torch.tensor([1, 2, 3]), np.float32)
        arr_l = to_numpy([1, 2, 3], np.int32)
        assert arr_t.dtype == np.float32
        assert arr_l.dtype == np.int32

    @pytest.mark.unit
    def test_load_embedding_array(self, tmp_path: Path) -> None:
        """``load_embedding_array`` loads ``.npy`` and ``.pt`` matrices."""
        arr = np.arange(12, dtype=np.float32).reshape(4, 3)
        npy_path = tmp_path / "emb.npy"
        pt_path = tmp_path / "emb.pt"
        np.save(npy_path, arr)
        torch.save(torch.from_numpy(arr), pt_path)

        assert np.allclose(load_embedding_array(npy_path), arr)
        assert np.allclose(load_embedding_array(pt_path), arr)

        with pytest.raises(FileNotFoundError):
            load_embedding_array(tmp_path / "missing.npy")

        bad_ext = tmp_path / "emb.txt"
        bad_ext.write_text("oops", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            load_embedding_array(bad_ext)

        bad_ndim = tmp_path / "bad_ndim.npy"
        np.save(bad_ndim, np.arange(6, dtype=np.float32))
        with pytest.raises(ValueError, match="2-D"):
            load_embedding_array(bad_ndim)

    @pytest.mark.unit
    def test_json_encoder_and_helpers(self, tmp_path: Path) -> None:
        """Verify NumPy/PyTorch JSON encoding, key conversion, and file dump."""
        payload = {
            np.int64(1): {
                "int": np.int32(42),
                "float": np.float32(3.5),
                "arr": np.array([1, 2]),
                "small_t": torch.tensor([0.1, 0.2]),
                "large_t": torch.zeros(1001),
            },
            "list": [{np.int8(2): "nested"}],
        }
        dumped = safe_json_dumps(payload)
        parsed = json.loads(dumped)
        assert "1" in parsed
        assert parsed["1"]["int"] == 42
        assert "1001" in parsed["1"]["large_t"]
        assert parsed["list"][0]["2"] == "nested"

        out = tmp_path / "data.json"
        safe_json_dump(payload, out)
        assert out.exists()

        assert convert_numpy_keys("plain") == "plain"
        with pytest.raises(TypeError):
            json.dumps(object(), cls=NumpyJSONEncoder)

    @pytest.mark.unit
    def test_reproducibility_helpers(self) -> None:
        """``seed_everything``, worker init, generator, and metadata work."""
        import random

        from src.config.defaults import DEFAULT_SEED

        assert DEFAULT_SEED == 333
        assert seed_everything(333, deterministic=False) == 333
        a_py, a_np, a_t = random.random(), float(np.random.rand()), float(torch.rand(1))
        seed_everything(333, deterministic=True)
        b_py, b_np, b_t = random.random(), float(np.random.rand()), float(torch.rand(1))
        assert (a_py, a_np, a_t) == (b_py, b_np, b_t)

        init_fn = make_dataloader_worker_init_fn(333)
        init_fn(1)
        gen = make_torch_generator(333)
        assert isinstance(gen, torch.Generator)

        meta = collect_run_metadata()
        assert meta["package_version"] == "3.1.0"
        assert "python_version" in meta
        assert "platform" in meta

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "symbol",
        [
            "NumpyJSONEncoder",
            "collect_run_metadata",
            "convert_numpy_keys",
            "load_embedding_array",
            "make_dataloader_worker_init_fn",
            "make_torch_generator",
            "safe_json_dump",
            "safe_json_dumps",
            "seed_everything",
            "to_numpy",
        ],
    )
    def test_package_exports_and_boundary(self, symbol: str) -> None:
        """Only pure I/O and JSON helpers remain in ``src.utils``."""
        assert hasattr(utils_pkg, symbol)
        assert not hasattr(utils_pkg, "ClusteringAnalyzer")
        assert not hasattr(utils_pkg, "DimensionalityReducer")
        assert not hasattr(utils_pkg, "ClusterVisualizer")
        assert not hasattr(utils_pkg, "archive_directory_to_zip")

    @pytest.mark.unit
    def test_metric_logger_log_embeddings_with_fake_tb_writer(
        self, tmp_path: Path
    ) -> None:
        """Logs 2-D embeddings to TensorBoard projector when writer is available."""
        import numpy as np

        from src.utils.logging import MetricLogger

        recorded: list[dict[str, object]] = []

        class _FakeWriter:
            def add_embedding(
                self,
                mat: object,
                metadata: object = None,
                tag: str = "",
                global_step: int = 0,
            ) -> None:
                recorded.append(
                    {
                        "shape": getattr(mat, "shape", None),
                        "metadata": metadata,
                        "tag": tag,
                        "global_step": global_step,
                    }
                )

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        ml = MetricLogger(tmp_path / "metrics.jsonl", tensorboard_dir=tmp_path / "tb")
        ml._tb_writer = _FakeWriter()
        assert ml.log_embeddings(
            np.ones((3, 4), dtype=np.float32),
            metadata=["a", "b", "c"],
            tag="finetuned_embeddings",
            global_step=1,
        )
        assert recorded == [
            {
                "shape": (3, 4),
                "metadata": ["a", "b", "c"],
                "tag": "finetuned_embeddings",
                "global_step": 1,
            }
        ]
        assert ml.log_embeddings(np.zeros((0, 4)), tag="empty") is False
        ml.close()

        ml_disabled = MetricLogger(tmp_path / "metrics2.jsonl")
        assert ml_disabled.log_embeddings(np.ones((2, 2))) is False
