"""Reproducibility and run provenance utilities for the CompCars project.

Provides lazy-Torch seeding helpers for Python, NumPy, PyTorch, and DataLoader
workers, plus lightweight run-provenance metadata collection (package version,
git commit SHA, Python version, and platform).
"""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from src.config.defaults import DEFAULT_SEED

__all__ = [
    "collect_run_metadata",
    "make_dataloader_worker_init_fn",
    "make_torch_generator",
    "seed_everything",
]


def _get_torch_if_available() -> Any:
    """Return the ``torch`` module if already imported or importable."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        return torch_mod
    try:
        import torch

        return torch
    except ImportError:  # pragma: no cover
        return None


def seed_everything(
    seed: int = DEFAULT_SEED,
    *,
    deterministic: bool = False,
) -> int:
    """Seed Python, NumPy, and (when available) PyTorch random generators.

    Args:
        seed: Non-negative integer seed value.
        deterministic: When ``True``, enable deterministic cuDNN / PyTorch
            algorithm selection (with ``warn_only=True``).

    Returns:
        The applied seed integer.
    """
    resolved_seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(resolved_seed)
    random.seed(resolved_seed)
    np.random.seed(resolved_seed)

    torch_mod = _get_torch_if_available()
    if torch_mod is not None:
        torch_mod.manual_seed(resolved_seed)
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(resolved_seed)
        if deterministic:
            if hasattr(torch_mod.backends, "cudnn"):
                torch_mod.backends.cudnn.deterministic = True
                torch_mod.backends.cudnn.benchmark = False
            if hasattr(torch_mod, "use_deterministic_algorithms"):
                torch_mod.use_deterministic_algorithms(True, warn_only=True)

    return resolved_seed


def make_dataloader_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Create a ``DataLoader`` ``worker_init_fn`` derived from ``base_seed``.

    Args:
        base_seed: Base random seed combined with ``worker_id``.

    Returns:
        Callable suitable for ``torch.utils.data.DataLoader(worker_init_fn=...)``.
    """
    resolved_base = int(base_seed)

    def _init_worker(worker_id: int) -> None:
        worker_seed = (resolved_base + int(worker_id)) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch_mod = _get_torch_if_available()
        if torch_mod is not None:
            torch_mod.manual_seed(worker_seed)

    return _init_worker


def make_torch_generator(seed: int) -> Any:
    """Create a seeded ``torch.Generator`` for deterministic DataLoader shuffling.

    Args:
        seed: Integer seed value.

    Returns:
        Seeded ``torch.Generator`` instance.

    Raises:
        RuntimeError: If PyTorch is not installed in the current environment.
    """
    torch_mod = _get_torch_if_available()
    if torch_mod is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required to construct a torch.Generator.")
    generator = torch_mod.Generator()
    generator.manual_seed(int(seed))
    return generator


def _read_git_commit() -> str | None:
    """Return the short HEAD git commit SHA, or ``None`` if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode == 0:
            sha = result.stdout.strip()
            return sha or None
    except Exception:  # pragma: no cover
        return None
    return None


def collect_run_metadata() -> dict[str, Any]:
    """Collect lightweight run-provenance metadata for experiment outputs.

    Returns:
        Dictionary containing ``package_version``, ``git_commit``,
        ``python_version``, and ``platform``.
    """
    from src import __version__

    return {
        "package_version": __version__,
        "git_commit": _read_git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
