"""Shared publication-ready Matplotlib plotting primitives."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "annotate_bars",
    "apply_publication_style",
    "normalize_recall_pct",
    "save_figure",
]

PUBLICATION_RC_PARAMS: dict[str, Any] = {
    "figure.figsize": (12, 8),
    "font.size": 10,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
}


def apply_publication_style(style: str = "seaborn-v0_8-whitegrid") -> None:
    """Apply consistent publication-quality Matplotlib styling."""
    plt.style.use(style)
    plt.rcParams.update(PUBLICATION_RC_PARAMS)


def normalize_recall_pct(series: pd.Series) -> pd.Series:
    """Normalize recall values to percentages ``[0, 100]``.

    Values already strictly greater than ``1`` are preserved; fractional
    values in ``[0, 1]`` are scaled by ``100``.
    """
    return series.apply(
        lambda x: float(x) if x > 1 else float(x) * 100.0 if pd.notna(x) else np.nan
    )


def annotate_bars(
    ax: Any,
    bars: Iterable[Any],
    *,
    fmt: str = "{:.1f}%",
    fontsize: int = 9,
) -> None:
    """Add centered bold value labels above each bar in a bar container."""
    for bar in bars:
        height = bar.get_height()
        if pd.notna(height):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                fmt.format(height),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=fontsize,
            )


def save_figure(
    fig: Any,
    output_path: str | Path,
    *,
    dpi: int = 300,
    close: bool = True,
) -> Path:
    """Save a Matplotlib figure, creating parent directories as needed."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return dest
