"""Cluster visualization utilities for embedding analysis.

Provides row-based cluster image grids with per-cluster legend panels,
supporting both pure and mixed clusters.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

if (
    not os.environ.get("MPLBACKEND")
    and os.name != "nt"
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import image as mpimg

from src.utils.io_utils import to_numpy
from src.utils.logging import get_logger

__all__ = ["ClusterVisualizer"]

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ClusterVisualizer:
    """Visualizer for clustering results on image embeddings.

    Attributes:
        embeddings: Embedding array of shape ``(N, D)``.
        cluster_labels: Cluster assignment array of shape ``(N,)``.
        true_labels: Ground-truth label array of shape ``(N,)``.
        val_samples: Validation sample entries containing paths or images.
        label_encoder: Fitted label encoder supplying class names.
        seed: Random seed for reproducible image selection.
        cluster_analysis: Per-cluster purity and diversity statistics.
        class_cluster_map: Mapping from class ID to cluster membership stats.
        model_names: Class name array from ``label_encoder.classes_``.
    """

    _PALETTE: dict[str, Any] = {
        "primary_colour": "#2150E0",
        "secondary_colour": ["#4C6DE2", "#90A7F3"],
        "background": "#F5F5F5",
        "line": "#E6E6E6",
        "title": "#171B21",
        "axes": "#313131",
        "subtitle": "#4F4F4F",
    }

    def __init__(
        self,
        embeddings: Any,
        cluster_labels: Any,
        true_labels: Any,
        val_samples: Any,
        label_encoder: Any,
        seed: int,
    ) -> None:
        """Initialize the cluster visualizer.

        Args:
            embeddings: Embeddings tensor or array.
            cluster_labels: Cluster label tensor or array.
            true_labels: Ground-truth label tensor or array.
            val_samples: Sequence of validation samples or path tuples.
            label_encoder: Label encoder with a ``classes_`` attribute.
            seed: Random seed for reproducibility.
        """
        self.embeddings = to_numpy(embeddings, np.float32)
        self.cluster_labels = to_numpy(cluster_labels, np.int32)
        self.true_labels = to_numpy(true_labels, np.int32)
        self.val_samples = val_samples
        self.label_encoder = label_encoder
        self.seed = int(seed)
        self.cluster_analysis = self._analyze_cluster_purity()
        self.model_names: np.ndarray = np.asarray(
            label_encoder.classes_
            if hasattr(label_encoder, "classes_")
            else label_encoder
        )

        logger.info(
            f"ClusterVisualizer initialized: {len(self.embeddings)} embeddings, "
            f"{len(np.unique(self.cluster_labels))} clusters"
        )

    def _analyze_cluster_purity(self) -> dict[int, dict[str, Any]]:
        """Analyze purity statistics for every non-noise cluster.

        Returns:
            Mapping from cluster ID to per-cluster statistics.
        """
        unique_clusters = np.unique(self.cluster_labels)
        cluster_info: dict[int, dict[str, Any]] = {}

        for cluster_id in unique_clusters:
            if cluster_id == -1:
                continue

            mask = self.cluster_labels == cluster_id
            cluster_true_labels = self.true_labels[mask]
            if len(cluster_true_labels) == 0:
                continue

            unique_models = np.unique(cluster_true_labels)
            model_counts = pd.Series(cluster_true_labels).value_counts()

            cluster_size = int(np.sum(mask))
            most_common_count = int(model_counts.iloc[0])
            purity = float(most_common_count / cluster_size)
            probs = model_counts / cluster_size

            cluster_info[int(cluster_id)] = {
                "size": cluster_size,
                "n_unique_models": int(len(unique_models)),
                "most_common_model": int(model_counts.index[0]),
                "most_common_count": most_common_count,
                "purity": purity,
                "diversity_index": 1.0 - purity,
                "entropy": float(-np.sum(probs * np.log2(probs + 1e-8))),
                "model_distribution": model_counts.to_dict(),
                "is_pure": len(unique_models) == 1,
                "is_mixed": len(unique_models) > 1,
                "is_dominant": purity >= 0.8,
            }

        class_cluster_map: dict[int, dict[str, Any]] = {}
        for cls in np.unique(self.true_labels):
            cls_mask = self.true_labels == cls
            clusters_for_class = [
                int(c) for c in np.unique(self.cluster_labels[cls_mask]) if int(c) != -1
            ]
            pure_ids = [
                c
                for c in clusters_for_class
                if cluster_info.get(c, {}).get("is_pure", False)
            ]
            mixed_ids = [
                c
                for c in clusters_for_class
                if cluster_info.get(c, {}).get("is_mixed", False)
            ]
            class_cluster_map[int(cls)] = {
                "clusters": clusters_for_class,
                "n_clusters": len(clusters_for_class),
                "n_pure_clusters": len(pure_ids),
                "n_mixed_clusters": len(mixed_ids),
                "pure_cluster_ids": pure_ids,
                "mixed_cluster_ids": mixed_ids,
            }

        self.class_cluster_map = class_cluster_map
        n_pure = sum(1 for info in cluster_info.values() if info["is_pure"])
        n_mixed = sum(1 for info in cluster_info.values() if info["is_mixed"])
        logger.info(
            f"Clusters analyzed: {len(cluster_info)} ({n_pure} pure, {n_mixed} mixed)"
        )
        return cluster_info

    def _get_cluster_legend_text(
        self,
        cluster_info: dict[str, Any],
        all_indices: list[int],
        is_pure: bool,
    ) -> str:
        """Build legend text for a cluster row.

        Args:
            cluster_info: Statistics dictionary for this cluster.
            all_indices: Indices of all samples in the cluster.
            is_pure: Whether the cluster is pure.

        Returns:
            Human-readable legend string.
        """
        if is_pure:
            model_label = cluster_info["most_common_model"]
            model_name = str(self.model_names[model_label]).replace("_", " ")
            return f"{model_name} - {len(all_indices)} images"

        model_dist = cluster_info.get("model_distribution", {})
        if not model_dist:
            return f"Mixed cluster - {len(all_indices)} images"

        model_names = [
            str(self.model_names[label]).replace("_", " ") for label in model_dist
        ]
        counts = [str(count) for count in model_dist.values()]
        return f"{', '.join(model_names)} - {', '.join(counts)} images"

    def _to_numpy_image(self, img: Any) -> np.ndarray | None:
        """Convert various image formats to a float32 HxWxC NumPy array.

        Args:
            img: Tensor, PIL image, or array-like image object.

        Returns:
            Normalized HxWxC NumPy array, or ``None`` on conversion failure.
        """
        try:
            if hasattr(img, "numpy"):
                if len(img.shape) == 3 and img.shape[0] in (1, 3):
                    img_np = np.asarray(img.permute(1, 2, 0).numpy())
                    if img_np.min() < 0:
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_np = img_np * std + mean
                    img_np = np.clip(img_np, 0, 1)
                else:
                    img_np = np.asarray(img.numpy())
                    if img_np.max() > 1.0:
                        img_np = img_np / 255.0
            elif hasattr(img, "convert"):
                img_np = np.array(img.convert("RGB"))
                if img_np.max() > 1.0:
                    img_np = img_np / 255.0
            else:
                img_np = np.array(img)
                if img_np.max() > 1.0:
                    img_np = img_np / 255.0

            if (
                len(img_np.shape) == 3
                and img_np.shape[0] in (1, 3)
                and img_np.shape[0] < img_np.shape[1]
            ):
                img_np = np.transpose(img_np, (1, 2, 0))

            return img_np
        except Exception as exc:
            logger.warning(f"Error converting image: {exc}")
            return None

    def _load_image_from_path(self, image_path: str) -> np.ndarray | None:
        """Load an image array from a file path.

        Args:
            image_path: Absolute or repository-relative image path.

        Returns:
            Image NumPy array, or ``None`` if loading fails.
        """
        try:
            img_path = Path(image_path)
            if not img_path.is_absolute():
                repo_relative = PROJECT_ROOT / image_path
                img_path = (
                    repo_relative if repo_relative.exists() else Path.cwd() / image_path
                )
            image: np.ndarray = mpimg.imread(img_path)
            return image
        except Exception as exc:
            logger.warning(f"Error loading image from {image_path}: {exc}")
            return None

    def _setup_figure_style(self, fig: plt.Figure) -> None:
        """Apply background palette style to the figure.

        Args:
            fig: Matplotlib figure instance.
        """
        fig.patch.set_facecolor(self._PALETTE["background"])

    def _create_grid_axes(
        self,
        fig: plt.Figure,
        n_rows: int,
        n_cols: int,
    ) -> list[list[Any]]:
        """Create a grid of axes with hidden ticks and borders.

        Args:
            fig: Matplotlib figure instance.
            n_rows: Number of grid rows.
            n_cols: Number of grid columns.

        Returns:
            2-D list of matplotlib Axes objects.
        """
        gs = plt.GridSpec(
            n_rows,
            n_cols,
            figure=fig,
            wspace=0.05,
            hspace=0.25,
            left=0.05,
            right=0.72,
            top=0.92,
            bottom=0.05,
        )
        axes = [
            [fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_rows)
        ]
        for r in range(n_rows):
            for c in range(n_cols):
                axes[r][c].axis("off")
        return axes

    def _compute_indices_for_pure_cluster(
        self,
        cluster_id: int,
        max_display: int = 5,
    ) -> list[int]:
        """Select up to ``max_display`` sample indices from a pure cluster.

        Args:
            cluster_id: Cluster identifier.
            max_display: Maximum number of sample indices to select.

        Returns:
            List of selected global sample indices.
        """
        cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
        if len(cluster_indices) == 0:
            return []
        if len(cluster_indices) <= max_display:
            return [int(i) for i in cluster_indices]

        rng = np.random.default_rng(self.seed + int(cluster_id))
        selected = rng.choice(cluster_indices, max_display, replace=False)
        return [int(i) for i in selected]

    def _compute_indices_for_mixed_cluster(
        self,
        cluster_id: int,
    ) -> list[tuple[int, int]]:
        """Select one random sample per distinct class from a mixed cluster.

        Args:
            cluster_id: Cluster identifier.

        Returns:
            List of ``(global_index, model_label)`` tuples.
        """
        cluster_mask = self.cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        if len(cluster_indices) == 0:
            return []

        cluster_true_labels = self.true_labels[cluster_mask]
        samples: list[tuple[int, int]] = []
        for model_label in np.unique(cluster_true_labels):
            local_positions = np.where(cluster_true_labels == model_label)[0]
            if len(local_positions) == 0:
                continue
            rng = np.random.default_rng(self.seed + int(model_label) + int(cluster_id))
            sel_local = int(rng.choice(local_positions))
            samples.append((int(cluster_indices[sel_local]), int(model_label)))
        return samples

    def _load_sample_image(self, global_idx: int) -> np.ndarray | None:
        """Load the display image for a validation sample index.

        Args:
            global_idx: Index into ``self.val_samples``.

        Returns:
            Image array or ``None`` if unavailable.
        """
        img_np: np.ndarray | None = None
        try:
            sample = self.val_samples[global_idx]
            images = None

            if isinstance(sample, dict):
                images = sample.get("images")
            elif hasattr(sample, "images"):
                images = sample.images
            elif isinstance(sample, str):
                img_np = self._load_image_from_path(sample)
            elif isinstance(sample, (tuple, list)):
                if len(sample) >= 2:
                    image_paths = sample[1]
                    if isinstance(image_paths, (list, tuple)) and len(image_paths) > 0:
                        img_np = self._load_image_from_path(image_paths[0])
                    elif isinstance(image_paths, str):
                        img_np = self._load_image_from_path(image_paths)
                elif len(sample) == 1 and isinstance(sample[0], str):
                    img_np = self._load_image_from_path(sample[0])

            if img_np is None and images is not None:
                img = images[0] if isinstance(images, list) else images
                img_np = self._to_numpy_image(img)
        except Exception as exc:
            logger.debug(f"val_samples load failed: {exc}")
        return img_np

    def _plot_clusters_row(
        self,
        clusters: list[tuple[int, dict[str, Any]]],
        indices_per_cluster: list[list[Any]],
        all_indices_per_cluster: list[list[int]],
        fig_title: str,
        is_pure: bool = False,
        save_mode: bool = False,
    ) -> plt.Figure | None:
        """Render clusters in a row-based layout with a legend panel.

        Args:
            clusters: List of ``(cluster_id, cluster_info)`` tuples.
            indices_per_cluster: Sample entries to display per cluster.
            all_indices_per_cluster: All sample indices per cluster for legends.
            fig_title: Main figure title.
            is_pure: Whether clusters are pure.
            save_mode: If ``True``, suppress ``plt.show()``.

        Returns:
            Generated matplotlib Figure, or ``None`` when nothing to plot.
        """
        if not clusters:
            logger.warning("No clusters to display")
            return None

        n_rows = len(clusters)
        n_cols = max((len(lst) for lst in indices_per_cluster), default=0)
        if n_cols == 0:
            logger.warning("No images to display")
            return None

        fig_width = max(14, n_cols * 2.2)
        fig_height = max(8, n_rows * 1.8)
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=100)
        self._setup_figure_style(fig)
        axes = self._create_grid_axes(fig, n_rows, n_cols)

        fig.suptitle(
            fig_title,
            fontsize=18,
            fontweight="bold",
            y=0.97,
            color=self._PALETTE["title"],
        )

        images_loaded = 0
        total_attempts = 0

        for r, (cid, _info) in enumerate(clusters):
            for c, entry in enumerate(indices_per_cluster[r]):
                total_attempts += 1
                try:
                    global_idx = (
                        int(entry[0]) if isinstance(entry, tuple) else int(entry)
                    )
                    img_np = self._load_sample_image(global_idx)

                    if img_np is None:
                        axes[r][c].text(
                            0.5,
                            0.5,
                            "X",
                            ha="center",
                            va="center",
                            fontsize=20,
                            color="red",
                        )
                        axes[r][c].set_xlim([0, 1])
                        axes[r][c].set_ylim([0, 1])
                    else:
                        axes[r][c].imshow(img_np)
                        images_loaded += 1
                        for spine in axes[r][c].spines.values():
                            spine.set_visible(True)
                            spine.set_edgecolor(self._PALETTE["line"])
                            spine.set_linewidth(0.5)
                except Exception as exc:
                    logger.warning(
                        f"Error displaying image for cluster {cid} position {c}: {exc}"
                    )
                    axes[r][c].text(
                        0.5,
                        0.5,
                        "X",
                        ha="center",
                        va="center",
                        fontsize=20,
                        color="red",
                    )

        for r in range(n_rows - 1):
            y_pos = 0.92 - ((r + 1) * (0.87 / n_rows))
            line = plt.Line2D(
                [0.05, 0.72],
                [y_pos, y_pos],
                transform=fig.transFigure,
                color=self._PALETTE["line"],
                linewidth=1.5,
                linestyle="--",
                alpha=0.7,
                zorder=3,
            )
            fig.add_artist(line)

        legend_box = plt.Rectangle(
            (0.74, 0.05),
            0.24,
            0.87,
            fill=True,
            facecolor="white",
            edgecolor=self._PALETTE["title"],
            linewidth=2,
            transform=fig.transFigure,
            zorder=1,
        )
        fig.patches.append(legend_box)

        fig.text(
            0.86,
            0.94,
            "CLUSTER INFORMATION",
            fontsize=11,
            fontweight="bold",
            va="center",
            ha="center",
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": self._PALETTE["secondary_colour"][0],
                "edgecolor": self._PALETTE["title"],
                "linewidth": 1.5,
            },
            color=self._PALETTE["title"],
            transform=fig.transFigure,
            zorder=2,
        )

        wrapper = textwrap.TextWrapper(width=28)
        row_height = 0.9 / n_rows
        for r, (cid, info) in enumerate(clusters):
            legend_text = self._get_cluster_legend_text(
                info, all_indices_per_cluster[r], is_pure
            )
            y_pos = 0.9 - (r * row_height)
            fig.text(
                0.755,
                y_pos,
                f"Cluster {cid}:",
                fontsize=9,
                fontweight="bold",
                va="top",
                ha="left",
                color=self._PALETTE["title"],
                transform=fig.transFigure,
                zorder=2,
            )
            fig.text(
                0.755,
                y_pos - 0.02,
                "\n".join(wrapper.wrap(legend_text)),
                fontsize=8,
                va="top",
                ha="left",
                color=self._PALETTE["axes"],
                transform=fig.transFigure,
                zorder=2,
            )

        logger.info(f"Render complete: {images_loaded}/{total_attempts} images loaded")
        if not save_mode:
            plt.show()
        return fig

    def visualize_good_clusters(
        self,
        n_clusters: int,
        max_classes_per_cluster: int | None = None,
        save_mode: bool = False,
    ) -> plt.Figure | None:
        """Display pure clusters in a row-based layout.

        Args:
            n_clusters: Number of pure clusters to show.
            max_classes_per_cluster: Maximum images to display per cluster.
            save_mode: If ``True``, suppress ``plt.show()``.

        Returns:
            Generated figure, or ``None`` if no pure clusters exist.
        """
        pure_clusters = [
            (cid, info)
            for cid, info in self.cluster_analysis.items()
            if info["is_pure"]
        ]
        if not pure_clusters:
            logger.warning("No pure clusters found")
            return None

        pure_clusters.sort(key=lambda x: x[1]["size"], reverse=True)
        selected = pure_clusters[: max(1, int(n_clusters))]
        max_display = (
            5 if max_classes_per_cluster is None else int(max_classes_per_cluster)
        )

        indices_per_cluster: list[list[int]] = []
        all_indices_per_cluster: list[list[int]] = []
        for cid, _info in selected:
            indices_per_cluster.append(
                self._compute_indices_for_pure_cluster(cid, max_display=max_display)
            )
            all_indices_per_cluster.append(
                np.where(self.cluster_labels == cid)[0].tolist()
            )

        return self._plot_clusters_row(
            selected,
            indices_per_cluster,
            all_indices_per_cluster,
            fig_title="Pure Clusters",
            is_pure=True,
            save_mode=save_mode,
        )

    def visualize_mixed_clusters(
        self,
        n_clusters: int,
        max_classes_per_cluster: int = 8,
        save_mode: bool = False,
    ) -> plt.Figure | None:
        """Display mixed clusters in a row-based layout.

        Args:
            n_clusters: Number of mixed clusters to show.
            max_classes_per_cluster: Maximum number of classes allowed per cluster.
            save_mode: If ``True``, suppress ``plt.show()``.

        Returns:
            Generated figure, or ``None`` if no viable mixed clusters exist.
        """
        mixed_clusters = [
            (cid, info)
            for cid, info in self.cluster_analysis.items()
            if info["is_mixed"] and info["n_unique_models"] <= max_classes_per_cluster
        ]

        if not mixed_clusters:
            all_mixed = [
                (cid, info)
                for cid, info in self.cluster_analysis.items()
                if info["is_mixed"]
            ]
            if not all_mixed:
                logger.warning("No mixed clusters found")
            else:
                all_mixed.sort(key=lambda x: x[1]["n_unique_models"], reverse=True)
                logger.warning(
                    f"No mixed clusters with <= {max_classes_per_cluster} classes. "
                    f"Largest cluster has {all_mixed[0][1]['n_unique_models']} classes."
                )
            return None

        mixed_clusters.sort(key=lambda x: x[1]["n_unique_models"], reverse=True)
        selected = mixed_clusters[: max(1, int(n_clusters))]

        indices_per_cluster: list[list[tuple[int, int]]] = []
        all_indices_per_cluster: list[list[int]] = []
        for cid, _info in selected:
            indices_per_cluster.append(self._compute_indices_for_mixed_cluster(cid))
            all_indices_per_cluster.append(
                np.where(self.cluster_labels == cid)[0].tolist()
            )

        return self._plot_clusters_row(
            selected,
            indices_per_cluster,
            all_indices_per_cluster,
            fig_title="Mixed Clusters",
            is_pure=False,
            save_mode=save_mode,
        )

    def visualize_best_available_clusters(
        self,
        n_clusters: int = 3,
        max_classes_per_cluster: int = 8,
        save_mode: bool = False,
    ) -> None:
        """Display pure clusters first, falling back to viable mixed clusters.

        Args:
            n_clusters: Number of clusters to display.
            max_classes_per_cluster: Maximum classes allowed in mixed clusters.
            save_mode: If ``True``, suppress ``plt.show()`` and close the figure.
        """
        pure_clusters = [
            (cid, info)
            for cid, info in self.cluster_analysis.items()
            if info["is_pure"]
        ]
        mixed_clusters = [
            (cid, info)
            for cid, info in self.cluster_analysis.items()
            if info["is_mixed"]
        ]
        viable_mixed = [
            (cid, info)
            for cid, info in mixed_clusters
            if info["n_unique_models"] <= max_classes_per_cluster
        ]

        fig: plt.Figure | None = None
        if pure_clusters:
            fig = self.visualize_good_clusters(
                n_clusters, max_classes_per_cluster, save_mode=save_mode
            )
        elif viable_mixed:
            fig = self.visualize_mixed_clusters(
                n_clusters, max_classes_per_cluster, save_mode=save_mode
            )
        elif mixed_clusters:
            mixed_clusters.sort(key=lambda x: x[1]["n_unique_models"])
            logger.warning(
                f"Cannot visualize: all clusters have > {max_classes_per_cluster} "
                f"classes. Minimum found: {mixed_clusters[0][1]['n_unique_models']}."
            )
        else:
            logger.warning("No valid clusters to visualize")

        if save_mode and fig is not None:
            plt.close(fig)

    def print_cluster_statistics(self) -> None:
        """Log summary statistics for all analyzed clusters."""
        total_clusters = len(self.cluster_analysis)
        if total_clusters == 0:
            logger.warning("No clusters to analyze")
            return

        pure_clusters = sum(
            1 for info in self.cluster_analysis.values() if info["is_pure"]
        )
        dominant_clusters = sum(
            1 for info in self.cluster_analysis.values() if info["is_dominant"]
        )
        mixed_clusters = sum(
            1 for info in self.cluster_analysis.values() if info["is_mixed"]
        )
        purities = [info["purity"] for info in self.cluster_analysis.values()]
        entropies = [info["entropy"] for info in self.cluster_analysis.values()]
        sizes = [info["size"] for info in self.cluster_analysis.values()]

        logger.info(f"Total clusters: {total_clusters}")
        pure_pct = pure_clusters / total_clusters * 100
        dom_pct = dominant_clusters / total_clusters * 100
        mix_pct = mixed_clusters / total_clusters * 100
        logger.info(f"Pure clusters: {pure_clusters} ({pure_pct:.1f}%)")
        logger.info(f"Dominant clusters: {dominant_clusters} ({dom_pct:.1f}%)")
        logger.info(f"Mixed clusters: {mixed_clusters} ({mix_pct:.1f}%)")
        logger.info(
            f"Average purity: {np.mean(purities):.3f} +/- {np.std(purities):.3f}"
        )
        logger.info(
            f"Average entropy: {np.mean(entropies):.3f} +/- {np.std(entropies):.3f}"
        )
        logger.info(f"Average size: {np.mean(sizes):.1f} +/- {np.std(sizes):.1f}")

    def get_class_cluster_overlap(self) -> pd.DataFrame:
        """Return classes that appear in more than one cluster.

        Returns:
            DataFrame with multi-cluster class statistics.
        """
        rows = []
        for cls, stats in self.class_cluster_map.items():
            if stats["n_clusters"] <= 1:
                continue
            idx = int(cls)
            name = (
                str(self.model_names[idx])
                if 0 <= idx < len(self.model_names)
                else f"Class_{idx}"
            )
            rows.append(
                {
                    "class_id": int(cls),
                    "class_name": name,
                    "n_clusters": stats["n_clusters"],
                    "n_pure_clusters": stats["n_pure_clusters"],
                    "n_mixed_clusters": stats["n_mixed_clusters"],
                    "cluster_ids": stats["clusters"],
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "class_id",
                    "class_name",
                    "n_clusters",
                    "n_pure_clusters",
                    "n_mixed_clusters",
                    "cluster_ids",
                ]
            )
        return pd.DataFrame(rows).sort_values("n_clusters", ascending=False)

    def save_visualizations(
        self,
        output_dir: str | Path,
        n_pure_clusters: int = 15,
        n_mixed_clusters: int = 15,
        n_images_per_cluster: int = 10,
    ) -> dict[str, Path]:
        """Save pure and mixed cluster visualizations to a directory.

        Args:
            output_dir: Directory in which to save figure PNGs.
            n_pure_clusters: Number of pure clusters to visualize.
            n_mixed_clusters: Number of mixed clusters to visualize.
            n_images_per_cluster: Maximum images per cluster.

        Returns:
            Mapping from figure name to saved file path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_files: dict[str, Path] = {}

        try:
            fig = self.visualize_good_clusters(
                n_clusters=n_pure_clusters,
                max_classes_per_cluster=n_images_per_cluster,
                save_mode=True,
            )
            if fig is not None:
                pure_path = output_dir / "good_clusters.png"
                fig.savefig(pure_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                saved_files["good_clusters"] = pure_path
        except Exception as exc:
            logger.warning(f"Could not save pure clusters: {exc}")

        try:
            fig = self.visualize_mixed_clusters(
                n_clusters=n_mixed_clusters,
                max_classes_per_cluster=n_images_per_cluster,
                save_mode=True,
            )
            if fig is not None:
                mixed_path = output_dir / "mixed_clusters.png"
                fig.savefig(mixed_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                saved_files["mixed_clusters"] = mixed_path
        except Exception as exc:
            logger.warning(f"Could not save mixed clusters: {exc}")

        return saved_files
