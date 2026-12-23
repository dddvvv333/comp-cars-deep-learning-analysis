"""Visualization script for One-Shot Sensitivity Analysis.

Analyzes model generalization capacity under one-shot test classes.
"""

import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.figsize": (14, 10),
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
)

COLOR_RESNET = "#08519c"
COLOR_VIT = "#3182bd"
COLOR_CLIP = "#08306b"
COLOR_PURE = "#2171b5"
COLOR_MIXED = "#6baed6"
COLOR_NOISE = "#9ecae1"

COLORS_MODEL = {
    "ResNet50_MultiSim": COLOR_RESNET,
    "ViT-B16_Contrastive": COLOR_VIT,
    "CLIP_10Images": COLOR_CLIP,
}

SENSITIVITY_DIR = REPO_ROOT / "results/sensitivity_test"
PLOTS_DIR = REPO_ROOT / "results/analysis/plots/oneshot_sensitivity"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_REGULAR_CLASSES = 359
TOTAL_ONESHOT_CLASSES = 3239
TOTAL_CLASSES = 3598

ONESHOT_RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_json_data(json_path):
    """Load a clusters JSON file."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def analyze_cluster_purity(cluster_classes):
    """Determine whether a cluster is pure or mixed.

    Args:
        cluster_classes: List of class names in the cluster

    Returns:
        tuple: (is_pure, dominant_class, class_counts)
    """
    if len(cluster_classes) == 0:
        return False, None, {}

    class_counts = Counter(cluster_classes)
    dominant_class = class_counts.most_common(1)[0][0]
    is_pure = len(class_counts) == 1

    return is_pure, dominant_class, dict(class_counts)


def get_oneshot_classes_used(ratio):
    """Calculate how many one-shot classes are used for a given ratio."""
    return int(TOTAL_ONESHOT_CLASSES * ratio)


def analyze_json_clusters(json_data):
    """Analyze a clusters JSON file and extract verifiable metrics.

    Args:
        json_data: Dictionary with JSON data

    Returns:
        dict: Dictionary with all analysis metrics
    """
    clusters = json_data["clusters"]
    metrics = json_data["metrics"]

    n_pure_clusters = 0
    n_mixed_clusters = 0
    total_samples = 0
    noise_samples = metrics["n_noise"]

    for cluster_id, class_list in clusters.items():
        if cluster_id != "-1":
            is_pure, dominant_class, class_counts = analyze_cluster_purity(class_list)

            if is_pure:
                n_pure_clusters += 1
            else:
                n_mixed_clusters += 1

            total_samples += len(class_list)

    total_clusters = n_pure_clusters + n_mixed_clusters
    pure_percentage = (
        (n_pure_clusters / total_clusters * 100) if total_clusters > 0 else 0
    )
    mixed_percentage = (
        (n_mixed_clusters / total_clusters * 100) if total_clusters > 0 else 0
    )

    total_with_noise = total_samples + noise_samples
    noise_percentage = (
        (noise_samples / total_with_noise * 100) if total_with_noise > 0 else 0
    )

    return {
        "ari": metrics["ari"],
        "silhouette": metrics["silhouette"],
        "n_clusters": metrics["n_clusters"],
        "n_noise_samples": noise_samples,
        "n_pure_clusters": n_pure_clusters,
        "n_mixed_clusters": n_mixed_clusters,
        "pure_percentage": pure_percentage,
        "mixed_percentage": mixed_percentage,
        "noise_percentage": noise_percentage,
        "total_samples": total_with_noise,
    }


logger.info("=" * 80)
logger.info("GENERATING VISUALIZATIONS - ONE-SHOT SENSITIVITY ANALYSIS")
logger.info("=" * 80)
logger.info(f"Dataset: {TOTAL_CLASSES} total classes")
logger.info(f"  - Regular (8 imgs): {TOTAL_REGULAR_CLASSES}")
logger.info(f"  - One-shot (<8 imgs): {TOTAL_ONESHOT_CLASSES}")

csv_path = SENSITIVITY_DIR / "oneshot_sensitivity_results.csv"
df_summary = pd.read_csv(csv_path)

detailed_results = []

for _, row in df_summary.iterrows():
    model = row["Model"]
    ratio = row["OneShot_Ratio"]
    json_filename = row["JSON_File"]
    json_path = SENSITIVITY_DIR / json_filename

    logger.info(f"Processing: {model} - Ratio {ratio}")

    json_data = load_json_data(json_path)

    n_oneshot_available = get_oneshot_classes_used(ratio)

    analysis = analyze_json_clusters(json_data)

    detailed_results.append(
        {
            "Model": model,
            "Ratio": ratio,
            "N_OneShot_Available": n_oneshot_available,
            **analysis,
        }
    )

df_detailed = pd.DataFrame(detailed_results)

df_detailed.to_csv(PLOTS_DIR / "oneshot_detailed_metrics.csv", index=False)
logger.info(
    f"\n Detailed metrics saved in: {PLOTS_DIR / 'oneshot_detailed_metrics.csv'}"
)


models = df_detailed["Model"].unique()

for model in models:
    logger.info(f"Generating visualizations for: {model}")

    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f"One-Shot Sensitivity Analysis: {model}",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )

    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    color = COLORS_MODEL.get(model, "#969696")

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(
        df_model["Ratio"],
        df_model["ari"],
        marker="o",
        linewidth=2.5,
        markersize=10,
        color=color,
        label="ARI",
    )
    ax1.set_title("ARI vs One-Shot Ratio", fontweight="bold", fontsize=13)
    ax1.set_xlabel("One-Shot Ratio", fontsize=12)
    ax1.set_ylabel("ARI", fontsize=12)
    ax1.grid(alpha=0.3)
    ax1.set_xticks(ONESHOT_RATIOS)
    for x, y in zip(df_model["Ratio"], df_model["ari"], strict=False):
        ax1.text(
            x,
            y + 0.0005,
            f"{y:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(
        df_model["Ratio"],
        df_model["silhouette"],
        marker="s",
        linewidth=2.5,
        markersize=10,
        color=color,
        label="Silhouette",
    )
    ax2.set_title("Silhouette Score vs Ratio", fontweight="bold", fontsize=13)
    ax2.set_xlabel("One-Shot Ratio", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.grid(alpha=0.3)
    ax2.set_xticks(ONESHOT_RATIOS)
    for x, y in zip(df_model["Ratio"], df_model["silhouette"], strict=False):
        ax2.text(
            x,
            y + 0.01,
            f"{y:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(
        df_model["Ratio"],
        df_model["n_clusters"],
        marker="D",
        linewidth=2.5,
        markersize=10,
        color=color,
    )
    ax3.set_title("Number of Clusters vs Ratio", fontweight="bold", fontsize=13)
    ax3.set_xlabel("One-Shot Ratio", fontsize=12)
    ax3.set_ylabel("Number of Clusters", fontsize=12)
    ax3.grid(alpha=0.3)
    ax3.set_xticks(ONESHOT_RATIOS)
    for x, y in zip(df_model["Ratio"], df_model["n_clusters"], strict=False):
        ax3.text(
            x,
            y + 20,
            f"{int(y)}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax4 = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(len(df_model))
    width = 0.35
    ax4.bar(
        x_pos - width / 2,
        df_model["pure_percentage"],
        width,
        label="Pure",
        color=COLOR_PURE,
        edgecolor="black",
        linewidth=1.5,
    )
    ax4.bar(
        x_pos + width / 2,
        df_model["mixed_percentage"],
        width,
        label="Mixed",
        color=COLOR_MIXED,
        edgecolor="black",
        linewidth=1.5,
    )
    ax4.set_title("Distribution Pure vs Mixed", fontweight="bold", fontsize=13)
    ax4.set_xlabel("One-Shot Ratio", fontsize=12)
    ax4.set_ylabel("Percentage (%)", fontsize=12)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"{r:.2f}" for r in df_model["Ratio"]])
    ax4.legend(fontsize=10)
    ax4.grid(axis="y", alpha=0.3)

    ax5 = fig.add_subplot(gs[2, 0])
    x_pos = np.arange(len(df_model))
    width = 0.35
    ax5.bar(
        x_pos - width / 2,
        df_model["n_pure_clusters"],
        width,
        label="Pure",
        color=COLOR_PURE,
        edgecolor="black",
        linewidth=1.5,
    )
    ax5.bar(
        x_pos + width / 2,
        df_model["n_mixed_clusters"],
        width,
        label="Mixed",
        color=COLOR_MIXED,
        edgecolor="black",
        linewidth=1.5,
    )
    ax5.set_title("Cluster Count", fontweight="bold", fontsize=13)
    ax5.set_xlabel("One-Shot Ratio", fontsize=12)
    ax5.set_ylabel("Number of Clusters", fontsize=12)
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels([f"{r:.2f}" for r in df_model["Ratio"]])
    ax5.legend(fontsize=10)
    ax5.grid(axis="y", alpha=0.3)

    ax6 = fig.add_subplot(gs[2, 1])
    ax6.bar(
        df_model["Ratio"],
        df_model["noise_percentage"],
        color=COLOR_NOISE,
        edgecolor="black",
        alpha=0.8,
        linewidth=1.5,
    )
    ax6.set_title("% Samples Classified as Noise", fontweight="bold", fontsize=13)
    ax6.set_xlabel("One-Shot Ratio", fontsize=12)
    ax6.set_ylabel("Percentage (%)", fontsize=12)
    ax6.grid(axis="y", alpha=0.3)
    ax6.set_xticks(ONESHOT_RATIOS)
    for x, y in zip(df_model["Ratio"], df_model["noise_percentage"], strict=False):
        ax6.text(
            x,
            y + 0.5,
            f"{y:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    safe_model_name = model.replace("/", "-").replace(" ", "_")
    plt.savefig(
        PLOTS_DIR / f"oneshot_{safe_model_name}.png", dpi=300, bbox_inches="tight"
    )
    plt.close()


logger.info("\nGenerating comparative visualization...")

fig = plt.figure(figsize=(18, 10))
fig.suptitle(
    "One-Shot Sensitivity: Comparison Across Models",
    fontsize=20,
    fontweight="bold",
    y=0.96,
)

gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])
for model in models:
    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")
    color = COLORS_MODEL.get(model, "#969696")
    ax1.plot(
        df_model["Ratio"],
        df_model["ari"],
        marker="o",
        linewidth=2.5,
        markersize=10,
        color=color,
        label=model,
        alpha=0.85,
    )
ax1.set_title("ARI vs One-Shot Ratio", fontweight="bold", fontsize=14)
ax1.set_xlabel("One-Shot Ratio", fontsize=12)
ax1.set_ylabel("ARI", fontsize=12)
ax1.legend(fontsize=11, loc="best")
ax1.grid(alpha=0.3)
ax1.set_xticks(ONESHOT_RATIOS)

ax2 = fig.add_subplot(gs[0, 1])
for model in models:
    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")
    color = COLORS_MODEL.get(model, "#969696")
    ax2.plot(
        df_model["Ratio"],
        df_model["n_clusters"],
        marker="s",
        linewidth=2.5,
        markersize=10,
        color=color,
        label=model,
        alpha=0.85,
    )
ax2.set_title("Number of Clusters vs Ratio", fontweight="bold", fontsize=14)
ax2.set_xlabel("One-Shot Ratio", fontsize=12)
ax2.set_ylabel("# Clusters", fontsize=12)
ax2.legend(fontsize=11, loc="best")
ax2.grid(alpha=0.3)
ax2.set_xticks(ONESHOT_RATIOS)

ax3 = fig.add_subplot(gs[0, 2])
for model in models:
    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")
    color = COLORS_MODEL.get(model, "#969696")
    ax3.plot(
        df_model["Ratio"],
        df_model["silhouette"],
        marker="^",
        linewidth=2.5,
        markersize=10,
        color=color,
        label=model,
        alpha=0.85,
    )
ax3.set_title("Silhouette Score vs Ratio", fontweight="bold", fontsize=14)
ax3.set_xlabel("One-Shot Ratio", fontsize=12)
ax3.set_ylabel("Silhouette", fontsize=12)
ax3.legend(fontsize=11, loc="best")
ax3.grid(alpha=0.3)
ax3.set_xticks(ONESHOT_RATIOS)

ax4 = fig.add_subplot(gs[1, 0])
for model in models:
    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")
    color = COLORS_MODEL.get(model, "#969696")
    ax4.plot(
        df_model["Ratio"],
        df_model["pure_percentage"],
        marker="o",
        linewidth=2.5,
        markersize=10,
        color=color,
        label=model,
        alpha=0.85,
    )
ax4.set_title("% Pure Clusters", fontweight="bold", fontsize=14)
ax4.set_xlabel("One-Shot Ratio", fontsize=12)
ax4.set_ylabel("% Pure", fontsize=12)
ax4.legend(fontsize=11, loc="best")
ax4.grid(alpha=0.3)
ax4.set_xticks(ONESHOT_RATIOS)

ax5 = fig.add_subplot(gs[1, 1])
for model in models:
    df_model = df_detailed[df_detailed["Model"] == model].sort_values("Ratio")
    color = COLORS_MODEL.get(model, "#969696")
    ax5.plot(
        df_model["Ratio"],
        df_model["n_pure_clusters"],
        marker="D",
        linewidth=2.5,
        markersize=10,
        color=color,
        label=model,
        alpha=0.85,
    )
ax5.set_title("Number of Pure Clusters", fontweight="bold", fontsize=14)
ax5.set_xlabel("One-Shot Ratio", fontsize=12)
ax5.set_ylabel("# Pure Clusters", fontsize=12)
ax5.legend(fontsize=11, loc="best")
ax5.grid(alpha=0.3)
ax5.set_xticks(ONESHOT_RATIOS)

ax6 = fig.add_subplot(gs[1, 2])
df_final = df_detailed[df_detailed["Ratio"] == 1.0].copy()
df_final = df_final.sort_values("pure_percentage", ascending=True)
colors = [COLORS_MODEL.get(m, "#969696") for m in df_final["Model"]]
bars = ax6.barh(
    range(len(df_final)),
    df_final["pure_percentage"],
    color=colors,
    edgecolor="black",
    alpha=0.8,
    linewidth=1.5,
)
ax6.set_yticks(range(len(df_final)))
ax6.set_yticklabels(df_final["Model"], fontsize=9)
ax6.set_xlabel("% Pure Clusters", fontsize=12)
ax6.set_title("Ranking: % Pure (Ratio 1.0)", fontweight="bold", fontsize=14)
ax6.grid(axis="x", alpha=0.3)
for i, v in enumerate(df_final["pure_percentage"]):
    ax6.text(
        v + 0.5, i, f"{v:.1f}%", va="center", ha="left", fontweight="bold", fontsize=9
    )

plt.savefig(
    PLOTS_DIR / "oneshot_comparative_all_models.png", dpi=300, bbox_inches="tight"
)
plt.close()


logger.info("\nGenerating summary table...")

summary_table = []
for ratio in ONESHOT_RATIOS:
    row = {"Ratio": ratio, "OneShot_Classes": get_oneshot_classes_used(ratio)}
    for model in models:
        df_model_ratio = df_detailed[
            (df_detailed["Model"] == model) & (df_detailed["Ratio"] == ratio)
        ]
        if len(df_model_ratio) > 0:
            r = df_model_ratio.iloc[0]
            row[f"{model}_Pure"] = int(r["n_pure_clusters"])
            row[f"{model}_Mixed"] = int(r["n_mixed_clusters"])
            row[f"{model}_Pure%"] = f"{r['pure_percentage']:.1f}%"
            row[f"{model}_ARI"] = f"{r['ari']:.4f}"
    summary_table.append(row)

df_summary_table = pd.DataFrame(summary_table)
df_summary_table.to_csv(PLOTS_DIR / "oneshot_summary_table.csv", index=False)


logger.info("=" * 80)
logger.info("VISUALIZATIONS COMPLETED")
logger.info("=" * 80)
logger.info(f" Plots saved in: {PLOTS_DIR}")
logger.info("Generated files:")
for model in models:
    safe_name = model.replace("/", "-").replace(" ", "_")
    logger.info(f"   oneshot_{safe_name}.png (6 subplots)")
logger.info("   oneshot_comparative_all_models.png (6 comparative subplots)")
logger.info("   oneshot_detailed_metrics.csv (complete metrics)")
logger.info("   oneshot_summary_table.csv (summary table)")
logger.info("Summary of one-shot classes by ratio:")
for ratio in ONESHOT_RATIOS:
    n_oneshot = get_oneshot_classes_used(ratio)
    logger.info(f"  - Ratio {ratio:.2f}: {n_oneshot} one-shot classes in test")
logger.info("=" * 80)
