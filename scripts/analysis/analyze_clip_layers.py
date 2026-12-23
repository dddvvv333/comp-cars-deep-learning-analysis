"""Statistical analysis for the CLIP layers study.

Analyzes the impact of number of layers (1-12) and component type
(vision vs text).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the CLIP layers results CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path)
    return df


def analyze_by_component(df: pd.DataFrame) -> pd.DataFrame:
    """Comparative analysis between vision and text components."""
    logger.info("\n" + "=" * 80)
    logger.info("ANALYSIS BY COMPONENT (Vision vs Text)")
    logger.info("=" * 80)

    grouped = (
        df.groupby("component_type")
        .agg(
            {
                "config_key": "count",
                "best_val_recall@1": ["mean", "std", "min", "max"],
                "best_val_recall@3": ["mean", "std", "min", "max"],
                "best_val_recall@5": ["mean", "std", "min", "max"],
                "finetuned_ari": ["mean", "std", "min", "max"],
                "finetuned_nmi": ["mean", "std", "min", "max"],
                "finetuned_purity": ["mean", "std", "min", "max"],
                "finetuned_pure_percentage": ["mean", "std", "min", "max"],
                "finetuned_n_pure_clusters": ["mean", "std"],
                "finetuned_n_mixed_clusters": ["mean", "std"],
                "duration_minutes": ["mean", "std"],
            }
        )
        .round(4)
    )

    grouped.columns = ["_".join(col).strip() for col in grouped.columns.values]
    grouped = grouped.rename(columns={"config_key_count": "num_experiments"})

    logger.info("\n%s", grouped.to_string())

    logger.info("\n" + "-" * 80)
    logger.info("VISION vs TEXT COMPARISON:")
    logger.info("-" * 80)

    if "vision" in grouped.index and "text" in grouped.index:
        vision = grouped.loc["vision"]
        text = grouped.loc["text"]

        logger.info("\nMean Recall@1:")
        logger.info(f"  Vision: {vision['best_val_recall@1_mean']:.4f}")
        logger.info(f"  Text:   {text['best_val_recall@1_mean']:.4f}")
        diff_recall = vision["best_val_recall@1_mean"] - text["best_val_recall@1_mean"]
        logger.info(f"  Difference: {diff_recall:.4f}")

        logger.info("\nMean ARI:")
        logger.info(f"  Vision: {vision['finetuned_ari_mean']:.4f}")
        logger.info(f"  Text:   {text['finetuned_ari_mean']:.4f}")
        diff_ari = vision["finetuned_ari_mean"] - text["finetuned_ari_mean"]
        logger.info(f"  Difference: {diff_ari:.4f}")

        logger.info("\nMean Pure %:")
        logger.info(f"  Vision: {vision['finetuned_pure_percentage_mean']:.2f}%")
        logger.info(f"  Text:   {text['finetuned_pure_percentage_mean']:.2f}%")
        diff_pure = (
            vision["finetuned_pure_percentage_mean"]
            - text["finetuned_pure_percentage_mean"]
        )
        logger.info(f"  Difference: {diff_pure:.2f}%")

    return grouped


def analyze_by_num_layers(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze the impact of number of layers (1-12)."""
    logger.info("\n" + "=" * 80)
    logger.info("ANALYSIS BY NUMBER OF LAYERS")
    logger.info("=" * 80)

    grouped = (
        df.groupby("num_layers")
        .agg(
            {
                "config_key": "count",
                "component_type": lambda x: ", ".join(x.unique()),
                "best_val_recall@1": ["mean", "std"],
                "best_val_recall@3": ["mean", "std"],
                "best_val_recall@5": ["mean", "std"],
                "finetuned_ari": ["mean", "std"],
                "finetuned_pure_percentage": ["mean", "std"],
                "duration_minutes": ["mean", "std"],
            }
        )
        .round(4)
    )

    grouped.columns = ["_".join(col).strip() for col in grouped.columns.values]
    grouped = grouped.rename(columns={"config_key_count": "num_experiments"})

    logger.info("\n%s", grouped.to_string())

    logger.info("\n" + "-" * 80)
    logger.info("BEST NUMBER OF LAYERS BY METRIC:")
    logger.info("-" * 80)

    metrics = {
        "Recall@1": "best_val_recall@1_mean",
        "Recall@5": "best_val_recall@5_mean",
    }

    for metric_name, col in metrics.items():
        if col in grouped.columns:
            best_layers = grouped[col].idxmax()
            if pd.notna(best_layers):
                value = grouped.loc[best_layers, col]
                logger.info(f"  {metric_name:12s}: {best_layers} layers ({value:.4f})")

    return grouped


def analyze_component_x_layers(df: pd.DataFrame) -> pd.DataFrame:
    """Cross analysis: component x number of layers."""
    logger.info("\n" + "=" * 80)
    logger.info("COMPONENT x LAYERS ANALYSIS")
    logger.info("=" * 80)

    logger.info("\n--- VISION COMPONENT ---")
    df_vision = df[df["component_type"] == "vision"]

    if not df_vision.empty:
        vision_grouped = (
            df_vision.groupby("num_layers")
            .agg(
                {
                    "best_val_recall@1": ["mean", "max"],
                    "finetuned_ari": ["mean", "max"],
                    "finetuned_pure_percentage": ["mean", "max"],
                    "duration_minutes": "mean",
                }
            )
            .round(4)
        )

        vision_grouped.columns = [
            "_".join(col).strip() for col in vision_grouped.columns.values
        ]
        logger.info("\n%s", vision_grouped.to_string())

        best_vision_idx = df_vision["finetuned_ari"].idxmax()
        if pd.notna(best_vision_idx):
            best = df_vision.loc[best_vision_idx]
            logger.info("\nBest configuration (ARI):")
            logger.info(f"  Layers:   {best['num_layers']}")
            logger.info(f"  Recall@1: {best['best_val_recall@1']:.4f}")
            logger.info(f"  ARI:      {best['finetuned_ari']:.4f}")
            logger.info(f"  Pure %:   {best['finetuned_pure_percentage']:.2f}%")

    logger.info("\n--- TEXT COMPONENT ---")
    df_text = df[df["component_type"] == "text"]

    if not df_text.empty:
        text_grouped = (
            df_text.groupby("num_layers")
            .agg(
                {
                    "best_val_recall@1": ["mean", "max"],
                    "finetuned_ari": ["mean", "max"],
                    "finetuned_pure_percentage": ["mean", "max"],
                    "duration_minutes": "mean",
                }
            )
            .round(4)
        )

        text_grouped.columns = [
            "_".join(col).strip() for col in text_grouped.columns.values
        ]
        logger.info("\n%s", text_grouped.to_string())

        best_text_idx = df_text["finetuned_ari"].idxmax()
        if pd.notna(best_text_idx):
            best = df_text.loc[best_text_idx]
            logger.info("\nBest configuration (ARI):")
            logger.info(f"  Layers:   {best['num_layers']}")
            logger.info(f"  Recall@1: {best['best_val_recall@1']:.4f}")
            logger.info(f"  ARI:      {best['finetuned_ari']:.4f}")
            logger.info(f"  Pure %:   {best['finetuned_pure_percentage']:.2f}%")

    return df_vision, df_text


def analyze_progression_by_layers(df: pd.DataFrame):
    """Analyze metric progression as the number of layers increases."""
    logger.info("\n" + "=" * 80)
    logger.info("LAYER PROGRESSION ANALYSIS")
    logger.info("=" * 80)

    for component in ["vision", "text"]:
        df_comp = df[df["component_type"] == component]

        if df_comp.empty:
            continue

        logger.info(f"\n--- {component.upper()} PROGRESSION ---")

        progression = df_comp.sort_values("num_layers")[
            [
                "num_layers",
                "best_val_recall@1",
                "finetuned_ari",
                "finetuned_pure_percentage",
            ]
        ]

        logger.info("\n%s", progression.to_string(index=False))

        corr_recall = df_comp[["num_layers", "best_val_recall@1"]].corr().iloc[0, 1]
        corr_ari = df_comp[["num_layers", "finetuned_ari"]].corr().iloc[0, 1]

        logger.info(f"\nLayer-Recall@1 correlation: {corr_recall:.4f}")
        logger.info(f"Layer-ARI correlation:      {corr_ari:.4f}")

        recall_values = df_comp.sort_values("num_layers")["best_val_recall@1"].values
        if len(recall_values) > 1:
            diffs = np.diff(recall_values)
            if len(diffs) > 0:
                avg_diff = np.mean(diffs[diffs > 0]) if len(diffs[diffs > 0]) > 0 else 0
                logger.info(f"Average improvement per layer: {avg_diff:.4f}")


def analyze_clustering_quality(df: pd.DataFrame):
    """Clustering quality analysis for CLIP."""
    logger.info("\n" + "=" * 80)
    logger.info("CLUSTERING QUALITY ANALYSIS - CLIP")
    logger.info("=" * 80)

    logger.info("\n--- General Statistics ---")

    stats = {
        "Mean ARI": df["finetuned_ari"].mean(),
        "Max ARI": df["finetuned_ari"].max(),
        "Mean Purity": df["finetuned_purity"].mean(),
        "Mean % Pure Clusters": df["finetuned_pure_percentage"].mean(),
        "Mean # Pure Clusters": df["finetuned_n_pure_clusters"].mean(),
        "Mean # Mixed Clusters": df["finetuned_n_mixed_clusters"].mean(),
        "Models per Mixed Cluster": df["finetuned_avg_models_per_mixed"].mean(),
    }

    for key, value in stats.items():
        if pd.notna(value):
            logger.info(f"  {key:30s}: {value:.4f}")

    logger.info("\n--- Best Global Configuration (ARI) ---")
    best_idx = df["finetuned_ari"].idxmax()
    if pd.notna(best_idx):
        best = df.loc[best_idx]
        logger.info(f"  Component:       {best['component_type']}")
        logger.info(f"  Layers:          {best['num_layers']}")
        logger.info(f"  Recall@1:        {best['best_val_recall@1']:.4f}")
        logger.info(f"  ARI:             {best['finetuned_ari']:.4f}")
        logger.info(f"  Purity:          {best['finetuned_purity']:.4f}")
        logger.info(f"  Pure %:          {best['finetuned_pure_percentage']:.2f}%")
        logger.info(f"  Pure clusters:   {best['finetuned_n_pure_clusters']:.0f}")
        logger.info(f"  Mixed clusters:  {best['finetuned_n_mixed_clusters']:.0f}")

    logger.info("\n--- Best Configuration by % Pure Clusters ---")
    best_pure_idx = df["finetuned_pure_percentage"].idxmax()
    if pd.notna(best_pure_idx):
        best = df.loc[best_pure_idx]
        logger.info(f"  Component:       {best['component_type']}")
        logger.info(f"  Layers:          {best['num_layers']}")
        logger.info(f"  Pure %:          {best['finetuned_pure_percentage']:.2f}%")
        logger.info(f"  ARI:             {best['finetuned_ari']:.4f}")
        logger.info(f"  Pure clusters:   {best['finetuned_n_pure_clusters']:.0f}")

    logger.info("\n--- Clustering Methods ---")

    clusterer_stats = (
        df.groupby("finetuned_clusterer")
        .agg(
            {
                "config_key": "count",
                "finetuned_ari": ["mean", "std", "max"],
                "finetuned_purity": ["mean", "max"],
                "finetuned_pure_percentage": ["mean", "max"],
            }
        )
        .round(4)
    )

    clusterer_stats.columns = [
        "_".join(col).strip() for col in clusterer_stats.columns.values
    ]
    clusterer_stats = clusterer_stats.rename(columns={"config_key_count": "count"})

    logger.info("\n%s", clusterer_stats.to_string())


def analyze_problematic_classes(df: pd.DataFrame):
    """Analysis of problematic classes in CLIP."""
    logger.info("\n" + "=" * 80)
    logger.info("PROBLEMATIC CLASS ANALYSIS - CLIP")
    logger.info("=" * 80)

    logger.info("\n--- General Statistics ---")

    stats = {
        "# problematic classes (mean)": df["finetuned_n_overlapping_classes"].mean(),
        "# problematic classes (max)": df["finetuned_n_overlapping_classes"].max(),
        "Clusters per problematic class": df["finetuned_avg_clusters_per_class"].mean(),
        "Max clusters per class": df["finetuned_max_clusters_per_class"].max(),
    }

    for key, value in stats.items():
        if pd.notna(value):
            logger.info(f"  {key:40s}: {value:.2f}")

    logger.info("\n--- Configuration with Fewer Problematic Classes ---")
    best_idx = df["finetuned_n_overlapping_classes"].idxmin()
    if pd.notna(best_idx):
        best = df.loc[best_idx]
        logger.info(f"  Component:                 {best['component_type']}")
        logger.info(f"  Layers:                    {best['num_layers']}")
        overlap_count = best["finetuned_n_overlapping_classes"]
        logger.info(f"  Problematic classes:       {overlap_count:.0f}")
        logger.info(f"  ARI:                       {best['finetuned_ari']:.4f}")
        logger.info(
            f"  Pure %:                    {best['finetuned_pure_percentage']:.2f}%"
        )

    logger.info("\n--- Problematic Classes by Component ---")

    comp_stats = (
        df.groupby("component_type")
        .agg(
            {
                "finetuned_n_overlapping_classes": ["mean", "min", "max"],
                "finetuned_avg_clusters_per_class": ["mean", "max"],
            }
        )
        .round(2)
    )

    logger.info("\n%s", comp_stats.to_string())


def analyze_efficiency(df: pd.DataFrame):
    """Runtime efficiency analysis."""
    logger.info("\n" + "=" * 80)
    logger.info("RUNTIME EFFICIENCY ANALYSIS - CLIP")
    logger.info("=" * 80)

    logger.info("\n--- Finetuning Time ---")
    logger.info(f"Mean duration:       {df['duration_minutes'].mean():.2f} minutes")
    logger.info(f"Min duration:        {df['duration_minutes'].min():.2f} minutes")
    logger.info(f"Max duration:        {df['duration_minutes'].max():.2f} minutes")

    logger.info("\n--- Time by Component ---")
    comp_time = (
        df.groupby("component_type")
        .agg(
            {
                "duration_minutes": ["mean", "std", "min", "max"],
            }
        )
        .round(2)
    )
    logger.info("\n%s", comp_time.to_string())

    logger.info("\n--- Time by Number of Layers ---")
    layers_time = (
        df.groupby("num_layers")
        .agg(
            {
                "duration_minutes": ["mean", "std"],
            }
        )
        .round(2)
    )
    logger.info("\n%s", layers_time.to_string())

    logger.info("\n--- Efficiency (ARI / Time) ---")
    df["efficiency"] = df["finetuned_ari"] / (df["duration_minutes"] / 60)

    logger.info(f"\nMean efficiency: {df['efficiency'].mean():.4f} ARI/hour")

    best_eff_idx = df["efficiency"].idxmax()
    if pd.notna(best_eff_idx):
        best = df.loc[best_eff_idx]
        logger.info("\nMost efficient configuration:")
        logger.info(f"  Component:  {best['component_type']}")
        logger.info(f"  Layers:     {best['num_layers']}")
        logger.info(f"  ARI:        {best['finetuned_ari']:.4f}")
        logger.info(f"  Time:       {best['duration_minutes']:.2f} min")
        logger.info(f"  Efficiency: {best['efficiency']:.4f} ARI/hour")


def generate_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary table for CLIP configurations."""
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY TABLE - CLIP LAYERS")
    logger.info("=" * 80)

    summary_cols = [
        "component_type",
        "num_layers",
        "best_val_recall@1",
        "best_val_recall@5",
        "finetuned_ari",
        "finetuned_pure_percentage",
        "finetuned_n_pure_clusters",
        "duration_minutes",
    ]

    available_cols = [col for col in summary_cols if col in df.columns]
    summary = df[available_cols].round(4)

    summary = summary.sort_values("finetuned_ari", ascending=False)

    logger.info("\n%s", summary.to_string(index=False))

    return summary


def save_analysis_results(output_dir: Path, **dataframes):
    """Save analysis results to CSV files."""
    output_dir.mkdir(exist_ok=True, parents=True)

    for name, df in dataframes.items():
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            output_file = output_dir / f"{name}.csv"
            df.to_csv(output_file)
            logger.info(f"[OK] {output_file}")


def main():
    """Main entrypoint for CLIP layers analysis."""
    configure_logging()
    csv_path = REPO_ROOT / "results/analysis/data/clip_layers/clip_layers_results.csv"

    if not csv_path.exists():
        logger.error(f"[ERROR] File not found: {csv_path}")
        logger.info(
            "Run first: python scripts/extraction/extract_clip_layers_results.py"
        )
        return

    logger.info("=" * 80)
    logger.info("STATISTICAL ANALYSIS - CLIP LAYERS STUDY")
    logger.info("=" * 80)

    df = load_data(csv_path)
    logger.info(f"\nLoaded data: {len(df)} configurations")

    component_analysis = analyze_by_component(df)
    layers_analysis = analyze_by_num_layers(df)
    df_vision, df_text = analyze_component_x_layers(df)
    analyze_progression_by_layers(df)
    analyze_clustering_quality(df)
    analyze_problematic_classes(df)
    analyze_efficiency(df)
    summary = generate_summary_table(df)

    output_dir = REPO_ROOT / "results/analysis/statistics"
    logger.info(f"\n{'=' * 80}")
    logger.info("SAVING RESULTS")
    logger.info(f"{'=' * 80}")

    save_analysis_results(
        output_dir,
        clip_component_analysis=component_analysis,
        clip_layers_analysis=layers_analysis,
        clip_summary=summary,
    )

    logger.info(f"\n{'=' * 80}")
    logger.info("ANALYSIS COMPLETED")
    logger.info(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
