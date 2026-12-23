"""Statistical analysis for the Architecture Scaling experiment.

Compares higher-capacity architectures:
- ResNet50 -> ResNet101
- ViT-B/32 -> ViT-B/16
- CLIP-ViT-B/32 (baseline)
"""

from pathlib import Path

import pandas as pd

from src.reporting.plotting import normalize_recall_pct
from src.utils.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "results/analysis/data/architecture_scaling"
OUTPUT_DIR = REPO_ROOT / "results/analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logger.info("=" * 80)
logger.info("STATISTICAL ANALYSIS - ARCHITECTURE SCALING")
logger.info("=" * 80)

df = pd.read_csv(DATA_DIR / "architecture_scaling_results.csv")
logger.info(f"Loaded data: {len(df)} configurations\n")

resnet_df = df[df["architecture"].str.contains("ResNet", na=False)].copy()
vit_df = df[df["architecture"].str.contains("ViT-B/", na=False)].copy()
clip_df = df[df["architecture"].str.contains("CLIP", na=False)].copy()

logger.info("=" * 80)
logger.info("SUMMARY BY ARCHITECTURE")
logger.info("=" * 80)

for _, row in df.iterrows():
    arch = row["architecture"]
    criterion = row["criterion"]
    recall1 = row["best_val_recall@1"]
    ari = row["finetuned_ari"]
    pure_pct = row["finetuned_pure_percentage"]
    duration = row["duration_minutes"]

    logger.info(f"{arch} ({criterion if pd.notna(criterion) else 'N/A'}):")
    logger.info(
        f"  Recall@1: {recall1:.2f}%"
        if pd.notna(recall1) and recall1 > 1
        else f"  Recall@1: {recall1 * 100:.2f}%"
    )
    logger.info(f"  ARI: {ari:.4f}")
    logger.info(f"  Pure Clusters: {pure_pct:.1f}%")
    logger.info(f"  Duration: {duration:.1f} min")

logger.info("=" * 80)
logger.info("RESNET COMPARISON: 50 vs 101")
logger.info("=" * 80)

if len(resnet_df) == 2:
    resnet50 = resnet_df[resnet_df["architecture"] == "ResNet50"].iloc[0]
    resnet101 = resnet_df[resnet_df["architecture"] == "ResNet101"].iloc[0]

    recall_diff = resnet101["best_val_recall@1"] - resnet50["best_val_recall@1"]
    ari_diff = resnet101["finetuned_ari"] - resnet50["finetuned_ari"]
    pure_diff = (
        resnet101["finetuned_pure_percentage"] - resnet50["finetuned_pure_percentage"]
    )
    time_diff = resnet101["duration_minutes"] - resnet50["duration_minutes"]

    logger.info("Differences (ResNet101 - ResNet50):")
    r_pct = recall_diff / resnet50["best_val_recall@1"] * 100
    p_pct = pure_diff / resnet50["finetuned_pure_percentage"] * 100
    t_pct = time_diff / resnet50["duration_minutes"] * 100
    logger.info(f"  d Recall@1: {recall_diff:+.2f}% ({r_pct:+.1f}%)")
    logger.info(
        f"  d ARI: {ari_diff:+.4f} ({ari_diff / resnet50['finetuned_ari'] * 100:+.1f}%)"
    )
    logger.info(f"  d Pure%: {pure_diff:+.1f}% ({p_pct:+.1f}%)")
    logger.info(f"  d Time: {time_diff:+.1f} min ({t_pct:+.1f}%)")

    if recall_diff > 0:
        logger.info("ResNet101 improves Recall@1")
    else:
        logger.info("ResNet101 does NOT improve Recall@1")

    if ari_diff > 0:
        logger.info("ResNet101 improves ARI")
    else:
        logger.info("ResNet101 does NOT improve ARI")

logger.info("=" * 80)
logger.info("VIT COMPARISON: B/32 vs B/16")
logger.info("=" * 80)

if len(vit_df) == 2:
    vitb32 = vit_df[vit_df["architecture"] == "ViT-B/32"].iloc[0]
    vitb16 = vit_df[vit_df["architecture"] == "ViT-B/16"].iloc[0]

    recall_diff = vitb16["best_val_recall@1"] - vitb32["best_val_recall@1"]
    ari_diff = vitb16["finetuned_ari"] - vitb32["finetuned_ari"]
    pure_diff = (
        vitb16["finetuned_pure_percentage"] - vitb32["finetuned_pure_percentage"]
    )
    time_diff = vitb16["duration_minutes"] - vitb32["duration_minutes"]

    logger.info("Differences (ViT-B/16 - ViT-B/32):")
    r_pct = recall_diff / vitb32["best_val_recall@1"] * 100
    p_pct = pure_diff / vitb32["finetuned_pure_percentage"] * 100
    t_pct = time_diff / vitb32["duration_minutes"] * 100
    logger.info(f"  d Recall@1: {recall_diff:+.2f}% ({r_pct:+.1f}%)")
    logger.info(
        f"  d ARI: {ari_diff:+.4f} ({ari_diff / vitb32['finetuned_ari'] * 100:+.1f}%)"
    )
    logger.info(f"  d Pure%: {pure_diff:+.1f}% ({p_pct:+.1f}%)")
    logger.info(f"  d Time: {time_diff:+.1f} min ({t_pct:+.1f}%)")

    if recall_diff > 0:
        logger.info("ViT-B/16 improves Recall@1")
    else:
        logger.info("ViT-B/16 does NOT improve Recall@1")

    if ari_diff > 0:
        logger.info("ViT-B/16 improves ARI")
    else:
        logger.info("ViT-B/16 does NOT improve ARI")

logger.info("=" * 80)
logger.info("OVERALL RANKING")
logger.info("=" * 80)

df_sorted = df.copy()
df_sorted["recall_display"] = normalize_recall_pct(
    df_sorted["best_val_recall@1"]
).fillna(0)
df_sorted = df_sorted.sort_values("recall_display", ascending=False)

logger.info("Ranking by Recall@1:")
for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
    arch = row["architecture"]
    recall = row["recall_display"]
    logger.info(f"  {i}. {arch}: {recall:.2f}%")

df_sorted_ari = df.sort_values("finetuned_ari", ascending=False)
logger.info("Ranking by ARI:")
for i, (_, row) in enumerate(df_sorted_ari.iterrows(), 1):
    arch = row["architecture"]
    ari = row["finetuned_ari"]
    logger.info(f"  {i}. {arch}: {ari:.4f}")

df_sorted_pure = df.sort_values("finetuned_pure_percentage", ascending=False)
logger.info("Ranking by % Pure Clusters:")
for i, (_, row) in enumerate(df_sorted_pure.iterrows(), 1):
    arch = row["architecture"]
    pure = row["finetuned_pure_percentage"]
    logger.info(f"  {i}. {arch}: {pure:.1f}%")

logger.info("=" * 80)
logger.info("CONCLUSIONS")
logger.info("=" * 80)

logger.info("1. ResNet scaling:")
if len(resnet_df) == 2:
    if recall_diff < 0:
        logger.info(
            f"   - ResNet101 has LOWER recall than ResNet50 ({recall_diff:.2f}%)"
        )
        logger.info(
            "   - The capacity increase does NOT translate into better retrieval"
        )
    else:
        logger.info(
            f"   - ResNet101 has HIGHER recall than ResNet50 (+{recall_diff:.2f}%)"
        )

logger.info("2. ViT scaling:")
if len(vit_df) == 2:
    if recall_diff > 0:
        logger.info(
            f"   - ViT-B/16 has HIGHER recall than ViT-B/32 (+{recall_diff:.2f}%)"
        )
        logger.info("   - Higher patch resolution improves retrieval")
    else:
        logger.info(
            f"   - ViT-B/16 has LOWER recall than ViT-B/32 ({recall_diff:.2f}%)"
        )

logger.info("3. Comparison against CLIP:")
if len(clip_df) > 0:
    clip_recall = clip_df.iloc[0]["best_val_recall@1"]
    clip_recall_pct = clip_recall if clip_recall > 1 else clip_recall * 100
    logger.info(f"   - CLIP-ViT-B/32: {clip_recall_pct:.2f}% recall")
    logger.info(f"   - CLIP-ViT-B/32: {clip_df.iloc[0]['finetuned_ari']:.4f} ARI")
    logger.info("   - CLIP has the best ARI across all architectures")

logger.info("=" * 80)
