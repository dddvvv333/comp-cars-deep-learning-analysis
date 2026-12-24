"""Prompt engineering ablation script comparing presets on visual & joint spaces.

Evaluates each prompt preset (``minimal``, ``standard``, ``rich_origin``,
``rich_attributes``, ``natural_descriptive``, ``ensemble``) across both
``image_only`` and ``joint`` embedding modes to quantify how textual richness
shapes the visual latent space.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.loader import load_training_config
from src.pipeline.fine_tuning_pipeline import FineTuningPipeline
from src.utils.json_utils import safe_json_dump
from src.utils.logging import (
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

logger = get_logger(__name__)

ABLATION_PRESETS: tuple[str, ...] = (
    "minimal",
    "standard",
    "rich_origin",
    "rich_attributes",
    "natural_descriptive",
    "ensemble",
)


def run_prompt_ablation(
    base_config_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    presets: Sequence[str] = ABLATION_PRESETS,
    embedding_modes: Sequence[str] = ("image_only", "joint"),
) -> pd.DataFrame:
    """Run controlled multimodal prompt ablations and export a CSV summary."""
    base_cfg = load_training_config(base_config_path)
    df = pd.read_csv(dataset_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for preset in presets:
        for emb_mode in embedding_modes:
            cfg = dict(base_cfg)
            cfg["train_prompt_preset"] = preset
            cfg["embedding_mode"] = emb_mode
            exp_name = f"prompt_ablation_{preset}_{emb_mode}"
            logger.info("Running prompt ablation: %s", exp_name)
            pipe = FineTuningPipeline(cfg, df, experiment_name=exp_name)
            res = pipe.run_full_pipeline(output_dir=out_dir / exp_name)
            summary = res.get("summary", {})
            rows.append(
                {
                    "preset": preset,
                    "embedding_mode": emb_mode,
                    "baseline_recall@1": summary.get("baseline_recall@1"),
                    "finetuned_recall@1": summary.get("finetuned_recall@1"),
                    "recall@1_improvement": summary.get("recall@1_improvement"),
                    "finetuned_recall@5": summary.get("finetuned_recall@5"),
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "prompt_ablation_summary.csv", index=False)
    safe_json_dump(rows, out_dir / "prompt_ablation_summary.json")
    return summary_df


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for prompt ablation."""
    parser = argparse.ArgumentParser(
        description="Run prompt engineering ablation for CLIP/SigLIP models."
    )
    add_logging_arguments(parser)
    parser.add_argument("--config", required=True, help="Base multimodal YAML config.")
    parser.add_argument("--dataset", required=True, help="Path to dataset CSV.")
    parser.add_argument(
        "--output-dir",
        default="results/prompt_ablation",
        help="Destination directory for ablation outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the prompt ablation CLI."""
    args = build_parser().parse_args(argv)
    configure_logging_from_args(args)
    run_prompt_ablation(args.config, args.dataset, args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
