"""Command-line interface for unified reporting and embedding retrieval."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from src.utils.logging import (
    add_logging_arguments,
    configure_logging_from_args,
    get_logger,
)

from .experiments import export_report
from .retrieval import EmbeddingIndex

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``compcars-report``."""
    parser = argparse.ArgumentParser(
        description="Summarize CompCars experiments and query embedding similarity.",
    )
    add_logging_arguments(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    summarize = subparsers.add_parser(
        "summarize", help="Aggregate results.json files into summary.csv and report.md."
    )
    summarize.add_argument(
        "--root",
        default="results",
        help="Root directory containing experiment outputs (default: results).",
    )
    summarize.add_argument(
        "--output-dir",
        default="results/reports",
        help="Destination directory for summary.csv and report.md.",
    )

    query = subparsers.add_parser(
        "query", help="Retrieve top-K nearest vehicles for an indexed sample."
    )
    query.add_argument(
        "--experiment-dir",
        required=True,
        help="Experiment directory containing embeddings.",
    )
    query.add_argument(
        "--sample-index",
        type=int,
        required=True,
        help="Zero-based index of the query sample.",
    )
    query.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of nearest neighbors to return (default: 5).",
    )
    query.add_argument(
        "--phase",
        choices=("finetuned", "baseline"),
        default="finetuned",
        help="Embedding phase to search (default: finetuned).",
    )

    probe = subparsers.add_parser(
        "invariance-probe",
        help="Evaluate granularity hierarchy metrics for an experiment.",
    )
    probe.add_argument(
        "--experiment-dir",
        required=True,
        help="Experiment directory containing embeddings and split_metadata.json.",
    )
    probe.add_argument(
        "--phase",
        choices=("finetuned", "baseline"),
        default="finetuned",
        help="Embedding phase to analyze (default: finetuned).",
    )
    probe.add_argument(
        "--levels",
        default=None,
        help="Optional comma-separated granularities (e.g. make,model,model+year).",
    )
    probe.add_argument(
        "--output",
        default=None,
        help=(
            "Optional JSON output path "
            "(default: <experiment-dir>/invariance_probe.json)."
        ),
    )

    q_img = subparsers.add_parser(
        "query-image",
        help="Embed a raw vehicle image and retrieve top-K forensic matches.",
    )
    q_img.add_argument(
        "--experiment-dir",
        required=True,
        help="Stage 1/2 experiment directory with model.pth and embeddings.",
    )
    q_img.add_argument(
        "--image",
        required=True,
        help="Path to the query vehicle image.",
    )
    q_img.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of nearest neighbors to return (default: 5).",
    )
    q_img.add_argument(
        "--phase",
        choices=("finetuned", "baseline"),
        default="finetuned",
        help="Embedding phase to search (default: finetuned).",
    )
    q_img.add_argument(
        "--rerank",
        action="store_true",
        help="Apply k-reciprocal re-ranking over retrieved similarities.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``compcars-report`` CLI commands."""
    args = build_parser().parse_args(argv)
    configure_logging_from_args(args)

    if args.command == "summarize":
        outputs = export_report(args.root, args.output_dir)
        logger.info(
            "Report exported",
            extra={k: str(v) for k, v in outputs.items()},
        )
        return 0

    if args.command == "invariance-probe":
        from src.evaluation.invariance_probe import run_invariance_probe

        levels = (
            [lv.strip() for lv in args.levels.split(",") if lv.strip()]
            if args.levels
            else None
        )
        report = run_invariance_probe(
            args.experiment_dir,
            phase=args.phase,
            levels=levels,
            output_path=args.output,
        )
        logger.info(
            "Invariance probe complete",
            extra={
                "output_path": report["output_path"],
                "levels": sorted(report["granularity_hierarchy"].keys()),
            },
        )
        return 0

    if args.command == "query-image":
        import json
        from pathlib import Path

        import numpy as np
        import torch
        from PIL import Image

        from src.data.transforms import create_standard_transform
        from src.evaluation.retrieval_benchmark import k_reciprocal_rerank
        from src.models.backbone_factory import build_vision_backbone

        exp_dir = Path(args.experiment_dir)
        cfg_path = exp_dir / "config.json"
        cfg = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.exists()
            else {}
        )
        model_name = str(cfg.get("model_name", "resnet50"))
        image_size = tuple(cfg.get("image_size", (224, 224)))
        grayscale = bool(cfg.get("grayscale", False))

        backbone_res = build_vision_backbone(
            model_name,
            weights=None,
            pooling=str(cfg.get("pooling", "cls")),
        )
        ckpt_path = exp_dir / "model.pth" / "vision_model.pth"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state = ckpt.get("model_state_dict", ckpt)
            backbone_res.module.load_state_dict(state, strict=False)
        backbone_res.module.eval()

        tf = create_standard_transform(
            size=(int(image_size[0]), int(image_size[1])),
            grayscale=grayscale,
            use_bbox=False,
            augment=False,
        )
        with Image.open(args.image) as raw_img:
            tensor = tf(raw_img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            query_vec = backbone_res.module(tensor).cpu().numpy().astype(np.float32)

        index = EmbeddingIndex.from_experiment_dir(exp_dir, phase=args.phase)
        if args.rerank:
            scores = k_reciprocal_rerank(query_vec, index.embeddings)[0]
            top_indices = np.argsort(-scores)[: min(args.top_k, len(scores))]
            for rank, raw_idx in enumerate(top_indices, start=1):
                idx = int(raw_idx)
                class_name, _paths = index._describe_index(idx)
                logger.info(
                    "Match #%d: index=%d class=%s rerank_score=%.4f",
                    rank,
                    idx,
                    class_name,
                    float(scores[idx]),
                )
        else:
            matches = index.query_vector(query_vec[0], top_k=args.top_k)
            for rank, match in enumerate(matches, start=1):
                logger.info(
                    "Match #%d: index=%d class=%s score=%.4f",
                    rank,
                    match.index,
                    match.class_name,
                    match.score,
                )
        return 0

    index = EmbeddingIndex.from_experiment_dir(args.experiment_dir, phase=args.phase)
    matches = index.query_sample(args.sample_index, top_k=args.top_k)
    for rank, match in enumerate(matches, start=1):
        logger.info(
            "Match #%d: index=%d class=%s score=%.4f",
            rank,
            match.index,
            match.class_name,
            match.score,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
