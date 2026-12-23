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

    index = EmbeddingIndex.from_experiment_dir(
        args.experiment_dir, phase=args.phase
    )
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
