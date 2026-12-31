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
