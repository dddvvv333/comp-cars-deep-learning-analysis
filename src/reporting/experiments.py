"""Experiment discovery, metric aggregation, and Markdown/CSV reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = [
    "ExperimentSummary",
    "build_comparison_table",
    "discover_experiments",
    "export_report",
    "load_metrics_jsonl",
    "render_markdown_report",
]


@dataclass
class ExperimentSummary:
    """Standardized summary row for a Stage 1 or Stage 2 experiment run."""

    name: str
    stage: str
    path: str
    model_name: str | None = None
    objective: str | None = None
    metric_name: str | None = None
    baseline_metric: float | None = None
    finetuned_metric: float | None = None
    best_reduction: str | None = None
    best_clustering: str | None = None
    best_ari: float | None = None
    best_nmi: float | None = None
    best_silhouette: float | None = None
    best_purity: float | None = None
    test_ari: float | None = None
    test_nmi: float | None = None
    test_silhouette: float | None = None
    test_purity: float | None = None
    val_map: float | None = None
    val_recall_at_1: float | None = None
    test_map: float | None = None
    test_recall_at_1: float | None = None
    test_eer: float | None = None
    package_version: str | None = None
    git_commit: str | None = None


def load_metrics_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read structured JSONL events from a ``metrics.jsonl`` file.

    Args:
        path: Path to ``metrics.jsonl``.

    Returns:
        List of parsed JSON event dictionaries (empty if file is missing).
    """
    metrics_path = Path(path)
    if not metrics_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(json.loads(stripped))
    return records


def _extract_best_clustering_row(
    analysis: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return the highest-ARI row from a Stage 2 analysis dict."""
    if not isinstance(analysis, dict):
        return None
    clustering = analysis.get("clustering", {})
    if not isinstance(clustering, dict):
        return None
    rows = clustering.get("comparison_df")
    if not isinstance(rows, list) or not rows:
        return None
    return max(
        (r for r in rows if isinstance(r, dict)),
        key=lambda r: float(r.get("adjusted_rand_score", -1.0)),
        default=None,
    )


def _summarize_results_file(results_path: Path) -> ExperimentSummary | None:
    """Parse a single ``results.json`` into an ``ExperimentSummary``."""
    try:
        raw: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    exp_dir = results_path.parent
    config = raw.get("config", {}) if isinstance(raw.get("config"), dict) else {}
    orig_cfg = (
        raw.get("original_config", {})
        if isinstance(raw.get("original_config"), dict)
        else {}
    )
    provenance = (
        raw.get("provenance", {}) if isinstance(raw.get("provenance"), dict) else {}
    )

    model_name = config.get("model_name") or orig_cfg.get("model_name")
    objective = config.get("objective") or orig_cfg.get("objective")
    is_stage2 = "baseline_analysis" in raw or "finetuned_analysis" in raw

    if is_stage2:
        phase = (
            raw.get("finetuned_analysis")
            if isinstance(raw.get("finetuned_analysis"), dict)
            else raw.get("baseline_analysis")
        )
        red_info = phase.get("reduction", {}) if isinstance(phase, dict) else {}
        clu_info = phase.get("clustering", {}) if isinstance(phase, dict) else {}
        best_row = _extract_best_clustering_row(phase)
        test_eval = (
            phase.get("test_evaluation", {}) if isinstance(phase, dict) else {}
        )
        test_metrics = (
            test_eval.get("metrics", {}) if isinstance(test_eval, dict) else {}
        )
        val_ret = (
            phase.get("retrieval_evaluation", {}) if isinstance(phase, dict) else {}
        )
        test_ret = (
            phase.get("test_retrieval_evaluation", {})
            if isinstance(phase, dict)
            else {}
        )
        test_ver = (
            test_ret.get("verification", {}) if isinstance(test_ret, dict) else {}
        )
        return ExperimentSummary(
            name=str(raw.get("experiment_name", exp_dir.name)),
            stage="stage2",
            path=str(exp_dir),
            model_name=str(model_name) if model_name is not None else None,
            objective=str(objective) if objective is not None else None,
            best_reduction=(
                str(red_info.get("best_method"))
                if red_info.get("best_method") is not None
                else None
            ),
            best_clustering=(
                str(clu_info.get("best_method"))
                if clu_info.get("best_method") is not None
                else None
            ),
            test_ari=(
                float(test_metrics["adjusted_rand_score"])
                if "adjusted_rand_score" in test_metrics
                else None
            ),
            test_nmi=(
                float(test_metrics["normalized_mutual_info"])
                if "normalized_mutual_info" in test_metrics
                else None
            ),
            test_silhouette=(
                float(test_metrics["silhouette_score"])
                if "silhouette_score" in test_metrics
                else None
            ),
            test_purity=(
                float(test_metrics["purity"]) if "purity" in test_metrics else None
            ),
            best_ari=(
                float(best_row["adjusted_rand_score"])
                if best_row and best_row.get("adjusted_rand_score") is not None
                else None
            ),
            best_nmi=(
                float(best_row["normalized_mutual_info"])
                if best_row and best_row.get("normalized_mutual_info") is not None
                else None
            ),
            best_silhouette=(
                float(best_row["silhouette_score"])
                if best_row and best_row.get("silhouette_score") is not None
                else None
            ),
            best_purity=(
                float(best_row["purity"])
                if best_row and best_row.get("purity") is not None
                else None
            ),
            val_map=(
                float(val_ret["mAP"])
                if isinstance(val_ret, dict) and val_ret.get("mAP") is not None
                else None
            ),
            val_recall_at_1=(
                float(val_ret["recall@1"])
                if isinstance(val_ret, dict) and val_ret.get("recall@1") is not None
                else None
            ),
            test_map=(
                float(test_ret["mAP"])
                if isinstance(test_ret, dict) and test_ret.get("mAP") is not None
                else None
            ),
            test_recall_at_1=(
                float(test_ret["recall@1"])
                if isinstance(test_ret, dict) and test_ret.get("recall@1") is not None
                else None
            ),
            test_eer=(
                float(test_ver["eer"])
                if isinstance(test_ver, dict) and test_ver.get("eer") is not None
                else None
            ),
            package_version=provenance.get("package_version"),
            git_commit=provenance.get("git_commit"),
        )

    summary = raw.get("summary", {}) if isinstance(raw.get("summary"), dict) else {}
    metric_name = summary.get("metric_name")
    base_val = (
        summary.get(f"baseline_{metric_name}") if isinstance(metric_name, str) else None
    )
    ft_val = (
        summary.get(f"finetuned_{metric_name}")
        if isinstance(metric_name, str)
        else None
    )
    return ExperimentSummary(
        name=str(raw.get("experiment_name", exp_dir.name)),
        stage="stage1",
        path=str(exp_dir),
        model_name=str(model_name) if model_name is not None else None,
        objective=str(objective) if objective is not None else None,
        metric_name=str(metric_name) if metric_name is not None else None,
        baseline_metric=float(base_val) if base_val is not None else None,
        finetuned_metric=float(ft_val) if ft_val is not None else None,
        package_version=provenance.get("package_version"),
        git_commit=provenance.get("git_commit"),
    )


def discover_experiments(root_dir: str | Path) -> list[ExperimentSummary]:
    """Recursively discover Stage 1 and Stage 2 experiment summaries.

    Args:
        root_dir: Root directory to scan for ``results.json`` files.

    Returns:
        Sorted list of :class:`ExperimentSummary` records.
    """
    root = Path(root_dir)
    if not root.exists():
        return []
    summaries: list[ExperimentSummary] = []
    for results_file in sorted(root.rglob("results.json")):
        item = _summarize_results_file(results_file)
        if item is not None:
            summaries.append(item)
    summaries.sort(key=lambda s: (s.stage, s.name))
    return summaries


def build_comparison_table(root_dir: str | Path) -> pd.DataFrame:
    """Build a tidy comparison DataFrame for all experiments under ``root_dir``."""
    summaries = discover_experiments(root_dir)
    if not summaries:
        return pd.DataFrame(columns=list(ExperimentSummary.__dataclass_fields__.keys()))
    return pd.DataFrame([asdict(s) for s in summaries])


def render_markdown_report(df: pd.DataFrame) -> str:
    """Render an experiment comparison DataFrame as a Markdown table."""
    if df.empty:
        return "# Experiment Report\n\nNo experiments found.\n"

    columns = [
        "stage",
        "name",
        "model_name",
        "objective",
        "metric_name",
        "baseline_metric",
        "finetuned_metric",
        "best_reduction",
        "best_clustering",
        "best_ari",
        "best_nmi",
        "best_silhouette",
        "best_purity",
        "val_map",
        "test_map",
    ]
    present = [col for col in columns if col in df.columns]
    lines = [
        "# Experiment Report",
        "",
        "| " + " | ".join(present) + " |",
        "| " + " | ".join("---" for _ in present) + " |",
    ]
    for _, row in df[present].iterrows():
        formatted: list[str] = []
        for col in present:
            val = row[col]
            if pd.isna(val) or val is None:
                formatted.append("-")
            elif isinstance(val, float):
                formatted.append(f"{val:.4f}")
            else:
                formatted.append(str(val))
        lines.append("| " + " | ".join(formatted) + " |")
    lines.append("")
    return "\n".join(lines)


def export_report(
    root_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write ``summary.csv`` and ``report.md`` for experiments under ``root_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build_comparison_table(root_dir)

    csv_path = out_dir / "summary.csv"
    md_path = out_dir / "report.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(render_markdown_report(df), encoding="utf-8")
    return {"summary_csv": csv_path, "report_md": md_path}
