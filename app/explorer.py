"""Interactive Streamlit explorer for CompCars experiments and retrieval.

Run with:
    streamlit run app/explorer.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.reporting import (
    EmbeddingIndex,
    build_comparison_table,
    load_metrics_jsonl,
)


def _render_leaderboard_tab(st: Any, results_root: Path) -> None:
    """Render experiment comparison table and training curves."""
    df = build_comparison_table(results_root)
    if df.empty:
        st.info(f"No experiments found under `{results_root}`.")
        return

    st.subheader("Experiment Leaderboard")
    st.dataframe(df, use_container_width=True)

    selected_path = st.selectbox("Inspect metrics.jsonl for run:", df["path"].tolist())
    if selected_path:
        events = load_metrics_jsonl(Path(selected_path) / "metrics.jsonl")
        metric_rows = [
            {"epoch": ev.get("epoch", i), **ev.get("metrics", {})}
            for i, ev in enumerate(events)
            if ev.get("event") == "metric" and isinstance(ev.get("metrics"), dict)
        ]
        if metric_rows:
            mdf = pd.DataFrame(metric_rows).set_index("epoch")
            st.line_chart(mdf)
        else:
            st.caption("No epoch metric events recorded for this run.")


def _render_cluster_tab(st: Any, exp_dir: Path) -> None:
    """Render 2-D scatter plot of reduced embeddings and cluster assignments."""
    phase = st.radio("Phase", ("finetuned", "baseline"), horizontal=True)
    red_path = exp_dir / f"{phase}_reduced_embeddings.npz"
    clu_path = exp_dir / f"{phase}_cluster_labels.npz"
    if not red_path.exists() or not clu_path.exists():
        st.info(
            f"Run Stage 2 first to generate `{red_path.name}` and `{clu_path.name}`."
        )
        return

    red_data = np.load(red_path)
    clu_data = np.load(clu_path)
    red_key = st.selectbox("Reduction method", list(red_data.files))
    clu_key = st.selectbox("Clustering method", list(clu_data.files))

    coords = red_data[red_key]
    labels = clu_data[clu_key]
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, s=18, cmap="tab20")
    ax.set_title(f"{phase.title()} ({red_key.upper()} + {clu_key.upper()})")
    fig.colorbar(scatter, ax=ax, label="Cluster ID")
    st.pyplot(fig)
    plt.close(fig)


def _render_retrieval_tab(st: Any, exp_dir: Path) -> None:
    """Render cosine-similarity nearest-neighbor retrieval."""
    phase = st.radio(
        "Embedding phase", ("finetuned", "baseline"), horizontal=True, key="ret_phase"
    )
    try:
        index = EmbeddingIndex.from_experiment_dir(exp_dir, phase=phase)
    except FileNotFoundError as exc:
        st.info(str(exc))
        return

    sample_idx = int(
        st.number_input(
            "Query sample index",
            min_value=0,
            max_value=max(0, index.embeddings.shape[0] - 1),
            value=0,
        )
    )
    top_k = int(st.slider("Top-K matches", min_value=1, max_value=12, value=5))
    matches = index.query_sample(sample_idx, top_k=top_k)

    rows = [
        {
            "rank": rank,
            "index": m.index,
            "class": m.class_name,
            "cosine_similarity": round(m.score, 4),
            "image": m.image_paths[0] if m.image_paths else "",
        }
        for rank, m in enumerate(matches, start=1)
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def run_app() -> None:
    """Launch the Streamlit explorer interface."""
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Streamlit is required to run app/explorer.py. "
            "Install it with: uv pip install streamlit"
        ) from exc

    st.set_page_config(page_title="CompCars Explorer", layout="wide")
    st.title("CompCars Deep Learning Explorer")

    results_root = Path(st.sidebar.text_input("Results directory", "results"))
    exp_dir = Path(
        st.sidebar.text_input(
            "Experiment directory (for Cluster & Retrieval)",
            str(results_root / "latest"),
        )
    )

    tab_board, tab_clusters, tab_retrieval = st.tabs(
        ["Leaderboard & Metrics", "Cluster Explorer", "Similarity Retrieval"]
    )
    with tab_board:
        _render_leaderboard_tab(st, results_root)
    with tab_clusters:
        _render_cluster_tab(st, exp_dir)
    with tab_retrieval:
        _render_retrieval_tab(st, exp_dir)


if __name__ == "__main__":  # pragma: no cover
    run_app()
