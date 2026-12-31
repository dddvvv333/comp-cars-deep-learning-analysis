"""Interactive Streamlit explorer for CompCars experiments and retrieval.

Supports experiment leaderboards, interactive 2-D/3-D Plotly cluster scatter
plots (with Matplotlib fallback), optional FAISS similarity retrieval, and
vehicle image thumbnails.

Run with:
    streamlit run app/explorer.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.reporting import (
    EmbeddingIndex,
    build_comparison_table,
    load_metrics_jsonl,
)


def _resolve_image_path(raw_path: str, data_root: Path | None) -> Path | None:
    """Resolve an image path directly or relative to ``data_root``."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    if data_root is not None:
        rel_candidate = data_root / raw_path
        if rel_candidate.is_file():
            return rel_candidate
    return None


def _load_sample_labels(exp_dir: Path, n_samples: int) -> list[str]:
    """Load optional per-sample class names from ``split_metadata.json``."""
    meta_path = exp_dir / "split_metadata.json"
    if not meta_path.exists():
        return [f"sample_{i}" for i in range(n_samples)]
    try:
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        samples = meta.get("samples")
        if isinstance(samples, list) and len(samples) == n_samples:
            return [
                str(entry[0]) if isinstance(entry, (list, tuple)) and entry else ""
                for entry in samples
            ]
    except Exception:
        pass
    return [f"sample_{i}" for i in range(n_samples)]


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
        run_dir = Path(selected_path)
        events = load_metrics_jsonl(run_dir / "metrics.jsonl")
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

        results_file = run_dir / "results.json"
        if results_file.exists():
            try:
                raw_res: dict[str, Any] = json.loads(
                    results_file.read_text(encoding="utf-8")
                )
                phase = raw_res.get("finetuned_analysis") or raw_res.get(
                    "baseline_analysis"
                )
                if isinstance(phase, dict):
                    ret = phase.get("retrieval_evaluation")
                    if isinstance(ret, dict):
                        st.markdown("#### Retrieval & Verification Metrics")
                        ver = ret.get("verification", {})
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Val mAP", f"{float(ret.get('mAP', 0.0)):.4f}")
                        c2.metric(
                            "Val Recall@1", f"{float(ret.get('recall@1', 0.0)):.4f}"
                        )
                        c3.metric("ROC-AUC", f"{float(ver.get('roc_auc', 0.0)):.4f}")
                        c4.metric("EER", f"{float(ver.get('eer', 1.0)):.4f}")
                        cmc = ret.get("cmc")
                        if isinstance(cmc, list) and cmc:
                            st.line_chart(pd.DataFrame({"CMC": cmc}))

                    topo = phase.get("reduction", {}).get("topology_metrics")
                    if isinstance(topo, dict) and topo:
                        st.markdown("#### Manifold Topology Preservation")
                        st.dataframe(
                            pd.DataFrame.from_dict(topo, orient="index"),
                            use_container_width=True,
                        )
            except Exception:
                pass


def _render_cluster_tab(st: Any, exp_dir: Path) -> None:
    """Render interactive 2-D/3-D scatter plot of reduced embeddings and clusters."""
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
    use_3d = False
    if coords.ndim == 2 and coords.shape[1] >= 3:
        use_3d = bool(st.checkbox("3-D scatter plot", value=False))

    sample_classes = _load_sample_labels(exp_dir, int(coords.shape[0]))
    plot_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "cluster": labels.astype(str),
            "class": sample_classes,
            "sample_index": np.arange(coords.shape[0]),
        }
    )
    if use_3d:
        plot_df["z"] = coords[:, 2]

    title = f"{phase.title()} ({red_key.upper()} + {clu_key.upper()})"
    try:
        import plotly.express as px

        if use_3d:
            fig_plotly = px.scatter_3d(
                plot_df,
                x="x",
                y="y",
                z="z",
                color="cluster",
                hover_data=["sample_index", "class", "cluster"],
                title=title,
            )
        else:
            fig_plotly = px.scatter(
                plot_df,
                x="x",
                y="y",
                color="cluster",
                hover_data=["sample_index", "class", "cluster"],
                title=title,
            )
        st.plotly_chart(fig_plotly, use_container_width=True)
    except ImportError:
        fig = plt.figure(figsize=(7, 5))
        if use_3d:
            ax = fig.add_subplot(111, projection="3d")
            scatter = ax.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2], c=labels, s=18, cmap="tab20"
            )
        else:
            ax = fig.add_subplot(111)
            scatter = ax.scatter(
                coords[:, 0], coords[:, 1], c=labels, s=18, cmap="tab20"
            )
        ax.set_title(title)
        fig.colorbar(scatter, ax=ax, label="Cluster ID")
        st.pyplot(fig)
        plt.close(fig)


def _render_retrieval_tab(
    st: Any,
    exp_dir: Path,
    *,
    data_root: Path | None = None,
    backend: Literal["auto", "numpy", "faiss"] = "auto",
) -> None:
    """Render cosine-similarity nearest-neighbor retrieval with thumbnails."""
    phase = st.radio(
        "Embedding phase", ("finetuned", "baseline"), horizontal=True, key="ret_phase"
    )
    try:
        index = EmbeddingIndex.from_experiment_dir(
            exp_dir, phase=phase, backend=backend
        )
    except (FileNotFoundError, ImportError) as exc:
        st.info(str(exc))
        return

    st.caption(f"Retrieval backend: `{index.backend}`")
    sample_idx = int(
        st.number_input(
            "Query sample index",
            min_value=0,
            max_value=max(0, index.embeddings.shape[0] - 1),
            value=0,
        )
    )
    top_k = int(st.slider("Top-K matches", min_value=1, max_value=12, value=5))

    query_class, query_paths = index._describe_index(sample_idx)
    if query_paths:
        q_img_path = _resolve_image_path(query_paths[0], data_root)
        if q_img_path is not None:
            with Image.open(q_img_path) as q_img:
                st.image(
                    q_img,
                    caption=f"Query #{sample_idx}: {query_class}",
                    width=220,
                )

    matches = index.query_sample(sample_idx, top_k=top_k)

    thumb_paths = [
        _resolve_image_path(m.image_paths[0], data_root) if m.image_paths else None
        for m in matches
    ]
    if any(p is not None for p in thumb_paths):
        cols = st.columns(min(len(matches), 4))
        for i, (match, img_path) in enumerate(zip(matches, thumb_paths, strict=True)):
            with cols[i % len(cols)]:
                if img_path is not None:
                    with Image.open(img_path) as img:
                        st.image(
                            img,
                            caption=f"#{i + 1} {match.class_name} ({match.score:.4f})",
                            use_container_width=True,
                        )
                else:
                    st.caption(
                        f"#{i + 1} {match.class_name} "
                        f"({match.score:.4f}) — image missing"
                    )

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
    raw_data_root = st.sidebar.text_input("Data root (optional, for thumbnails)", "")
    data_root = Path(raw_data_root) if raw_data_root.strip() else None
    backend_choice = st.sidebar.selectbox(
        "Retrieval backend",
        ("auto", "numpy", "faiss"),
        index=0,
    )

    tab_board, tab_clusters, tab_retrieval = st.tabs(
        ["Leaderboard & Metrics", "Cluster Explorer", "Similarity Retrieval"]
    )
    with tab_board:
        _render_leaderboard_tab(st, results_root)
    with tab_clusters:
        _render_cluster_tab(st, exp_dir)
    with tab_retrieval:
        _render_retrieval_tab(
            st,
            exp_dir,
            data_root=data_root,
            backend=backend_choice,
        )


if __name__ == "__main__":  # pragma: no cover
    run_app()
