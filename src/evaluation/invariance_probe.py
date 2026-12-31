"""Perturbation-invariance and class-granularity hierarchy diagnostic probe.

Strictly PyTorch-free (pure NumPy, Pillow, pandas, and stdlib) so Stage 2
CPU environments and ``compcars-report`` stay lightweight.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from src.config.defaults import DEFAULT_SEED
from src.utils.json_utils import safe_json_dump

__all__ = [
    "PERTURBATION_REGISTRY",
    "apply_color_shift_perturbation",
    "apply_degradation_perturbation",
    "apply_occlusion_perturbation",
    "apply_sticker_perturbation",
    "evaluate_granularity_hierarchy",
    "evaluate_perturbation_invariance",
    "run_invariance_probe",
]


def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """Return row-wise L2-normalized float32 embeddings."""
    arr = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    result: np.ndarray = arr / norms
    return result


def _loo_rank1(norm_embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Compute leave-one-out Rank-1 nearest-neighbor accuracy."""
    sim = norm_embeddings @ norm_embeddings.T
    np.fill_diagonal(sim, -np.inf)
    nn_idx = np.argmax(sim, axis=1)
    return float(np.mean(labels[nn_idx] == labels))


def apply_sticker_perturbation(
    image: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Overlay 2–3 random colored decal rectangles simulating stickers."""
    out = image.convert("RGB").copy()
    width, height = out.size
    draw = ImageDraw.Draw(out)
    n_stickers = int(rng.integers(2, 4))
    for _ in range(n_stickers):
        rw = max(2, int(width * float(rng.uniform(0.06, 0.14))))
        rh = max(2, int(height * float(rng.uniform(0.05, 0.12))))
        x0 = int(rng.integers(0, max(1, width - rw)))
        y0 = int(rng.integers(0, max(1, height - rh)))
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        draw.rectangle([x0, y0, x0 + rw, y0 + rh], fill=color)
    return out


def apply_occlusion_perturbation(
    image: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Overlay 1–2 dark rectangular occlusion blocks."""
    out = image.convert("RGB").copy()
    width, height = out.size
    draw = ImageDraw.Draw(out)
    n_blocks = int(rng.integers(1, 3))
    for _ in range(n_blocks):
        rw = max(2, int(width * float(rng.uniform(0.12, 0.25))))
        rh = max(2, int(height * float(rng.uniform(0.12, 0.25))))
        x0 = int(rng.integers(0, max(1, width - rw)))
        y0 = int(rng.integers(0, max(1, height - rh)))
        shade = int(rng.integers(0, 40))
        draw.rectangle([x0, y0, x0 + rw, y0 + rh], fill=(shade, shade, shade))
    return out


def apply_color_shift_perturbation(
    image: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Apply random per-channel RGB gain and brightness shift."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    gains = rng.uniform(0.65, 1.35, size=(1, 1, 3)).astype(np.float32)
    shift = float(rng.uniform(-25.0, 25.0))
    shifted = np.clip(arr * gains + shift, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(shifted)


def apply_degradation_perturbation(
    image: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Apply Gaussian blur followed by low-quality JPEG compression."""
    radius = float(rng.uniform(0.8, 1.8))
    blurred = image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=25)
    buf.seek(0)
    with Image.open(buf) as reloaded:
        degraded: Image.Image = reloaded.convert("RGB").copy()
        return degraded


PERTURBATION_REGISTRY: dict[
    str, Callable[[Image.Image, np.random.Generator], Image.Image]
] = {
    "sticker": apply_sticker_perturbation,
    "occlusion": apply_occlusion_perturbation,
    "color_shift": apply_color_shift_perturbation,
    "degradation": apply_degradation_perturbation,
}


def evaluate_perturbation_invariance(
    embed_fn: Callable[[Sequence[Image.Image]], np.ndarray],
    images: Sequence[Image.Image],
    labels: np.ndarray,
    *,
    perturbations: Sequence[str] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Measure cosine similarity and Rank-1 retention under image perturbations."""
    selected = list(perturbations) if perturbations is not None else list(
        PERTURBATION_REGISTRY.keys()
    )
    lbl = np.asarray(labels)
    clean_emb = _l2_normalize(embed_fn(images))
    clean_rank1 = _loo_rank1(clean_emb, lbl)

    results: dict[str, Any] = {
        "clean_rank1": clean_rank1,
        "num_samples": len(images),
        "perturbations": {},
    }
    rng = np.random.default_rng(seed)
    for name in selected:
        if name not in PERTURBATION_REGISTRY:
            raise ValueError(
                f"Unknown perturbation '{name}'. "
                f"Expected one of {sorted(PERTURBATION_REGISTRY)}."
            )
        fn = PERTURBATION_REGISTRY[name]
        pert_images = [fn(img, rng) for img in images]
        pert_emb = _l2_normalize(embed_fn(pert_images))
        cos_sim = np.sum(clean_emb * pert_emb, axis=1)
        pert_rank1 = _loo_rank1(pert_emb, lbl)
        retention = float(pert_rank1 / clean_rank1) if clean_rank1 > 0 else 0.0
        results["perturbations"][name] = {
            "mean_cosine_similarity": float(np.mean(cos_sim)),
            "min_cosine_similarity": float(np.min(cos_sim)),
            "clean_rank1": clean_rank1,
            "perturbed_rank1": pert_rank1,
            "rank1_retention": retention,
            "rank1_drop": float(clean_rank1 - pert_rank1),
        }
    return results


def _resolve_level_labels(df: pd.DataFrame, level: str) -> pd.Series | None:
    """Resolve string labels for a granularity level, synthesizing ``model+year``."""
    if level == "model+year":
        if "model+year" in df.columns:
            return df["model+year"]
        if "model" in df.columns and "released_year" in df.columns:
            return df["model"].astype(str) + "_" + df["released_year"].astype(str)
        return None
    if level in df.columns:
        return df[level]
    return None


def evaluate_granularity_hierarchy(
    embeddings: np.ndarray,
    metadata: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    levels: Sequence[str] = ("make", "type", "model", "model+year", "vehicle_id"),
) -> dict[str, dict[str, float]]:
    """Evaluate k-NN, prototype accuracy, and cosine margins across granularities."""
    norm_emb = _l2_normalize(embeddings)
    df = metadata if isinstance(metadata, pd.DataFrame) else pd.DataFrame(metadata)
    if len(df) != len(norm_emb):
        raise ValueError(
            f"Metadata length ({len(df)}) must match embeddings ({len(norm_emb)})."
        )

    sim_matrix = norm_emb @ norm_emb.T
    report: dict[str, dict[str, float]] = {}

    for level in levels:
        series = _resolve_level_labels(df, level)
        if series is None:
            continue
        valid_mask = series.notna().to_numpy()
        if int(valid_mask.sum()) < 3:
            continue
        sub_emb = norm_emb[valid_mask]
        sub_sim = sim_matrix[np.ix_(valid_mask, valid_mask)]
        raw_labels = series.iloc[valid_mask].astype(str).to_numpy()
        unique_classes, encoded = np.unique(raw_labels, return_inverse=True)
        counts = np.bincount(encoded)
        if len(unique_classes) < 2 or int(counts.max()) < 2:
            continue

        knn_rank1 = _loo_rank1(sub_emb, encoded)

        # Prototype accuracy (mean class embedding per class)
        prototypes = np.stack(
            [sub_emb[encoded == c].mean(axis=0) for c in range(len(unique_classes))],
            axis=0,
        )
        prototypes = _l2_normalize(prototypes)
        proto_preds = np.argmax(sub_emb @ prototypes.T, axis=1)
        proto_acc = float(np.mean(proto_preds == encoded))

        # Intra- vs inter-class cosine similarity (upper triangle excluding diagonal)
        iu, ju = np.triu_indices(len(encoded), k=1)
        same_mask = encoded[iu] == encoded[ju]
        pair_sims = sub_sim[iu, ju]
        intra_mean = float(np.mean(pair_sims[same_mask])) if same_mask.any() else 0.0
        inter_mean = (
            float(np.mean(pair_sims[~same_mask])) if (~same_mask).any() else 0.0
        )

        report[level] = {
            "knn_rank1": knn_rank1,
            "prototype_accuracy": proto_acc,
            "intra_class_cosine_mean": intra_mean,
            "inter_class_cosine_mean": inter_mean,
            "cosine_margin": float(intra_mean - inter_mean),
            "num_classes": float(len(unique_classes)),
            "num_samples": float(len(encoded)),
        }
    return report


def run_invariance_probe(
    experiment_dir: str | Path,
    *,
    phase: str = "finetuned",
    levels: Sequence[str] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run granularity-hierarchy probe on an exported Stage 1 experiment directory."""
    exp_dir = Path(experiment_dir)
    emb_path = exp_dir / f"{phase}_embeddings.npy"
    meta_path = exp_dir / "split_metadata.json"
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {emb_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Split metadata file not found: {meta_path}")

    embeddings = np.load(emb_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = meta.get("samples", [])
    selected_levels = (
        tuple(levels)
        if levels is not None
        else ("make", "type", "model", "model+year", "vehicle_id")
    )
    hierarchy = evaluate_granularity_hierarchy(
        embeddings, samples, levels=selected_levels
    )
    report: dict[str, Any] = {
        "experiment_dir": str(exp_dir),
        "phase": phase,
        "num_samples": int(len(embeddings)),
        "granularity_hierarchy": hierarchy,
    }
    target = Path(output_path) if output_path is not None else exp_dir / (
        "invariance_probe.json"
    )
    safe_json_dump(report, target)
    report["output_path"] = str(target)
    return report
