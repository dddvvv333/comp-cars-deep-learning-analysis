"""PyTorch-free evaluation probes for invariance, granularity, and retrieval."""

from __future__ import annotations

from .invariance_probe import (
    PERTURBATION_REGISTRY,
    apply_color_shift_perturbation,
    apply_degradation_perturbation,
    apply_occlusion_perturbation,
    apply_sticker_perturbation,
    evaluate_granularity_hierarchy,
    evaluate_perturbation_invariance,
    run_invariance_probe,
)
from .retrieval_benchmark import (
    alpha_query_expansion,
    evaluate_cross_view_retrieval,
    evaluate_retrieval,
    evaluate_verification_calibration,
    k_reciprocal_rerank,
    run_retrieval_benchmark,
)

__all__ = [
    "PERTURBATION_REGISTRY",
    "alpha_query_expansion",
    "apply_color_shift_perturbation",
    "apply_degradation_perturbation",
    "apply_occlusion_perturbation",
    "apply_sticker_perturbation",
    "evaluate_cross_view_retrieval",
    "evaluate_granularity_hierarchy",
    "evaluate_perturbation_invariance",
    "evaluate_retrieval",
    "evaluate_verification_calibration",
    "k_reciprocal_rerank",
    "run_invariance_probe",
    "run_retrieval_benchmark",
]
