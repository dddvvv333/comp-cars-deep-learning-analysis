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
