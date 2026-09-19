"""Evaluation, explainability (Grad-CAM), and publication-grade plotting utilities."""

from .gradcam import GradCAM, overlay_cam_on_gray, plot_gradcam_grid
from .metrics import (
    DEFAULT_CLASS_NAMES,
    aggregate_seed_results,
    benchmark_latency,
    evaluate_checkpoint,
    load_model_from_checkpoint,
    profile_model_complexity,
)
from .plots import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_learning_curves,
    plot_pareto_and_stress,
    plot_preprocessing_grid,
    plot_tsne_comparison,
)

__all__ = [
    "DEFAULT_CLASS_NAMES",
    "GradCAM",
    "aggregate_seed_results",
    "benchmark_latency",
    "evaluate_checkpoint",
    "load_model_from_checkpoint",
    "overlay_cam_on_gray",
    "plot_class_distribution",
    "plot_confusion_matrices",
    "plot_gradcam_grid",
    "plot_learning_curves",
    "plot_pareto_and_stress",
    "plot_preprocessing_grid",
    "plot_tsne_comparison",
    "profile_model_complexity",
]
