"""Publication-quality 300-DPI Matplotlib/Seaborn plot generators (Figs 1, 2, 4, 5, 7, 8)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib

if "matplotlib.pyplot" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE

from src.evaluation.ieee_style import (
    IEEE_CLASS_COLORS,
    IEEE_DOUBLE_COL_WIDTH,
    IEEE_GRID_COLOR,
    IEEE_MODEL_COLORS,
    IEEE_MODEL_LINESTYLES,
    IEEE_MODEL_MARKERS,
    IEEE_SPINE_COLOR,
    add_panel_tag,
    ieee_style_context,
    save_ieee_dual,
)

DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

MODEL_COLORS: dict[str, str] = dict(IEEE_MODEL_COLORS)

CLASS_PALETTE: list[str] = list(IEEE_CLASS_COLORS)

SOURCE_PALETTE: list[str] = [
    "#475569",
    "#0072B2",
    "#009E73",
    "#D55E00",
]


def _format_class_label(name: str) -> str:
    """Convert snake/kebab class ID into clean academic title text."""
    return str(name).replace("_", " ").replace("-", " ").title()


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean IEEE publication styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(IEEE_SPINE_COLOR)
    ax.spines["bottom"].set_color(IEEE_SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color=IEEE_GRID_COLOR, alpha=0.75)
        ax.set_axisbelow(True)


def _finalize_figure(
    fig: plt.Figure,
    save_path: str | Path,
    dpi: int,
    pdf_path: str | Path | None = None,
) -> Path:
    """Save figure at target DPI (plus optional vector PDF) and close figure cleanly."""
    out_png, _ = save_ieee_dual(fig, save_path, pdf_path=pdf_path, dpi=dpi)
    return out_png


# ---------------------------------------------------------------------------
# Figure 1: Grouped Bar Chart of 6-Class Sample Distribution Across Sources
# ---------------------------------------------------------------------------
def plot_class_distribution(
    counts_by_source: dict[str, dict[str, int] | Sequence[int]],
    save_path: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    title: str = "6-Class Sample Distribution Before and After Enrichment and Augmentation",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot Fig 1: grouped bar chart comparing sample counts per class across data stages."""
    if not counts_by_source:
        raise ValueError("counts_by_source must not be empty.")

    source_names = list(counts_by_source.keys())
    n_classes = len(class_names)
    n_sources = len(source_names)

    matrix = np.zeros((n_sources, n_classes), dtype=np.int64)
    for s_idx, s_name in enumerate(source_names):
        entry = counts_by_source[s_name]
        if isinstance(entry, dict):
            for c_idx, cls in enumerate(class_names):
                matrix[s_idx, c_idx] = int(entry.get(cls, 0))
        else:
            if len(entry) != n_classes:
                raise ValueError(
                    f"Source '{s_name}' length {len(entry)} does not match {n_classes} classes."
                )
            matrix[s_idx] = np.asarray(entry, dtype=np.int64)

    with ieee_style_context():
        fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor="white")
        x = np.arange(n_classes, dtype=np.float64)
        total_width = 0.78
        bar_width = total_width / max(1, n_sources)

        for s_idx, s_name in enumerate(source_names):
            offset = (s_idx - (n_sources - 1) / 2.0) * bar_width
            color = SOURCE_PALETTE[s_idx % len(SOURCE_PALETTE)]
            bars = ax.bar(
                x + offset,
                matrix[s_idx],
                width=bar_width * 0.92,
                label=s_name,
                color=color,
                edgecolor="#1E293B",
                linewidth=0.4,
            )
            for bar in bars:
                height = int(bar.get_height())
                ax.annotate(
                    f"{height}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1E293B",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [_format_class_label(c) for c in class_names],
            fontsize=9.5,
            rotation=15,
            ha="right",
        )
        ax.set_ylabel("Number of Images", fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0F172A", pad=12)
        ax.set_ylim(0, max(1, int(matrix.max())) * 1.15)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)
        _style_axis(ax, grid_axis="y")
        fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Figure 2: 3-Channel Feature Fusion & Reflect vs Zero-Padding Grid
# ---------------------------------------------------------------------------
def _to_gray_224(image: np.ndarray) -> np.ndarray:
    """Normalize input image array into (224, 224) uint8 grayscale."""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max() <= 1.0 and arr.min() >= 0.0 else 1.0
        arr_u8 = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if arr_u8.ndim == 3:
        if arr_u8.shape[2] == 1:
            arr_u8 = arr_u8[:, :, 0]
        else:
            arr_u8 = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)

    if arr_u8.shape != (224, 224):
        arr_u8 = cv2.resize(arr_u8, (224, 224), interpolation=cv2.INTER_LINEAR)
    return arr_u8


def _compute_fusion_channels(gray_224: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute C0 (Gray), C1 (CLAHE), and C2 (Bilateral + Sobel magnitude) per Contract 2.4."""
    try:
        from src.datasets.transforms import apply_input_mode

        fused = apply_input_mode(gray_224, input_mode="fusion_3ch")
        return fused[:, :, 0], fused[:, :, 1], fused[:, :, 2]
    except Exception:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        c1 = clahe.apply(gray_224)
        blur = cv2.bilateralFilter(gray_224, d=5, sigmaColor=35, sigmaSpace=35)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        c2 = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
        return gray_224.copy(), c1, c2


def _rotate_image(gray_224: np.ndarray, angle: float, border_mode: int) -> np.ndarray:
    """Rotate 224x224 grayscale image with explicit OpenCV borderMode."""
    if border_mode == cv2.BORDER_REFLECT_101:
        try:
            from src.datasets.transforms import rotate_and_flip_reflect

            return rotate_and_flip_reflect(gray_224, angle=angle, flip_h=False, flip_v=False)
        except Exception:
            pass
    h, w = gray_224.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(gray_224, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=border_mode)


def plot_preprocessing_grid(
    samples: list[dict[str, Any]],
    save_path: str | Path,
    angle: float = 30.0,
    title: str = "3-Channel Feature Fusion and Reflect-101 vs Zero-Padding Rotation",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot Fig 2: [Original | C0 Gray | C1 CLAHE | C2 Bilateral+Sobel | Reflect Rot | Zero-Pad Rot]."""
    if not samples:
        raise ValueError("samples must contain at least one entry.")

    col_headers = [
        "Original",
        "C0: Grayscale",
        "C1: CLAHE",
        "C2: Bilateral + Sobel",
        f"Rotate +{angle:.0f} deg (Reflect-101)",
        f"Rotate +{angle:.0f} deg (Zero-Pad)",
    ]
    n_rows = len(samples)
    n_cols = len(col_headers)

    with ieee_style_context():
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(2.6 * n_cols, 2.7 * n_rows),
            squeeze=False,
            facecolor="white",
        )

        for col_idx, header in enumerate(col_headers):
            axes[0, col_idx].set_title(header, fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)

        for row_idx, sample in enumerate(samples):
            raw_img = sample.get("image") if "image" in sample else sample.get("gray")
            if raw_img is None:
                raise KeyError("Each sample dict must provide 'image' (or 'gray').")
            gray_224 = _to_gray_224(raw_img)

            if "fusion_3ch" in sample:
                fused = np.asarray(sample["fusion_3ch"])
                c0, c1, c2 = fused[:, :, 0], fused[:, :, 1], fused[:, :, 2]
            else:
                c0, c1, c2 = _compute_fusion_channels(gray_224)

            rot_reflect = (
                np.asarray(sample["rot_reflect"])
                if "rot_reflect" in sample
                else _rotate_image(gray_224, angle=angle, border_mode=cv2.BORDER_REFLECT_101)
            )
            rot_zero = (
                np.asarray(sample["rot_zero"])
                if "rot_zero" in sample
                else _rotate_image(gray_224, angle=angle, border_mode=cv2.BORDER_CONSTANT)
            )

            panels = [gray_224, c0, c1, c2, rot_reflect, rot_zero]
            for col_idx, panel in enumerate(panels):
                ax = axes[row_idx, col_idx]
                ax.imshow(panel, cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                edge_color = "#B91C1C" if col_idx == n_cols - 1 else IEEE_GRID_COLOR
                edge_width = 1.2 if col_idx == n_cols - 1 else 0.7
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor(edge_color)
                    spine.set_linewidth(edge_width)

            row_label = sample.get("label_name") or sample.get("class_name") or f"Sample {row_idx + 1}"
            axes[row_idx, 0].set_ylabel(
                _format_class_label(str(row_label)),
                fontsize=10,
                fontweight="bold",
                color="#1E293B",
                labelpad=8,
            )

        fig.suptitle(title, fontsize=12, fontweight="bold", color="#0F172A", y=1.01)
        fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Figure 4: Learning Curves Across 3 Seeds (Mean +/- Std Band)
# ---------------------------------------------------------------------------
def _stack_seed_series(runs: list[dict[str, Sequence[float]]], key: str) -> np.ndarray | None:
    """Align multi-seed metric histories to common minimum epoch length."""
    valid_series = [np.asarray(r[key], dtype=np.float64) for r in runs if key in r and len(r[key]) > 0]
    if not valid_series:
        return None
    min_len = min(len(arr) for arr in valid_series)
    return np.stack([arr[:min_len] for arr in valid_series], axis=0)


def plot_learning_curves(
    histories_by_model: dict[str, list[dict[str, Sequence[float]]]],
    save_path: str | Path,
    title: str = "Training and Validation Convergence Across Seeds (Mean +/- Std)",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
    figsize: tuple[float, float] = (11.2, 4.4),
) -> Path:
    """Plot 2-panel Train/Val Loss and Validation Macro-F1 (%) with +/- Std shaded bands."""
    if not histories_by_model:
        raise ValueError("histories_by_model must not be empty.")

    with ieee_style_context():
        fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=figsize, facecolor="white")

        for idx, (model_name, runs) in enumerate(histories_by_model.items()):
            color = MODEL_COLORS.get(model_name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
            linestyle = IEEE_MODEL_LINESTYLES.get(model_name, "-")

            train_loss = _stack_seed_series(runs, "train_loss")
            val_loss = _stack_seed_series(runs, "val_loss")

            if train_loss is not None:
                epochs_tr = np.arange(1, train_loss.shape[1] + 1)
                ax_loss.plot(
                    epochs_tr,
                    train_loss.mean(axis=0),
                    linestyle=":",
                    linewidth=1.3,
                    alpha=0.72,
                    color=color,
                    label=f"{model_name} (Train)",
                )

            if val_loss is not None:
                epochs_vl = np.arange(1, val_loss.shape[1] + 1)
                mean_vl = val_loss.mean(axis=0)
                std_vl = val_loss.std(axis=0, ddof=1) if val_loss.shape[0] > 1 else np.zeros_like(mean_vl)
                ax_loss.plot(
                    epochs_vl,
                    mean_vl,
                    linestyle="-",
                    linewidth=1.8,
                    color=color,
                    label=f"{model_name} (Val)",
                )
                ax_loss.fill_between(epochs_vl, mean_vl - std_vl, mean_vl + std_vl, color=color, alpha=0.14)

            val_f1 = _stack_seed_series(runs, "val_f1")
            f1_label = "Validation Macro-F1 (%)"
            if val_f1 is None:
                val_f1 = _stack_seed_series(runs, "val_acc")
                f1_label = "Validation Accuracy (%)"

            if val_f1 is not None:
                if np.nanmax(val_f1) <= 1.0 + 1e-6:
                    val_f1 = val_f1 * 100.0
                epochs_f1 = np.arange(1, val_f1.shape[1] + 1)
                mean_f1 = val_f1.mean(axis=0)
                std_f1 = val_f1.std(axis=0, ddof=1) if val_f1.shape[0] > 1 else np.zeros_like(mean_f1)
                ax_f1.plot(
                    epochs_f1,
                    mean_f1,
                    linestyle=linestyle if linestyle != "--" else "-",
                    linewidth=1.9,
                    color=color,
                    label=model_name,
                )
                ax_f1.fill_between(epochs_f1, mean_f1 - std_f1, mean_f1 + std_f1, color=color, alpha=0.16)
                ax_f1.set_ylabel(f1_label, fontsize=9.5, fontweight="bold", color="#0F172A")

        ax_loss.set_title("Training & Validation Loss", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
        ax_loss.set_xlabel("Epoch", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_loss.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, ncol=2, loc="upper right")
        _style_axis(ax_loss, grid_axis="both")
        add_panel_tag(ax_loss, "(a)", loc="above")

        ax_f1.set_title("Validation Macro-F1 Trajectory", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
        ax_f1.set_xlabel("Epoch", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_f1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, loc="lower right")
        _style_axis(ax_f1, grid_axis="both")
        add_panel_tag(ax_f1, "(b)", loc="above")

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.98)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        else:
            fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Figure 5: Side-by-Side Normalized Confusion Matrices (M1 vs M3)
# ---------------------------------------------------------------------------
def _normalize_cm(cm: np.ndarray) -> np.ndarray:
    """Ensure confusion matrix is row-normalized into [0, 1]."""
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.all(row_sums <= 1.05):
        return np.clip(arr, 0.0, 1.0)
    return np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=np.float64), where=row_sums > 0)


def plot_confusion_matrices(
    cm_left: np.ndarray,
    cm_right: np.ndarray,
    save_path: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    left_title: str = "MobileNetV2 (Baseline)",
    right_title: str = "CA-MS-MobileNetV2 (Proposed)",
    highlight_pairs: list[tuple[int, int]] | None = None,
    title: str = "Normalized Confusion Matrix Comparison",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot Fig 5: side-by-side normalized 6x6 confusion matrices highlighting confused defect pairs."""
    cm_l = _normalize_cm(cm_left)
    cm_r = _normalize_cm(cm_right)
    display_labels = [_format_class_label(c) for c in class_names]

    if highlight_pairs is None and len(class_names) == 6:
        # Highlight crazing <-> rolled-in_scale and inclusion <-> scratches pairs.
        highlight_pairs = [(0, 4), (4, 0), (1, 5), (5, 1)]

    with ieee_style_context():
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), facecolor="white")

        for ax, matrix, sub_title in (
            (axes[0], cm_l, left_title),
            (axes[1], cm_r, right_title),
        ):
            sns.heatmap(
                matrix,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                xticklabels=display_labels,
                yticklabels=display_labels,
                square=True,
                linewidths=0.5,
                linecolor="#E2E8F0",
                cbar_kws={"shrink": 0.82},
                ax=ax,
            )
            ax.set_title(sub_title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
            ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", color="#0F172A")
            ax.set_ylabel("True Label", fontsize=10, fontweight="bold", color="#0F172A")
            ax.set_xticklabels(display_labels, rotation=28, ha="right", fontsize=8.8)
            ax.set_yticklabels(display_labels, rotation=0, fontsize=8.8)

            if highlight_pairs:
                for row_i, col_j in highlight_pairs:
                    if 0 <= row_i < matrix.shape[0] and 0 <= col_j < matrix.shape[1]:
                        rect = patches.Rectangle(
                            (col_j, row_i),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="#B91C1C",
                            linewidth=1.8,
                            linestyle="--",
                        )
                        ax.add_patch(rect)

        fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=1.02)
        fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Figure 7: Side-by-Side 1280-D Feature Space t-SNE (M1 vs M3)
# ---------------------------------------------------------------------------
def _compute_tsne_2d(embeddings: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    """Project high-dimensional embeddings into 2D safely across arbitrary scales."""
    emb = np.asarray(embeddings, dtype=np.float64)
    n_samples = emb.shape[0]
    if n_samples < 3:
        raise ValueError(f"At least 3 samples required for t-SNE, got {n_samples}.")

    centered = emb - np.mean(emb, axis=0, keepdims=True)
    global_std = float(np.std(centered))
    if global_std > 1e-30:
        scaled = centered / global_std
        use_pca = n_samples >= 10 and scaled.shape[1] >= 2 and int(np.linalg.matrix_rank(scaled)) >= 2
    else:
        # Guard completely constant embeddings (e.g. collapsed dummy weights) against NaN division.
        rng = np.random.default_rng(seed)
        scaled = rng.normal(0.0, 1e-4, size=(n_samples, max(2, emb.shape[1])))
        use_pca = False

    eff_perplexity = min(float(perplexity), max(1.0, (n_samples - 1) / 3.0))
    init_method = "pca" if use_pca else "random"
    tsne = TSNE(
        n_components=2,
        perplexity=eff_perplexity,
        init=init_method,
        learning_rate="auto",
        random_state=seed,
    )
    return tsne.fit_transform(scaled)


def plot_tsne_comparison(
    embeddings_left: np.ndarray,
    labels_left: np.ndarray,
    embeddings_right: np.ndarray,
    labels_right: np.ndarray,
    save_path: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    left_title: str = "MobileNetV2 (1280-D Embeddings)",
    right_title: str = "CA-MS-MobileNetV2 (1280-D Embeddings)",
    seed: int = 42,
    perplexity: float = 30.0,
    title: str = "t-SNE Feature Representation Separation (1280-D)",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot Fig 7: side-by-side t-SNE scatter plots of 1280-D pre-classifier embeddings."""
    proj_l = _compute_tsne_2d(embeddings_left, perplexity=perplexity, seed=seed)
    proj_r = _compute_tsne_2d(embeddings_right, perplexity=perplexity, seed=seed)
    y_l = np.asarray(labels_left, dtype=np.int64)
    y_r = np.asarray(labels_right, dtype=np.int64)

    with ieee_style_context():
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), facecolor="white")

        for ax, coords, labels, sub_title in (
            (axes[0], proj_l, y_l, left_title),
            (axes[1], proj_r, y_r, right_title),
        ):
            for cls_idx, cls_name in enumerate(class_names):
                mask = labels == cls_idx
                if not np.any(mask):
                    continue
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=28,
                    alpha=0.84,
                    color=CLASS_PALETTE[cls_idx % len(CLASS_PALETTE)],
                    edgecolors="white",
                    linewidths=0.45,
                    label=_format_class_label(cls_name),
                )
            ax.set_title(sub_title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
            ax.set_xlabel("t-SNE Dimension 1", fontsize=10, color="#334155")
            ax.set_ylabel("t-SNE Dimension 2", fontsize=10, color="#334155")
            _style_axis(ax, grid_axis="both")

        handles, labels_leg = axes[0].get_legend_handles_labels()
        if not handles:
            handles, labels_leg = axes[1].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels_leg,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.94),
                ncol=min(6, len(handles)),
                frameon=True,
                facecolor="white",
                edgecolor="#CBD5E1",
                fontsize=9,
            )

        fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=1.02)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Figure 8: Pareto Trade-off (Accuracy vs FLOPs/Latency) & Conveyor Stress Drop
# ---------------------------------------------------------------------------
def plot_pareto_and_stress(
    pareto_records: list[dict[str, Any]],
    stress_records: dict[str, dict[str, float]],
    save_path: str | Path,
    x_key: str = "flops_g",
    y_key: str = "accuracy",
    x_label: str = "FLOPs (G)",
    y_label: str = "Test Accuracy (%)",
    stress_metric_label: str = "Macro-F1 (%)",
    title: str = "Efficiency-Accuracy Pareto Frontier and Conveyor Stress Robustness",
    dpi: int = 300,
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot Fig 8: 2-panel Pareto accuracy-compute scatter + conveyor stress drop bar chart."""
    if not pareto_records:
        raise ValueError("pareto_records must not be empty.")
    if not stress_records:
        raise ValueError("stress_records must not be empty.")

    with ieee_style_context():
        fig, (ax_pareto, ax_stress) = plt.subplots(1, 2, figsize=(13.0, 5.2), facecolor="white")

        # Left panel: Efficiency vs Accuracy scatter with Params/Latency annotations.
        xs = [float(rec[x_key]) for rec in pareto_records]
        ys = [float(rec[y_key]) for rec in pareto_records]

        for idx, rec in enumerate(pareto_records):
            name = str(rec["name"])
            color = MODEL_COLORS.get(name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
            params_m = rec.get("params_m")
            size = 140.0 if params_m is None else max(90.0, float(params_m) * 65.0)
            x_val = float(rec[x_key])
            y_val = float(rec[y_key])

            ax_pareto.scatter(
                x_val,
                y_val,
                s=size,
                color=color,
                edgecolors="#0F172A",
                linewidths=0.9,
                alpha=0.9,
                zorder=4,
                label=name,
            )

            detail_parts = [name]
            if params_m is not None:
                detail_parts.append(f"{float(params_m):.2f}M")
            if rec.get("latency_ms") is not None:
                detail_parts.append(f"{float(rec['latency_ms']):.2f} ms")
            ax_pareto.annotate(
                "\n".join(detail_parts),
                xy=(x_val, y_val),
                xytext=(8, -4),
                textcoords="offset points",
                fontsize=8.2,
                color="#0F172A",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
            )

        x_span = max(xs) - min(xs) if max(xs) > min(xs) else max(0.05, abs(xs[0]) * 0.15)
        y_span = max(ys) - min(ys) if max(ys) > min(ys) else 2.0
        ax_pareto.set_xlim(min(xs) - 0.18 * x_span, max(xs) + 0.35 * x_span)
        ax_pareto.set_ylim(min(ys) - 0.25 * y_span, max(ys) + 0.25 * y_span)
        ax_pareto.set_title("Accuracy vs Compute Budget", fontsize=11, fontweight="bold", color="#0F172A")
        ax_pareto.set_xlabel(x_label, fontsize=10, fontweight="bold", color="#0F172A")
        ax_pareto.set_ylabel(y_label, fontsize=10, fontweight="bold", color="#0F172A")
        _style_axis(ax_pareto, grid_axis="both")

        # Right panel: Conveyor Stress Test grouped bars with Delta annotation relative to first condition.
        model_names = list(stress_records.keys())
        conditions = list(next(iter(stress_records.values())).keys())
        n_conds = len(conditions)
        n_models = len(model_names)

        x_pos = np.arange(n_conds, dtype=np.float64)
        bar_w = 0.76 / max(1, n_models)
        baseline_cond = conditions[0]

        max_score = 0.0
        for m_idx, m_name in enumerate(model_names):
            cond_scores = [float(stress_records[m_name][c]) for c in conditions]
            max_score = max(max_score, max(cond_scores))
            base_score = float(stress_records[m_name][baseline_cond])
            offset = (m_idx - (n_models - 1) / 2.0) * bar_w
            color = MODEL_COLORS.get(m_name, CLASS_PALETTE[m_idx % len(CLASS_PALETTE)])

            bars = ax_stress.bar(
                x_pos + offset,
                cond_scores,
                width=bar_w * 0.9,
                color=color,
                edgecolor="#1E293B",
                linewidth=0.45,
                label=m_name,
            )
            for c_idx, bar in enumerate(bars):
                val = cond_scores[c_idx]
                if c_idx == 0:
                    text = f"{val:.1f}"
                else:
                    delta = val - base_score
                    text = f"{val:.1f}\n({delta:+.1f})"
                ax_stress.annotate(
                    text,
                    xy=(bar.get_x() + bar.get_width() / 2.0, val),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#0F172A",
                )

        ax_stress.set_xticks(x_pos)
        ax_stress.set_xticklabels(conditions, fontsize=9.5)
        ax_stress.set_ylim(0, min(115.0, max(100.0, max_score * 1.18)))
        ax_stress.set_title(
            "Conveyor Stress Test Performance & Drop (Delta)",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
        ax_stress.set_xlabel("Evaluation Condition", fontsize=10, fontweight="bold", color="#0F172A")
        ax_stress.set_ylabel(stress_metric_label, fontsize=10, fontweight="bold", color="#0F172A")
        ax_stress.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="lower left")
        _style_axis(ax_stress, grid_axis="y")

        fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=1.02)
        fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# Wave 3 IEEE Figures: Progressive Stress Degradation & CA Directional Profiles
# ---------------------------------------------------------------------------
def _parse_severity_key(key: float | int | str) -> float:
    """Parse numeric severity coordinate from an int, float, or suffix-tagged string."""
    if isinstance(key, (int, float, np.integer, np.floating)):
        return float(key)
    cleaned = str(key).strip().lower()
    for suffix in ("px", "%", "deg"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return float(cleaned)


def _extract_progressive_series(
    model_records: dict[float | int | str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert severity->scores mapping into sorted (x, mean, std) float64 arrays."""
    parsed: list[tuple[float, float, float]] = []
    for raw_k, raw_v in model_records.items():
        x_val = _parse_severity_key(raw_k)
        if isinstance(raw_v, dict):
            mean_v = float(raw_v["mean"])
            std_v = float(raw_v.get("std", 0.0))
        elif isinstance(raw_v, (Sequence, np.ndarray)) and not isinstance(raw_v, (str, bytes)):
            arr = np.asarray(raw_v, dtype=np.float64)
            if arr.size == 0:
                raise ValueError(f"Empty score sequence for severity {raw_k!r}.")
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        else:
            mean_v = float(raw_v)
            std_v = 0.0
        parsed.append((x_val, mean_v, std_v))

    parsed.sort(key=lambda item: item[0])
    xs = np.array([item[0] for item in parsed], dtype=np.float64)
    means = np.array([item[1] for item in parsed], dtype=np.float64)
    stds = np.array([item[2] for item in parsed], dtype=np.float64)
    return xs, means, stds


def _plot_degradation_panel(
    ax: plt.Axes,
    results_by_model: dict[str, dict[float | int | str, Any]],
    xlabel: str,
    ylabel: str,
    panel_title: str,
    panel_tag: str,
    is_integer_xticks: bool,
) -> tuple[float, float]:
    """Render one progressive degradation subplot and return observed (min_y, max_y)."""
    raw_curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    global_max = 0.0
    for model_name, sev_map in results_by_model.items():
        xs, means, stds = _extract_progressive_series(sev_map)
        global_max = max(global_max, float(np.max(means)))
        raw_curves.append((model_name, xs, means, stds))

    scale = 100.0 if global_max <= 1.0 + 1e-6 else 1.0
    min_y = 100.0
    max_y = 0.0
    all_xticks: list[float] = []

    for idx, (model_name, xs, means, stds) in enumerate(raw_curves):
        scaled_m = means * scale
        scaled_s = stds * scale
        color = MODEL_COLORS.get(model_name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
        linestyle = IEEE_MODEL_LINESTYLES.get(model_name, "-")
        marker = IEEE_MODEL_MARKERS.get(model_name, "o")

        ax.plot(
            xs,
            scaled_m,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.8,
            linewidth=1.7,
            label=model_name,
            zorder=4,
        )
        if np.any(scaled_s > 0.0):
            ax.fill_between(
                xs,
                scaled_m - scaled_s,
                scaled_m + scaled_s,
                color=color,
                alpha=0.14,
                zorder=2,
            )
        min_y = min(min_y, float(np.min(scaled_m - scaled_s)))
        max_y = max(max_y, float(np.max(scaled_m + scaled_s)))
        if not all_xticks:
            all_xticks = xs.tolist()

    if all_xticks:
        ax.set_xticks(all_xticks)
        if is_integer_xticks:
            ax.set_xticklabels([f"{int(round(v))}" for v in all_xticks])
        else:
            ax.set_xticklabels([f"{v:.2f}" for v in all_xticks])

    ax.set_title(panel_title, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _style_axis(ax, grid_axis="both")
    add_panel_tag(ax, tag=panel_tag, loc="above")
    return min_y, max_y


def plot_progressive_degradation(
    blur_results: dict[str, dict[float | int | str, Any]],
    glare_results: dict[str, dict[float | int | str, Any]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    metric_label: str = "Macro-F1 (%)",
    title: str = "",
    dpi: int = 600,
    figsize: tuple[float, float] = (8.8, 3.85),
) -> Path:
    """Plot IEEE 2-panel progressive motion blur and specular glare degradation curves."""
    if not blur_results:
        raise ValueError("blur_results must not be empty.")
    if not glare_results:
        raise ValueError("glare_results must not be empty.")

    with ieee_style_context():
        fig, (ax_blur, ax_glare) = plt.subplots(1, 2, figsize=figsize, sharey=True, facecolor="white")

        min_b, max_b = _plot_degradation_panel(
            ax_blur,
            blur_results,
            xlabel="Motion Blur Kernel Length (px)",
            ylabel=metric_label,
            panel_title="Horizontal Motion Blur Severity",
            panel_tag="(a)",
            is_integer_xticks=True,
        )
        min_g, max_g = _plot_degradation_panel(
            ax_glare,
            glare_results,
            xlabel="Specular Glare Amplitude",
            ylabel="",
            panel_title="Specular Glare Severity",
            panel_tag="(b)",
            is_integer_xticks=False,
        )

        y_low = max(0.0, min(min_b, min_g) - 5.0)
        y_high = min(103.0, max(max_b, max_g) + 3.5)
        ax_blur.set_ylim(y_low, y_high)

        handles, labels = ax_blur.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.915 if title else 0.98),
                ncol=min(4, len(handles)),
                frameon=True,
            )

        if title:
            fig.suptitle(title, fontsize=10.8, fontweight="bold", color="#0F172A", y=0.985)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.82))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))

        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_ca_directional_profiles(
    gray_img: np.ndarray,
    y_profile: np.ndarray,
    x_profile: np.ndarray,
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    title: str = "",
    class_label: str = "",
    pred_conf: float | None = None,
    dpi: int = 600,
    figsize: tuple[float, float] = (4.8, 4.4),
) -> Path:
    """Plot steel surface image aligned with 1D Coordinate Attention X (a_w) and Y (a_h) profiles."""
    gray_224 = _to_gray_224(gray_img)
    y_arr = np.asarray(y_profile, dtype=np.float32).reshape(-1)
    x_arr = np.asarray(x_profile, dtype=np.float32).reshape(-1)
    h_px, w_px = gray_224.shape
    if y_arr.shape[0] != h_px or x_arr.shape[0] != w_px:
        raise ValueError(
            f"Expected profiles of length ({h_px}, {w_px}), got ({y_arr.shape[0]}, {x_arr.shape[0]})."
        )

    with ieee_style_context():
        fig = plt.figure(figsize=figsize, facecolor="white")
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=(3.2, 1.15),
            height_ratios=(1.15, 3.2),
            wspace=0.08,
            hspace=0.08,
        )
        ax_top = fig.add_subplot(grid[0, 0])
        ax_img = fig.add_subplot(grid[1, 0])
        ax_right = fig.add_subplot(grid[1, 1])

        ax_img.imshow(gray_224, cmap="gray", vmin=0, vmax=255)
        ax_img.set_xlim(0, w_px - 1)
        ax_img.set_ylim(h_px - 1, 0)
        ax_img.set_xlabel("X Coordinate (px)")
        ax_img.set_ylabel("Y Coordinate (px)")
        for spine in ax_img.spines.values():
            spine.set_visible(True)
            spine.set_color(IEEE_SPINE_COLOR)
            spine.set_linewidth(0.8)
        if class_label:
            badge = _format_class_label(class_label)
            if pred_conf is not None:
                badge = f"{badge} ({pred_conf:.1f}%)"
            ax_img.text(
                0.03,
                0.04,
                badge,
                transform=ax_img.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.0,
                color="white",
                bbox={"facecolor": "#0F172A", "alpha": 0.72, "edgecolor": "none", "pad": 2.0},
            )
        add_panel_tag(ax_img, "(a)", loc="upper left")

        xs = np.arange(w_px, dtype=np.float32)
        ax_top.plot(xs, x_arr, color=IEEE_MODEL_COLORS["Baseline"], linewidth=1.4)
        ax_top.fill_between(xs, 0.0, x_arr, color=IEEE_MODEL_COLORS["Baseline"], alpha=0.14)
        ax_top.set_xlim(0, w_px - 1)
        ax_top.set_ylim(0.0, max(1.0, float(np.max(x_arr)) * 1.08))
        ax_top.set_ylabel("Mean a_w")
        ax_top.tick_params(labelbottom=False)
        _style_axis(ax_top, grid_axis="both")
        add_panel_tag(ax_top, "(b)", loc="upper left")

        ys = np.arange(h_px, dtype=np.float32)
        ax_right.plot(y_arr, ys, color=IEEE_MODEL_COLORS["Proposed"], linewidth=1.4)
        ax_right.fill_betweenx(ys, 0.0, y_arr, color=IEEE_MODEL_COLORS["Proposed"], alpha=0.14)
        ax_right.set_ylim(h_px - 1, 0)
        ax_right.set_xlim(0.0, max(1.0, float(np.max(y_arr)) * 1.08))
        ax_right.set_xlabel("Mean a_h")
        ax_right.tick_params(labelleft=False)
        _style_axis(ax_right, grid_axis="both")
        add_panel_tag(ax_right, "(c)", loc="upper right")

        if title:
            fig.suptitle(title, fontsize=10.0, fontweight="bold", y=0.98)
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)



# ---------------------------------------------------------------------------
# Wave 3 12-Figure IEEE Publication Helpers (600-DPI PNG + Vector PDF)
# ---------------------------------------------------------------------------
def _draw_arch_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    textcolor: str = "#0F172A",
    fontsize: float = 8.4,
    fontweight: str = "normal",
    lw: float = 1.25,
    pad: float = 0.25,
    rounding: float = 0.7,
    zorder: int = 3,
) -> None:
    """Draw a rounded architectural node box with centered multi-line text."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor,
        linespacing=1.26,
        zorder=zorder + 1,
    )


def _draw_arch_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.3,
    linestyle: str = "--",
    rounding: float = 1.1,
    zorder: int = 1,
) -> None:
    """Draw a dashed grouping container behind architectural sub-modules."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.2,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)


def _draw_arch_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.3,
    zorder: int = 2,
) -> None:
    """Draw a crisp straight vector arrow between two coordinates."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
            "color": color,
            "lw": lw,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=zorder,
    )


def _draw_arch_circle_op(
    ax: plt.Axes,
    cx: float,
    cy: float,
    radius: float,
    symbol: str,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#1E293B",
    fontsize: float = 11.5,
    zorder: int = 4,
) -> None:
    """Draw a circular element-wise operation node (e.g., residual add)."""
    circ = patches.Circle(
        (cx, cy),
        radius=radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=zorder,
    )
    ax.add_patch(circ)
    ax.text(
        cx,
        cy - 0.05,
        symbol,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#0F172A",
        zorder=zorder + 1,
    )


def plot_architecture_overview(
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    params_m: float | None = None,
    flops_g: float | None = None,
    title: str = "CA-MS-MobileNetV2: CA_MS_InvertedResidual Block and Backbone Stage Placement",
    dpi: int = 600,
) -> Path:
    """Plot Fig 01: IEEE vector/raster architecture overview of CA_MS_InvertedResidual & Stages 4-6."""
    with ieee_style_context():
        fig = plt.figure(figsize=(15.0, 10.4), facecolor="white")
        if title:
            fig.suptitle(title, fontsize=13.0, fontweight="bold", color="#0F172A", y=0.968)

        ax_a = fig.add_axes([0.02, 0.035, 0.61, 0.88])
        ax_a.set_xlim(0.0, 94.0)
        ax_a.set_ylim(0.0, 95.5)
        ax_a.set_aspect("equal")
        ax_a.axis("off")

        fig.text(
            0.325,
            0.927,
            "(a) CA_MS_InvertedResidual Internal Dataflow",
            ha="center",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color="#0F172A",
        )

        cx = 52.0
        _draw_arch_box(
            ax_a,
            32.0,
            88.4,
            40.0,
            4.6,
            "Input Feature Map x\n(B, C_in, H, W)",
            facecolor="#F8FAFC",
            edgecolor="#475569",
            fontsize=8.8,
        )
        _draw_arch_arrow(ax_a, cx, 88.4, cx, 85.8)

        _draw_arch_box(
            ax_a,
            27.0,
            80.6,
            50.0,
            5.2,
            "1x1 Expand Conv + BN + ReLU6\nC_in -> C_exp (t=6)  |  (B, C_exp, H, W)",
            facecolor="#EFF6FF",
            edgecolor="#0072B2",
            fontsize=8.6,
        )
        _draw_arch_arrow(ax_a, cx, 80.6, cx, 75.4)

        _draw_arch_container(
            ax_a,
            15.5,
            56.2,
            73.0,
            21.4,
            facecolor="#F0FDF4",
            edgecolor="#009E73",
            lw=1.35,
        )
        ax_a.text(
            17.0,
            75.9,
            "MS-DW Module",
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#047857",
            zorder=4,
        )
        _draw_arch_box(
            ax_a,
            32.0,
            71.8,
            40.0,
            3.6,
            "Channel Split (C_exp/2, C_exp/2)",
            facecolor="#FFFFFF",
            edgecolor="#009E73",
            fontsize=8.4,
        )
        _draw_arch_arrow(ax_a, 34.0, 71.8, 34.0, 69.6, color="#047857")
        _draw_arch_arrow(ax_a, 70.0, 71.8, 70.0, 69.6, color="#047857")

        _draw_arch_box(
            ax_a,
            18.0,
            63.4,
            32.0,
            6.2,
            "DWConv 3x3 (stride s, pad=1)\n+ BN + ReLU6   [C_exp/2]",
            facecolor="#ECFDF5",
            edgecolor="#009E73",
            fontsize=8.3,
        )
        _draw_arch_box(
            ax_a,
            54.0,
            63.4,
            32.0,
            6.2,
            "DWConv 5x5 (stride s, pad=2)\n+ BN + ReLU6   [C_exp/2]",
            facecolor="#F0FDFA",
            edgecolor="#0D9488",
            fontsize=8.3,
        )
        _draw_arch_arrow(ax_a, 34.0, 63.4, 34.0, 61.4, color="#047857")
        _draw_arch_arrow(ax_a, 70.0, 63.4, 70.0, 61.4, color="#047857")
        _draw_arch_box(
            ax_a,
            32.0,
            57.6,
            40.0,
            3.8,
            "Concat (C_exp)  |  (B, C_exp, H', W')",
            facecolor="#FFFFFF",
            edgecolor="#009E73",
            fontsize=8.4,
        )
        _draw_arch_arrow(ax_a, cx, 57.6, cx, 51.2, color="#D55E00")

        _draw_arch_container(
            ax_a,
            15.5,
            17.4,
            73.0,
            37.6,
            facecolor="#FFFBEB",
            edgecolor="#D55E00",
            lw=1.35,
        )
        ax_a.text(
            87.0,
            53.3,
            "Coordinate Attention (r=32)",
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#B45309",
            zorder=4,
        )
        ax_a.plot([21.0, 64.5], [51.2, 51.2], color="#B45309", lw=1.35, zorder=2)
        ax_a.scatter([cx], [51.2], s=18, color="#B45309", zorder=4)
        ax_a.plot([21.0, 21.0], [51.2, 20.3], color="#B45309", lw=1.35, zorder=2)
        _draw_arch_arrow(ax_a, 21.0, 20.3, 35.0, 20.3, color="#B45309")
        ax_a.text(
            19.6,
            35.8,
            "Identity Feature (C_exp, H', W')",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#92400E",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFFBEB", "edgecolor": "none"},
            zorder=3,
        )

        _draw_arch_arrow(ax_a, 39.5, 51.2, 39.5, 49.4, color="#B45309")
        _draw_arch_arrow(ax_a, 64.5, 51.2, 64.5, 49.4, color="#B45309")
        _draw_arch_box(
            ax_a,
            28.5,
            45.2,
            22.0,
            4.2,
            "X-Pool (H', 1)\nOut: (B, C_exp, H', 1)",
            facecolor="#FFFFFF",
            edgecolor="#D97706",
            fontsize=8.0,
        )
        _draw_arch_box(
            ax_a,
            53.5,
            45.2,
            22.0,
            4.2,
            "Y-Pool (1, W')\nOut: (B, C_exp, 1, W')",
            facecolor="#FFFFFF",
            edgecolor="#D97706",
            fontsize=8.0,
        )
        _draw_arch_arrow(ax_a, 39.5, 45.2, 39.5, 43.8, color="#B45309")
        _draw_arch_arrow(ax_a, 64.5, 45.2, 64.5, 43.8, color="#B45309")
        _draw_arch_box(
            ax_a,
            31.0,
            40.6,
            42.0,
            3.2,
            "Concat (dim=2)  ->  (B, C_exp, H'+W', 1)",
            facecolor="#FEF3C7",
            edgecolor="#D97706",
            fontsize=8.1,
        )
        _draw_arch_arrow(ax_a, cx, 40.6, cx, 39.0, color="#B45309")
        _draw_arch_box(
            ax_a,
            28.0,
            34.6,
            48.0,
            4.4,
            "Shared 1x1 Conv + BN + h-swish\nmip = max(8, C_exp / 32)",
            facecolor="#FEF3C7",
            edgecolor="#D97706",
            fontsize=8.2,
        )
        _draw_arch_arrow(ax_a, cx, 34.6, cx, 33.0, color="#B45309")
        _draw_arch_box(
            ax_a,
            34.0,
            30.0,
            36.0,
            3.0,
            "Split (H', W')",
            facecolor="#FFFFFF",
            edgecolor="#D97706",
            fontsize=8.2,
        )
        _draw_arch_arrow(ax_a, 39.5, 30.0, 39.5, 28.4, color="#B45309")
        _draw_arch_arrow(ax_a, 64.5, 30.0, 64.5, 28.4, color="#B45309")
        _draw_arch_box(
            ax_a,
            28.5,
            24.0,
            22.0,
            4.4,
            "Conv_h 1x1 + Sigmoid\nWeight a_h: (H', 1)",
            facecolor="#FFFFFF",
            edgecolor="#D97706",
            fontsize=8.0,
        )
        _draw_arch_box(
            ax_a,
            53.5,
            24.0,
            22.0,
            4.4,
            "Conv_w 1x1 + Sigmoid\nWeight a_w: (1, W')",
            facecolor="#FFFFFF",
            edgecolor="#D97706",
            fontsize=8.0,
        )
        _draw_arch_arrow(ax_a, 39.5, 24.0, 39.5, 21.8, color="#B45309")
        _draw_arch_arrow(ax_a, 64.5, 24.0, 64.5, 21.8, color="#B45309")
        _draw_arch_box(
            ax_a,
            35.0,
            18.8,
            34.0,
            3.0,
            "Scale: feat * a_h * a_w",
            facecolor="#FDE68A",
            edgecolor="#B45309",
            fontsize=8.4,
            fontweight="bold",
        )

        _draw_arch_arrow(ax_a, cx, 18.8, cx, 15.6)
        _draw_arch_box(
            ax_a,
            27.0,
            10.6,
            50.0,
            5.0,
            "1x1 Linear Projection Conv + BN (no ReLU6)\nC_exp -> C_out  |  (B, C_out, H', W')",
            facecolor="#EFF6FF",
            edgecolor="#0072B2",
            fontsize=8.6,
        )
        _draw_arch_arrow(ax_a, cx, 10.6, cx, 8.4)
        _draw_arch_circle_op(ax_a, cx, 6.9, 1.5, "+", facecolor="#F8FAFC", edgecolor="#334155")
        ax_a.text(
            54.6,
            6.9,
            "Residual Add (if s=1 and C_in == C_out)",
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#1E293B",
        )
        ax_a.plot([32.0, 7.5, 7.5], [90.7, 90.7, 6.9], color="#334155", lw=1.4, zorder=2)
        _draw_arch_arrow(ax_a, 7.5, 6.9, 50.4, 6.9, color="#334155", lw=1.4)
        ax_a.text(
            6.0,
            48.5,
            "Residual Skip Connection (stride s=1 and C_in == C_out)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CBD5E1"},
            zorder=3,
        )
        _draw_arch_arrow(ax_a, cx, 5.4, cx, 3.6)
        _draw_arch_box(
            ax_a,
            32.0,
            0.6,
            40.0,
            3.0,
            "Output (B, C_out, H', W')",
            facecolor="#F8FAFC",
            edgecolor="#475569",
            fontsize=8.6,
        )

        ax_b = fig.add_axes([0.65, 0.035, 0.33, 0.88])
        ax_b.set_xlim(0.0, 51.0)
        ax_b.set_ylim(0.0, 95.5)
        ax_b.set_aspect("equal")
        ax_b.axis("off")

        fig.text(
            0.815,
            0.927,
            "(b) Backbone Placement (Stages 4-6)",
            ha="center",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color="#0F172A",
        )

        mx = 25.5
        bw = 42.0
        bx = mx - bw / 2.0

        _draw_arch_container(
            ax_b,
            2.0,
            25.6,
            47.0,
            29.2,
            facecolor="#FEF2F2",
            edgecolor="#B91C1C",
            lw=1.45,
        )
        ax_b.text(
            3.4,
            53.2,
            "CA-MS Upgrade",
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#B91C1C",
            zorder=4,
        )
        ax_b.text(
            47.6,
            53.2,
            "Stages 4-6 (28x28 & 14x14)",
            ha="right",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color="#B91C1C",
            zorder=4,
        )

        macro_nodes: list[tuple[float, float, str, str, str]] = [
            (
                87.6,
                5.4,
                "Input: 3-Channel Fusion (3 x 224 x 224)\n[C0: Gray | C1: CLAHE | C2: Bilateral+Sobel]",
                "#F8FAFC",
                "#475569",
            ),
            (80.0, 4.8, "Stem: Conv 3x3 (s=2) -> (32, 112, 112)", "#EFF6FF", "#0072B2"),
            (72.4, 4.8, "Stage 1: Std InvRes (t=1, n=1, s=1) -> (16, 112, 112)", "#F8FAFC", "#64748B"),
            (64.8, 4.8, "Stage 2: Std InvRes (t=6, n=2, s=2) -> (24, 56, 56)", "#F8FAFC", "#64748B"),
            (57.2, 4.8, "Stage 3: Std InvRes (t=6, n=3, s=2) -> (32, 28, 28)", "#F8FAFC", "#64748B"),
            (
                45.8,
                5.4,
                "Stage 4: CA_MS_InvRes (t=6, n=4, s=2)\n28x28 -> (64, 14, 14)",
                "#FFFFFF",
                "#B91C1C",
            ),
            (
                37.0,
                5.4,
                "Stage 5: CA_MS_InvRes (t=6, n=3, s=1)\n14x14 -> (96, 14, 14)",
                "#FFFFFF",
                "#B91C1C",
            ),
            (
                28.2,
                5.4,
                "Stage 6: CA_MS_InvRes (t=6, n=3, s=2)\n14x14 -> (160, 7, 7)",
                "#FFFFFF",
                "#B91C1C",
            ),
            (18.6, 4.8, "Stage 7: Std InvRes (t=6, n=1, s=1) -> (320, 7, 7)", "#F8FAFC", "#64748B"),
            (
                10.0,
                5.4,
                "Classifier Head: Conv 1x1 (1280) -> GAP\n-> Dropout(0.2) -> Linear(1280, 6)",
                "#EFF6FF",
                "#0072B2",
            ),
        ]

        for idx, (y0, bh, label, fc, ec) in enumerate(macro_nodes):
            _draw_arch_box(
                ax_b,
                bx,
                y0,
                bw,
                bh,
                label,
                facecolor=fc,
                edgecolor=ec,
                fontsize=8.0,
                fontweight="bold" if ec == "#B91C1C" else "normal",
            )
            if idx < len(macro_nodes) - 1:
                next_y0, next_bh, *_ = macro_nodes[idx + 1]
                arrow_color = "#B91C1C" if idx in (5, 6) else "#334155"
                _draw_arch_arrow(ax_b, mx, y0, mx, next_y0 + next_bh, color=arrow_color)

        budget_line = (
            f"Budget: {params_m:.3f}M Params | {flops_g:.3f}G FLOPs"
            if (params_m is not None and flops_g is not None)
            else "Design Rationale (Table 3 Ablation)"
        )
        _draw_arch_box(
            ax_b,
            2.2,
            0.6,
            46.6,
            6.8,
            f"{budget_line}\n"
            "Stages 4-6 preserve directional X/Y coordinates at 28x28 & 14x14\n"
            "while avoiding Stage 2-3 noise and coarse Stage 7 (7x7) pooling.",
            facecolor="#F8FAFC",
            edgecolor="#94A3B8",
            textcolor="#334155",
            fontsize=7.7,
            fontweight="normal",
            lw=1.0,
        )

        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_dataset_distribution_enrichment(
    class_source_counts: dict[str, dict[str, int]],
    split_source_counts: dict[str, dict[str, int]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    title: str = "Multi-Source Dataset Enrichment and Leakage-Free Split Protocol",
    dpi: int = 600,
    figsize: tuple[float, float] = (12.2, 4.7),
) -> Path:
    """Plot Fig 03: 6-class raw/enriched/augmented counts and split-by-source protocol."""
    if not class_source_counts or not split_source_counts:
        raise ValueError("class_source_counts and split_source_counts must not be empty.")

    with ieee_style_context():
        fig, (ax_cls, ax_spl) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": (1.28, 1.0)},
            facecolor="white",
        )

        x = np.arange(len(class_names), dtype=np.float64)
        bar_w = 0.25
        neu_vals = np.array([int(class_source_counts["neu_det"].get(c, 0)) for c in class_names])
        sev_vals = np.array([int(class_source_counts["severstal"].get(c, 0)) for c in class_names])
        xsdd_vals = np.array([int(class_source_counts["xsdd"].get(c, 0)) for c in class_names])
        aug_vals = np.array([int(class_source_counts["train_aug"].get(c, 0)) for c in class_names])

        b1 = ax_cls.bar(
            x - bar_w,
            neu_vals,
            width=bar_w * 0.92,
            color="#475569",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="NEU-DET Raw (300/cls)",
        )
        b2_sev = ax_cls.bar(
            x,
            sev_vals,
            width=bar_w * 0.92,
            color="#0072B2",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="Severstal Enriched (+175)",
        )
        ax_cls.bar(
            x,
            xsdd_vals,
            bottom=sev_vals,
            width=bar_w * 0.92,
            color="#D55E00",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="X-SDD Enriched (+175)",
        )
        b3 = ax_cls.bar(
            x + bar_w,
            aug_vals,
            width=bar_w * 0.92,
            color="#009E73",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="Train Aug Reflect-101 (1,100/cls)",
        )

        for idx_c in range(len(class_names)):
            ax_cls.text(
                x[idx_c] - bar_w,
                neu_vals[idx_c] + 18,
                f"{neu_vals[idx_c]}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
            )
            enr_tot = int(sev_vals[idx_c] + xsdd_vals[idx_c])
            ax_cls.text(
                x[idx_c],
                enr_tot + 18,
                f"{enr_tot}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
            )
            ax_cls.text(
                x[idx_c] + bar_w,
                aug_vals[idx_c] + 18,
                f"{aug_vals[idx_c]}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
            )

        del b1, b2_sev, b3
        ax_cls.set_xticks(x)
        ax_cls.set_xticklabels(
            [_format_class_label(c) for c in class_names],
            rotation=16,
            ha="right",
            fontsize=8.3,
        )
        ax_cls.set_ylabel("Images per Class", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_cls.set_ylim(0, max(1250, int(aug_vals.max()) * 1.24))
        ax_cls.set_title("Per-Class Enrichment & Augmentation", fontsize=10.5, fontweight="bold", pad=10)
        ax_cls.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4, loc="upper left", ncol=2)
        _style_axis(ax_cls, grid_axis="y")
        add_panel_tag(ax_cls, "(a)", loc="above")

        split_names = list(split_source_counts.keys())
        y_pos = np.arange(len(split_names), dtype=np.float64)
        s_neu = np.array([int(split_source_counts[s].get("neu_det", 0)) for s in split_names])
        s_sev = np.array([int(split_source_counts[s].get("severstal", 0)) for s in split_names])
        s_xsdd = np.array([int(split_source_counts[s].get("xsdd", 0)) for s in split_names])

        ax_spl.barh(y_pos, s_neu, height=0.58, color="#475569", edgecolor="#1E293B", linewidth=0.45, label="NEU-DET")
        ax_spl.barh(
            y_pos,
            s_sev,
            left=s_neu,
            height=0.58,
            color="#0072B2",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="Severstal",
        )
        ax_spl.barh(
            y_pos,
            s_xsdd,
            left=s_neu + s_sev,
            height=0.58,
            color="#D55E00",
            edgecolor="#1E293B",
            linewidth=0.45,
            label="X-SDD",
        )
        totals = s_neu + s_sev + s_xsdd
        max_tot = max(1, int(totals.max()))
        for idx_s, tot in enumerate(totals):
            ax_spl.text(
                tot + max_tot * 0.018,
                y_pos[idx_s],
                f"{tot:,}",
                ha="left",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )

        ax_spl.set_yticks(y_pos)
        ax_spl.set_yticklabels(split_names, fontsize=8.3)
        ax_spl.invert_yaxis()
        ax_spl.set_xlim(0, max_tot * 1.18)
        ax_spl.set_xlabel("Total Images", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_spl.set_title("Disjoint Split & Conveyor Stress Sizes", fontsize=10.5, fontweight="bold", pad=10)
        ax_spl.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, loc="lower right")
        _style_axis(ax_spl, grid_axis="x")
        add_panel_tag(ax_spl, "(b)", loc="above")

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.98)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        else:
            fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_data_ablation_progression(
    table1_rows: list[dict[str, Any]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    title: str = "Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, 3 Seeds)",
    dpi: int = 600,
    figsize: tuple[float, float] = (11.8, 4.6),
) -> Path:
    """Plot Fig 05: Configs A-D Macro-F1 (%) progression across Val, Clean, Enriched, Blur, and Glare."""
    if not table1_rows:
        raise ValueError("table1_rows must not be empty.")

    short_labels = [
        "Cfg A\nNEU Raw\n(Gray, 1,224)",
        "Cfg B\nNEU + Aug\n(Gray, 4,500)",
        "Cfg C\nEnriched + Aug\n(Gray, 6,600)",
        "Cfg D\nEnriched + Aug\n(3-Ch Fusion)",
    ]
    if len(table1_rows) != len(short_labels):
        short_labels = [str(r["config"]).split(":")[0] for r in table1_rows]

    x = np.arange(len(table1_rows), dtype=np.float64)

    with ieee_style_context():
        fig, (ax_dom, ax_str) = plt.subplots(1, 2, figsize=figsize, sharey=True, facecolor="white")

        panel_specs = (
            (
                ax_dom,
                "(a)",
                "Clean & Cross-Domain Generalization",
                (
                    ("Val", "val_f1_mean", "val_f1_std", "#475569"),
                    ("Test NEU Clean", "neu_clean_f1_mean", "neu_clean_f1_std", "#0072B2"),
                    ("Test Enriched", "enriched_f1_mean", "enriched_f1_std", "#009E73"),
                ),
            ),
            (
                ax_str,
                "(b)",
                "Conveyor Stress Robustness",
                (
                    ("Test Blur (Combined)", "blur_f1_mean", "blur_f1_std", "#D55E00"),
                    ("Test Glare", "glare_f1_mean", "glare_f1_std", "#B91C1C"),
                ),
            ),
        )

        for ax, tag, panel_title, metrics_cfg in panel_specs:
            n_m = len(metrics_cfg)
            bar_w = 0.72 / n_m
            for m_idx, (label, mean_k, std_k, color) in enumerate(metrics_cfg):
                means = [float(r[mean_k]) for r in table1_rows]
                stds = [float(r.get(std_k, 0.0)) for r in table1_rows]
                offset = (m_idx - (n_m - 1) / 2.0) * bar_w
                bars = ax.bar(
                    x + offset,
                    means,
                    yerr=stds,
                    capsize=2.5,
                    error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
                    width=bar_w * 0.92,
                    color=color,
                    edgecolor="#1E293B",
                    linewidth=0.45,
                    label=label,
                )
                for b_idx, bar in enumerate(bars):
                    val = means[b_idx]
                    std_v = stds[b_idx]
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + std_v + 1.5,
                        f"{val:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#0F172A",
                    )

            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=8.0)
            ax.set_title(panel_title, fontsize=10.5, fontweight="bold", pad=10)
            ax.legend(
                frameon=True,
                facecolor="white",
                edgecolor="#CBD5E1",
                fontsize=7.6,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.99),
                ncol=n_m,
            )
            _style_axis(ax, grid_axis="y")
            add_panel_tag(ax, tag, loc="above")

        ax_dom.set_ylabel("Macro-F1 (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_dom.set_ylim(0.0, 121.0)
        ax_dom.set_yticks([0, 20, 40, 60, 80, 100])

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.98)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        else:
            fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_confusion_matrices_triple(
    cms_by_model: list[tuple[str, np.ndarray]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    highlight_pairs: list[tuple[int, int]] | None = None,
    title: str = "Normalized Confusion Matrix Comparison (3-Seed Pooled Test Splits)",
    dpi: int = 600,
    figsize: tuple[float, float] = (13.4, 4.7),
) -> Path:
    """Plot Fig 06: 3-panel normalized 6x6 confusion matrices with shared colorbar."""
    if len(cms_by_model) != 3:
        raise ValueError(f"Expected 3 models in cms_by_model, got {len(cms_by_model)}.")

    display_labels = [_format_class_label(c) for c in class_names]
    if highlight_pairs is None and len(class_names) == 6:
        highlight_pairs = [(0, 4), (4, 0), (1, 5), (5, 1)]

    with ieee_style_context():
        fig = plt.figure(figsize=figsize, facecolor="white")
        gs = fig.add_gridspec(1, 4, width_ratios=(1.0, 1.0, 1.0, 0.045), wspace=0.14)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
        cbar_ax = fig.add_subplot(gs[0, 3])
        tags = ("(a)", "(b)", "(c)")

        for idx, (ax, (sub_title, raw_cm)) in enumerate(zip(axes, cms_by_model)):
            cm_norm = _normalize_cm(raw_cm)
            sns.heatmap(
                cm_norm,
                annot=True,
                fmt=".2f",
                annot_kws={"size": 7.6},
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                xticklabels=display_labels,
                yticklabels=display_labels if idx == 0 else False,
                square=True,
                linewidths=0.45,
                linecolor="#E2E8F0",
                cbar=(idx == 2),
                cbar_ax=cbar_ax if idx == 2 else None,
                ax=ax,
            )
            ax.set_title(f"{tags[idx]} {sub_title}", fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)
            ax.set_xlabel("Predicted Label", fontsize=9.0, fontweight="bold", color="#0F172A")
            if idx == 0:
                ax.set_ylabel("True Label", fontsize=9.0, fontweight="bold", color="#0F172A")
                ax.set_yticklabels(display_labels, rotation=0, fontsize=8.0)
            ax.set_xticklabels(display_labels, rotation=28, ha="right", fontsize=8.0)

            if highlight_pairs:
                for row_i, col_j in highlight_pairs:
                    if 0 <= row_i < cm_norm.shape[0] and 0 <= col_j < cm_norm.shape[1]:
                        rect = patches.Rectangle(
                            (col_j, row_i),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="#B91C1C",
                            linewidth=1.5,
                            linestyle="--",
                        )
                        ax.add_patch(rect)

        cbar_ax.set_ylabel("Row-Normalized Proportion", fontsize=8.5, color="#0F172A")
        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.985)
        fig.subplots_adjust(left=0.10, right=0.935, top=0.84, bottom=0.22)
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_roc_pr_curves(
    curves_by_model: dict[str, dict[str, Any]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    title: str = "Macro-Averaged OvR ROC and Precision-Recall Curves (3-Seed Pooled Tests)",
    dpi: int = 600,
    figsize: tuple[float, float] = (11.2, 4.5),
) -> Path:
    """Plot Fig 07: Side-by-side Macro-Averaged OvR ROC and Precision-Recall curves."""
    if not curves_by_model:
        raise ValueError("curves_by_model must not be empty.")

    with ieee_style_context():
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=figsize, facecolor="white")

        ax_roc.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color="#94A3B8", linewidth=1.0, label="Chance (AUC = 0.5000)")

        for idx, (model_name, cdata) in enumerate(curves_by_model.items()):
            color = MODEL_COLORS.get(model_name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
            linestyle = IEEE_MODEL_LINESTYLES.get(model_name, "-")
            fpr = np.asarray(cdata["fpr"], dtype=np.float64)
            tpr = np.asarray(cdata["tpr"], dtype=np.float64)
            roc_auc = float(cdata["roc_auc"])
            rec = np.asarray(cdata["recall"], dtype=np.float64)
            prec = np.asarray(cdata["precision"], dtype=np.float64)
            pr_auc = float(cdata["pr_auc"])

            ax_roc.plot(
                fpr,
                tpr,
                color=color,
                linestyle=linestyle,
                linewidth=1.9,
                label=f"{model_name} (AUC = {roc_auc:.4f})",
            )
            ax_pr.plot(
                rec,
                prec,
                color=color,
                linestyle=linestyle,
                linewidth=1.9,
                label=f"{model_name} (AP = {pr_auc:.4f})",
            )

        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.03)
        ax_roc.set_xlabel("False Positive Rate", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_roc.set_ylabel("True Positive Rate", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_roc.set_title("Macro-Averaged OvR ROC Curve", fontsize=10.5, fontweight="bold", pad=10)
        ax_roc.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, loc="lower right")
        _style_axis(ax_roc, grid_axis="both")
        add_panel_tag(ax_roc, "(a)", loc="above")

        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(0.0, 1.03)
        ax_pr.set_xlabel("Recall", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_pr.set_ylabel("Precision", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_pr.set_title("Macro-Averaged OvR Precision-Recall Curve", fontsize=10.5, fontweight="bold", pad=10)
        ax_pr.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, loc="lower left")
        _style_axis(ax_pr, grid_axis="both")
        add_panel_tag(ax_pr, "(b)", loc="above")

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.98)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        else:
            fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_per_class_f1_radar_bar(
    radar_scores: dict[str, dict[str, float]],
    bar_scores: dict[str, dict[str, dict[str, float]]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    radar_title: str = "6-Class F1 (%) on Motion Blur (Test_Blur)",
    bar_title: str = "6-Class F1 (%) on Domain-Enriched Test (Mean +/- Std)",
    title: str = "Per-Class Defect Recognition Breakdown Across Models (3-Seed Mean)",
    dpi: int = 600,
    figsize: tuple[float, float] = (12.2, 4.9),
) -> Path:
    """Plot Fig 08: Polar 6-class radar chart and grouped per-class bar chart."""
    if not radar_scores or not bar_scores:
        raise ValueError("radar_scores and bar_scores must not be empty.")

    display_classes = [_format_class_label(c) for c in class_names]
    n_cls = len(class_names)
    angles = np.linspace(0.0, 2.0 * np.pi, n_cls, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    with ieee_style_context():
        fig = plt.figure(figsize=figsize, facecolor="white")
        gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.25), wspace=0.28)
        ax_rad = fig.add_subplot(gs[0, 0], projection="polar")
        ax_bar = fig.add_subplot(gs[0, 1])

        min_r_val = 100.0
        for idx, (model_name, cls_map) in enumerate(radar_scores.items()):
            vals = [float(cls_map[c]) for c in class_names]
            min_r_val = min(min_r_val, min(vals))
            vals_closed = vals + [vals[0]]
            color = MODEL_COLORS.get(model_name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
            linestyle = IEEE_MODEL_LINESTYLES.get(model_name, "-")
            marker = IEEE_MODEL_MARKERS.get(model_name, "o")
            ax_rad.plot(
                angles_closed,
                vals_closed,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                label=model_name,
            )
            ax_rad.fill(angles_closed, vals_closed, color=color, alpha=0.08)

        r_floor = max(0.0, float(np.floor((min_r_val - 8.0) / 10.0) * 10.0))
        ax_rad.set_ylim(r_floor, 102.0)
        r_ticks = np.linspace(r_floor, 100.0, 5)
        ax_rad.set_yticks(r_ticks)
        ax_rad.set_yticklabels([f"{t:.0f}%" for t in r_ticks], fontsize=7.2, color="#475569")
        ax_rad.set_rlabel_position(30.0)
        ax_rad.set_xticks(angles)
        ax_rad.set_xticklabels(display_classes, fontsize=8.2, fontweight="bold", color="#0F172A")
        ax_rad.tick_params(axis="x", pad=13)
        ax_rad.grid(color=IEEE_GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.8)
        ax_rad.spines["polar"].set_color(IEEE_SPINE_COLOR)
        ax_rad.spines["polar"].set_linewidth(0.8)
        ax_rad.set_title(f"(a) {radar_title}", fontsize=10.2, fontweight="bold", pad=22)

        x = np.arange(n_cls, dtype=np.float64)
        model_names = list(bar_scores.keys())
        n_m = len(model_names)
        bar_w = 0.74 / max(1, n_m)
        min_b_val = 100.0

        for m_idx, m_name in enumerate(model_names):
            means = [float(bar_scores[m_name][c]["mean"]) for c in class_names]
            stds = [float(bar_scores[m_name][c]["std"]) for c in class_names]
            min_b_val = min(min_b_val, min(means))
            offset = (m_idx - (n_m - 1) / 2.0) * bar_w
            color = MODEL_COLORS.get(m_name, CLASS_PALETTE[m_idx % len(CLASS_PALETTE)])
            bars = ax_bar.bar(
                x + offset,
                means,
                yerr=stds,
                capsize=2.2,
                error_kw={"elinewidth": 0.85, "ecolor": "#1E293B"},
                width=bar_w * 0.92,
                color=color,
                edgecolor="#1E293B",
                linewidth=0.45,
                label=m_name,
            )
            for b_idx, bar in enumerate(bars):
                val = means[b_idx]
                std_v = stds[b_idx]
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + std_v + 1.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#0F172A",
                )

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(display_classes, rotation=16, ha="right", fontsize=8.3)
        ax_bar.set_ylabel("F1-Score (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
        y_floor = max(0.0, float(np.floor((min_b_val - 12.0) / 10.0) * 10.0))
        ax_bar.set_ylim(y_floor, 111.0)
        ax_bar.set_title(bar_title, fontsize=10.2, fontweight="bold", pad=10)
        _style_axis(ax_bar, grid_axis="y")
        add_panel_tag(ax_bar, "(b)", loc="above")

        handles, labels = ax_bar.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.92 if title else 0.98),
                ncol=min(3, len(handles)),
                frameon=True,
                fontsize=8.0,
            )

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.985)
            fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.16)
        else:
            fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.16)
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_gradcam_and_ca_profiles(
    samples: list[dict[str, Any]],
    models: dict[str, Any],
    ca_profiles: list[dict[str, Any]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    device: str = "cpu",
    alpha: float = 0.45,
    model_order: tuple[str, ...] = ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"),
    model_titles: dict[str, str] | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    title: str = "Grad-CAM Visual Attention and Stage-5 CA Directional Profiles (Seed 42)",
    dpi: int = 600,
) -> Path:
    """Plot Fig 10: 4-row x 5-col [Original | M1/M2/M3 Grad-CAM | Stage-5 CA a_w/a_h Profiles]."""
    from src.evaluation.gradcam import GradCAM, overlay_cam_on_gray

    if not samples or len(samples) != len(ca_profiles):
        raise ValueError("samples and ca_profiles must be non-empty and have matching lengths.")

    default_titles = {
        "mobilenetv2": "MobileNetV2\n(Baseline)",
        "cbam_mobilenetv2": "CBAM-MobileNetV2\n(Reference)",
        "ca_ms_mobilenetv2": "CA-MS-MobileNetV2\n(Proposed)",
    }
    if model_titles:
        default_titles.update(model_titles)

    resolved_device = device if (not str(device).startswith("cuda") or cv2 is not None) else "cpu"
    import torch

    dev_obj = torch.device("cpu") if (str(resolved_device).startswith("cuda") and not torch.cuda.is_available()) else torch.device(resolved_device)

    overlays_by_model: dict[str, list[tuple[np.ndarray, int, float]]] = {}
    for m_key in model_order:
        model = models[m_key].to(dev_obj).eval()
        res_list: list[tuple[np.ndarray, int, float]] = []
        with GradCAM(model) as cam_extractor:
            for sample in samples:
                gray = _to_gray_224(sample["gray"])
                cam_map, pred_idx, probs = cam_extractor.generate(
                    sample["tensor"],
                    target_class=sample.get("label_idx"),
                )
                overlay_rgb = overlay_cam_on_gray(gray, cam_map, alpha=alpha)
                conf_pct = float(probs[pred_idx] * 100.0)
                res_list.append((overlay_rgb, pred_idx, conf_pct))
        overlays_by_model[m_key] = res_list

    n_rows = len(samples)
    col_headers = [
        "Original Input",
        default_titles[model_order[0]],
        default_titles[model_order[1]],
        default_titles[model_order[2]],
        "Stage-5 CA Profiles\n(Top: a_w, Right: a_h)",
    ]

    with ieee_style_context():
        fig = plt.figure(figsize=(14.4, 2.95 * n_rows + 0.9), facecolor="white")
        outer_gs = fig.add_gridspec(
            n_rows,
            5,
            width_ratios=(1.0, 1.0, 1.0, 1.0, 1.32),
            wspace=0.14,
            hspace=0.20,
        )

        for row_idx, (sample, ca_prof) in enumerate(zip(samples, ca_profiles)):
            gray_224 = _to_gray_224(sample["gray"])
            orig_rgb = np.stack([gray_224, gray_224, gray_224], axis=-1)
            row_label = sample.get("display_label") or _format_class_label(str(sample.get("label_name", "")))
            true_idx = sample.get("label_idx")

            ax0 = fig.add_subplot(outer_gs[row_idx, 0])
            ax0.imshow(orig_rgb)
            ax0.set_xticks([])
            ax0.set_yticks([])
            ax0.set_ylabel(row_label, fontsize=9.2, fontweight="bold", color="#0F172A", labelpad=8)
            for spine in ax0.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(IEEE_GRID_COLOR)
                spine.set_linewidth(0.8)
            if row_idx == 0:
                ax0.set_title(col_headers[0], fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")

            for col_offset, m_key in enumerate(model_order):
                ax = fig.add_subplot(outer_gs[row_idx, 1 + col_offset])
                overlay_rgb, pred_idx, conf_pct = overlays_by_model[m_key][row_idx]
                pred_name = _format_class_label(class_names[pred_idx]) if 0 <= pred_idx < len(class_names) else str(pred_idx)
                is_correct = true_idx is None or int(pred_idx) == int(true_idx)
                ax.imshow(overlay_rgb)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(
                    0.03,
                    0.96,
                    f"{pred_name}: {conf_pct:.1f}%",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.3,
                    color="white",
                    bbox={
                        "facecolor": "#0F172A" if is_correct else "#991B1B",
                        "alpha": 0.78,
                        "edgecolor": "none",
                        "pad": 2.0,
                    },
                )
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#B91C1C" if not is_correct else IEEE_GRID_COLOR)
                    spine.set_linewidth(1.2 if not is_correct else 0.8)
                if row_idx == 0:
                    ax.set_title(col_headers[1 + col_offset], fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")

            sub_gs = outer_gs[row_idx, 4].subgridspec(
                2,
                2,
                width_ratios=(2.8, 1.0),
                height_ratios=(1.0, 2.8),
                wspace=0.06,
                hspace=0.06,
            )
            ax_top = fig.add_subplot(sub_gs[0, 0])
            ax_img = fig.add_subplot(sub_gs[1, 0])
            ax_right = fig.add_subplot(sub_gs[1, 1])

            y_prof = np.asarray(ca_prof["y_profile"], dtype=np.float32)
            x_prof = np.asarray(ca_prof["x_profile"], dtype=np.float32)
            xs = np.arange(224, dtype=np.float32)

            ax_img.imshow(gray_224, cmap="gray", vmin=0, vmax=255)
            ax_img.set_xlim(0, 223)
            ax_img.set_ylim(223, 0)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for spine in ax_img.spines.values():
                spine.set_visible(True)
                spine.set_color(IEEE_SPINE_COLOR)
                spine.set_linewidth(0.75)

            x_min, x_max = float(np.min(x_prof)), float(np.max(x_prof))
            x_span = max(0.015, x_max - x_min)
            x_lo = max(0.0, x_min - 0.22 * x_span)
            x_hi = min(1.0, x_max + 0.22 * x_span)
            ax_top.plot(xs, x_prof, color=IEEE_MODEL_COLORS["Baseline"], linewidth=1.3)
            ax_top.fill_between(xs, x_lo, x_prof, color=IEEE_MODEL_COLORS["Baseline"], alpha=0.18)
            ax_top.set_xlim(0, 223)
            ax_top.set_ylim(x_lo, x_hi)
            ax_top.set_yticks([x_min, x_max])
            ax_top.set_yticklabels([f"{x_min:.3f}", f"{x_max:.3f}"], fontsize=5.8)
            ax_top.tick_params(axis="x", labelbottom=False, length=0)
            ax_top.set_ylabel("a_w", fontsize=7.2, labelpad=4)
            _style_axis(ax_top, grid_axis="both")
            if row_idx == 0:
                ax_top.set_title(col_headers[4], fontsize=9.8, fontweight="bold", pad=10, color="#0F172A")

            y_min, y_max = float(np.min(y_prof)), float(np.max(y_prof))
            y_span = max(0.015, y_max - y_min)
            y_lo = max(0.0, y_min - 0.22 * y_span)
            y_hi = min(1.0, y_max + 0.22 * y_span)
            ax_right.plot(y_prof, xs, color=IEEE_MODEL_COLORS["Proposed"], linewidth=1.3)
            ax_right.fill_betweenx(xs, y_lo, y_prof, color=IEEE_MODEL_COLORS["Proposed"], alpha=0.18)
            ax_right.set_ylim(223, 0)
            ax_right.set_xlim(y_lo, y_hi)
            ax_right.set_xticks([y_min, y_max])
            ax_right.set_xticklabels([f"{y_min:.3f}", f"{y_max:.3f}"], fontsize=5.8)
            ax_right.tick_params(axis="y", labelleft=False, length=0)
            ax_right.set_xlabel("a_h", fontsize=7.2, labelpad=3)
            _style_axis(ax_right, grid_axis="both")

        if title:
            fig.suptitle(title, fontsize=12.0, fontweight="bold", color="#0F172A", y=0.978)
        fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.04)
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_tsne_three_models(
    embeddings_by_model: list[tuple[str, np.ndarray, np.ndarray, float, float]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    seed: int = 42,
    perplexity: float = 30.0,
    title: str = "t-SNE Feature Representation Separation (1280-D Penultimate Embeddings)",
    dpi: int = 600,
    figsize: tuple[float, float] = (13.4, 4.7),
) -> Path:
    """Plot Fig 11: 3-panel t-SNE projections with 1280-D Silhouette & Davies-Bouldin annotations."""
    if len(embeddings_by_model) != 3:
        raise ValueError(f"Expected 3 models in embeddings_by_model, got {len(embeddings_by_model)}.")

    with ieee_style_context():
        fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor="white")
        tags = ("(a)", "(b)", "(c)")

        for idx, (ax, (model_title, emb, labels, sil_score, dbi_score)) in enumerate(
            zip(axes, embeddings_by_model)
        ):
            coords = _compute_tsne_2d(emb, perplexity=perplexity, seed=seed)
            y_arr = np.asarray(labels, dtype=np.int64)
            for cls_idx, cls_name in enumerate(class_names):
                mask = y_arr == cls_idx
                if not np.any(mask):
                    continue
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=16,
                    alpha=0.78,
                    color=CLASS_PALETTE[cls_idx % len(CLASS_PALETTE)],
                    edgecolors="white",
                    linewidths=0.3,
                    label=_format_class_label(cls_name),
                )
            ax.set_title(
                f"{tags[idx]} {model_title}\n(Silhouette: {sil_score:.4f} | DBI: {dbi_score:.4f})",
                fontsize=9.4,
                fontweight="bold",
                color="#0F172A",
                pad=8,
            )
            ax.set_xlabel("t-SNE Dimension 1", fontsize=8.8, color="#334155")
            if idx == 0:
                ax.set_ylabel("t-SNE Dimension 2", fontsize=8.8, color="#334155")
            _style_axis(ax, grid_axis="both")

        handles, labels_leg = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels_leg,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.92 if title else 0.98),
                ncol=min(6, len(handles)),
                frameon=True,
                facecolor="white",
                edgecolor="#CBD5E1",
                fontsize=8.2,
                markerscale=1.4,
            )

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.985)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)


def plot_pareto_efficiency_and_stress(
    pareto_records: list[dict[str, Any]],
    stress_records: dict[str, dict[str, dict[str, float]]],
    save_path: str | Path,
    pdf_path: str | Path | None = None,
    x_key: str = "gpu_latency_ms",
    y_key: str = "blur_f1",
    x_label: str = "GPU Inference Latency (ms/image)",
    y_label: str = "Motion-Blur Macro-F1 (%)",
    title: str = "Accuracy-Latency-Params Pareto Frontier and Conveyor Stress Drop",
    dpi: int = 600,
    figsize: tuple[float, float] = (12.8, 5.0),
) -> Path:
    """Plot Fig 12: Pareto frontier (latency/params/accuracy) and multi-condition stress bars."""
    if not pareto_records or not stress_records:
        raise ValueError("pareto_records and stress_records must not be empty.")

    with ieee_style_context():
        fig, (ax_par, ax_str) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": (1.05, 1.15)},
            facecolor="white",
        )

        xs = [float(rec[x_key]) for rec in pareto_records]
        ys = [float(rec[y_key]) for rec in pareto_records]

        # Compute non-dominated Pareto front (minimize x_key, maximize y_key).
        sorted_pts = sorted(pareto_records, key=lambda r: (float(r[x_key]), -float(r[y_key])))
        pareto_pts: list[tuple[float, float]] = []
        best_y = -float("inf")
        for rec in sorted_pts:
            y_val = float(rec[y_key])
            if y_val > best_y:
                pareto_pts.append((float(rec[x_key]), y_val))
                best_y = y_val
        if len(pareto_pts) >= 2:
            ax_par.plot(
                [p[0] for p in pareto_pts],
                [p[1] for p in pareto_pts],
                linestyle="--",
                linewidth=1.35,
                color="#64748B",
                alpha=0.85,
                zorder=2,
                label="Pareto Frontier",
            )

        for idx, rec in enumerate(pareto_records):
            name = str(rec["name"])
            color = rec.get("color") or MODEL_COLORS.get(name, "#475569")
            marker = rec.get("marker") or IEEE_MODEL_MARKERS.get(name, "o")
            params_m = float(rec.get("params_m", 2.3))
            size = max(70.0, (params_m - 1.5) * 110.0)
            x_val = float(rec[x_key])
            y_val = float(rec[y_key])
            is_highlight = bool(rec.get("highlight", False))

            ax_par.scatter(
                x_val,
                y_val,
                s=size,
                marker=marker,
                color=color,
                edgecolors="#0F172A",
                linewidths=1.15 if is_highlight else 0.75,
                alpha=0.92,
                zorder=5 if is_highlight else 4,
            )

            offset = rec.get("offset", (8, 6))
            ha = rec.get("ha", "left")
            va = rec.get("va", "center")
            short_name = str(rec.get("short_name", name))
            label_txt = f"{short_name}\n({params_m:.2f}M, {y_val:.1f}%)"
            ax_par.annotate(
                label_txt,
                xy=(x_val, y_val),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.3,
                fontweight="bold" if is_highlight else "normal",
                color="#0F172A",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#FEF2F2" if is_highlight else "#F8FAFC",
                    "edgecolor": "#B91C1C" if is_highlight else "#CBD5E1",
                    "linewidth": 0.9 if is_highlight else 0.6,
                },
                arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.75},
                zorder=6,
            )

        x_span = max(xs) - min(xs) if max(xs) > min(xs) else 5.0
        y_span = max(ys) - min(ys) if max(ys) > min(ys) else 5.0
        ax_par.set_xlim(max(0.0, min(xs) - 0.24 * x_span), max(xs) + 0.42 * x_span)
        ax_par.set_ylim(min(ys) - 0.25 * y_span, max(ys) + 0.28 * y_span)
        ax_par.set_xlabel(x_label, fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_par.set_ylabel(y_label, fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_par.set_title("Architecture Pareto (Seed 42, Size = Params)", fontsize=10.3, fontweight="bold", pad=10)
        _style_axis(ax_par, grid_axis="both")
        add_panel_tag(ax_par, "(a)", loc="above")

        model_names = list(stress_records.keys())
        conditions = list(next(iter(stress_records.values())).keys())
        x_pos = np.arange(len(conditions), dtype=np.float64)
        bar_w = 0.75 / max(1, len(model_names))

        for m_idx, m_name in enumerate(model_names):
            means = [float(stress_records[m_name][c]["mean"]) for c in conditions]
            stds = [float(stress_records[m_name][c]["std"]) for c in conditions]
            base_val = means[0]
            offset = (m_idx - (len(model_names) - 1) / 2.0) * bar_w
            color = MODEL_COLORS.get(m_name, CLASS_PALETTE[m_idx % len(CLASS_PALETTE)])
            bars = ax_str.bar(
                x_pos + offset,
                means,
                yerr=stds,
                capsize=2.0,
                error_kw={"elinewidth": 0.8, "ecolor": "#1E293B"},
                width=bar_w * 0.90,
                color=color,
                edgecolor="#1E293B",
                linewidth=0.45,
                label=m_name,
            )
            for c_idx, bar in enumerate(bars):
                val = means[c_idx]
                std_v = stds[c_idx]
                txt = f"{val:.1f}" if c_idx == 0 else f"{val:.1f}\n({val - base_val:+.1f})"
                ax_str.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + std_v + 1.5,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    color="#0F172A",
                )

        ax_str.set_xticks(x_pos)
        ax_str.set_xticklabels(conditions, fontsize=8.6)
        ax_str.set_ylim(0.0, 122.0)
        ax_str.set_yticks([0, 20, 40, 60, 80, 100])
        ax_str.set_xlabel("Evaluation Split / Conveyor Stress Condition", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_str.set_ylabel("Macro-F1 (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax_str.set_title("Multi-Condition Macro-F1 & Drop (Delta pp)", fontsize=10.3, fontweight="bold", pad=10)
        ax_str.legend(
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            fontsize=7.6,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=min(3, len(model_names)),
        )
        _style_axis(ax_str, grid_axis="y")
        add_panel_tag(ax_str, "(b)", loc="above")

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold", color="#0F172A", y=0.98)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        else:
            fig.tight_layout()
        return _finalize_figure(fig, save_path, dpi=dpi, pdf_path=pdf_path)
