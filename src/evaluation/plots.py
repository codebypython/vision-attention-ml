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
) -> Path:
    """Plot Fig 4: 2-panel Train/Val Loss and Validation Macro-F1 (%) with +/- Std shaded bands."""
    if not histories_by_model:
        raise ValueError("histories_by_model must not be empty.")

    with ieee_style_context():
        fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="white")

        for idx, (model_name, runs) in enumerate(histories_by_model.items()):
            color = MODEL_COLORS.get(model_name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])

            train_loss = _stack_seed_series(runs, "train_loss")
            val_loss = _stack_seed_series(runs, "val_loss")

            if train_loss is not None:
                epochs_tr = np.arange(1, train_loss.shape[1] + 1)
                ax_loss.plot(
                    epochs_tr,
                    train_loss.mean(axis=0),
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.65,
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
                    linewidth=2.0,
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
                ax_f1.plot(epochs_f1, mean_f1, linewidth=2.1, color=color, label=model_name)
                ax_f1.fill_between(epochs_f1, mean_f1 - std_f1, mean_f1 + std_f1, color=color, alpha=0.16)
                ax_f1.set_ylabel(f1_label, fontsize=10.5, fontweight="bold", color="#0F172A")

        ax_loss.set_title("Training & Validation Loss", fontsize=11, fontweight="bold", color="#0F172A")
        ax_loss.set_xlabel("Epoch", fontsize=10, fontweight="bold", color="#0F172A")
        ax_loss.set_ylabel("Loss", fontsize=10.5, fontweight="bold", color="#0F172A")
        ax_loss.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8, ncol=2)
        _style_axis(ax_loss, grid_axis="both")

        ax_f1.set_title("Validation Macro-F1 Trajectory", fontsize=11, fontweight="bold", color="#0F172A")
        ax_f1.set_xlabel("Epoch", fontsize=10, fontweight="bold", color="#0F172A")
        ax_f1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="lower right")
        _style_axis(ax_f1, grid_axis="both")

        fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=1.02)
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
    figsize: tuple[float, float] = (IEEE_DOUBLE_COL_WIDTH, 3.25),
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
        y_high = min(102.0, max(max_b, max_g) + 3.0)
        ax_blur.set_ylim(y_low, y_high)

        handles, labels = ax_blur.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.94 if title else 0.99),
                ncol=min(4, len(handles)),
                frameon=True,
            )

        if title:
            fig.suptitle(title, fontsize=10.5, fontweight="bold", y=1.01)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.85))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))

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
