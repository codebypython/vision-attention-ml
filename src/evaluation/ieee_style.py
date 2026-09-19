"""IEEE conference/transactions Matplotlib styling, colorblind-safe palettes, and dual export helpers."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib

if "matplotlib.pyplot" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.text import Text

IEEE_SINGLE_COL_WIDTH: float = 3.5
IEEE_DOUBLE_COL_WIDTH: float = 7.16

# Okabe-Ito / colorblind-safe model palette with crimson highlight for Proposed.
IEEE_MODEL_COLORS: dict[str, str] = {
    "Baseline": "#0072B2",
    "mobilenetv2": "#0072B2",
    "MobileNetV2": "#0072B2",
    "MobileNetV2 (Baseline)": "#0072B2",
    "CBAM": "#D55E00",
    "cbam_mobilenetv2": "#D55E00",
    "CBAM-MobileNetV2": "#D55E00",
    "CBAM-MobileNetV2 (Reference)": "#D55E00",
    "Proposed": "#B91C1C",
    "ca_ms_mobilenetv2": "#B91C1C",
    "CA-MS-MobileNetV2": "#B91C1C",
    "CA-MS-MobileNetV2 (Proposed)": "#B91C1C",
}

IEEE_MODEL_LINESTYLES: dict[str, str] = {
    "Baseline": "--",
    "mobilenetv2": "--",
    "MobileNetV2": "--",
    "MobileNetV2 (Baseline)": "--",
    "CBAM": "-.",
    "cbam_mobilenetv2": "-.",
    "CBAM-MobileNetV2": "-.",
    "CBAM-MobileNetV2 (Reference)": "-.",
    "Proposed": "-",
    "ca_ms_mobilenetv2": "-",
    "CA-MS-MobileNetV2": "-",
    "CA-MS-MobileNetV2 (Proposed)": "-",
}

IEEE_MODEL_MARKERS: dict[str, str] = {
    "Baseline": "o",
    "mobilenetv2": "o",
    "MobileNetV2": "o",
    "MobileNetV2 (Baseline)": "o",
    "CBAM": "s",
    "cbam_mobilenetv2": "s",
    "CBAM-MobileNetV2": "s",
    "CBAM-MobileNetV2 (Reference)": "s",
    "Proposed": "^",
    "ca_ms_mobilenetv2": "^",
    "CA-MS-MobileNetV2": "^",
    "CA-MS-MobileNetV2 (Proposed)": "^",
}

# Colorblind-safe 6-class palette for NEU-DET / steel defect categories.
IEEE_CLASS_COLORS: list[str] = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#B91C1C",
]

IEEE_GRID_COLOR: str = "#CBD5E1"
IEEE_SPINE_COLOR: str = "#64748B"


def get_ieee_rcparams() -> dict[str, Any]:
    """Return canonical IEEE Transactions Matplotlib rcParams dictionary."""
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": IEEE_GRID_COLOR,
        "axes.linewidth": 0.8,
        "axes.edgecolor": IEEE_SPINE_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": IEEE_GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }


def apply_ieee_style(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply IEEE conference/transactions typography and figure defaults to Matplotlib rcParams."""
    params = get_ieee_rcparams()
    if overrides:
        params.update(overrides)
    plt.rcParams.update(params)
    return params


@contextlib.contextmanager
def ieee_style_context(overrides: dict[str, Any] | None = None) -> Iterator[None]:
    """Temporarily apply IEEE Matplotlib rcParams within a scoped context."""
    params = get_ieee_rcparams()
    if overrides:
        params.update(overrides)
    with plt.rc_context(params):
        yield


def save_ieee_dual(
    fig: plt.Figure,
    png_path: str | Path,
    pdf_path: str | Path | None = None,
    dpi: int = 600,
) -> tuple[Path, Path | None]:
    """Save figure as high-DPI raster PNG and optional TrueType vector PDF, then close fig."""
    out_png = Path(png_path)
    out_pdf = Path(pdf_path) if pdf_path is not None else None

    try:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")

        if out_pdf is not None:
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_pdf, format="pdf", dpi=dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return out_png, out_pdf


def add_panel_tag(
    ax: plt.Axes,
    tag: str = "(a)",
    loc: str = "upper left",
    fontsize: float = 9.5,
    fontweight: str = "bold",
    color: str = "#0F172A",
    with_box: bool | None = None,
) -> Text:
    """Attach a clean IEEE subpanel label such as '(a)' or '(b)' onto an Axes."""
    loc_key = loc.strip().lower()
    if loc_key == "upper left":
        x, y, ha, va = 0.025, 0.96, "left", "top"
        default_box = True
    elif loc_key == "lower left":
        x, y, ha, va = 0.025, 0.04, "left", "bottom"
        default_box = True
    elif loc_key == "upper right":
        x, y, ha, va = 0.975, 0.96, "right", "top"
        default_box = True
    elif loc_key == "above":
        x, y, ha, va = 0.0, 1.025, "left", "bottom"
        default_box = False
    else:
        raise ValueError(
            f"Unsupported loc {loc!r}. Expected 'upper left', 'lower left', 'upper right', or 'above'."
        )

    use_box = default_box if with_box is None else bool(with_box)
    bbox_cfg: dict[str, Any] | None = (
        {
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": IEEE_GRID_COLOR,
            "linewidth": 0.6,
            "alpha": 0.9,
        }
        if use_box
        else None
    )

    return ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=fontweight,
        color=color,
        bbox=bbox_cfg,
        zorder=10,
    )
