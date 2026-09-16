"""Wave 3 Architecture Diagram (Fig 3) and Batch 2 GPU Training Runner (7 runs)."""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class RunSpec:
    """Single deterministic training run specification for Batch 2."""

    index: int
    label: str
    model_name: str
    seed: int
    ca_stages: tuple[int, ...]
    use_multiscale: bool
    use_ca: bool
    checkpoint_tag: str | None


BATCH2_RUNS: tuple[RunSpec, ...] = (
    RunSpec(
        index=0,
        label="Model 3 seed 42 (Table 2 & Table 3 Row 6)",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=1,
        label="Model 3 seed 123 (Table 2)",
        model_name="ca_ms_mobilenetv2",
        seed=123,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=2,
        label="Model 3 seed 2026 (Table 2)",
        model_name="ca_ms_mobilenetv2",
        seed=2026,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=3,
        label="Ablation +MS-DW only (Table 3)",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=False,
        checkpoint_tag="t3_ms_only",
    ),
    RunSpec(
        index=4,
        label="Ablation +CA only (Table 3)",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=False,
        use_ca=True,
        checkpoint_tag="t3_ca_only",
    ),
    RunSpec(
        index=5,
        label="Ablation Stage 7 (Table 3)",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(7,),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag="t3_stage7",
    ),
    RunSpec(
        index=6,
        label="Ablation Stage 2-7 (Table 3)",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(2, 3, 4, 5, 6, 7),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag="t3_stage2to7",
    ),
)


def _draw_box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    textcolor: str = "#0F172A",
    fontsize: float = 8.8,
    fontweight: str = "normal",
    lw: float = 1.3,
    pad: float = 0.25,
    rounding: float = 0.7,
    zorder: int = 3,
) -> None:
    """Draw a rounded architectural node box with centered multi-line text."""
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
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
        linespacing=1.28,
        zorder=zorder + 1,
    )


def _draw_container(
    ax: Any,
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
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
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


def _draw_arrow(
    ax: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.35,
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


def _draw_circle_op(
    ax: Any,
    cx: float,
    cy: float,
    radius: float,
    symbol: str,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#1E293B",
    fontsize: float = 12.0,
    zorder: int = 4,
) -> None:
    """Draw a circular element-wise operation node (e.g., residual add)."""
    from matplotlib.patches import Circle

    circ = Circle(
        (cx, cy),
        radius=radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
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


def generate_fig3_architecture(save_path: Path, dpi: int = 300) -> Path:
    """Generate 300-DPI academic block diagram of CA_MS_InvertedResidual and Stage 4-6 placement."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15.4, 10.6), facecolor="white")
    fig.suptitle(
        "CA-MS-MobileNetV2: CA_MS_InvertedResidual Block and Backbone Stage Placement",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )

    # Panel (a): Micro block architecture (9.394 in x 9.328 in -> 10 units = 1.0 in)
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
        fontsize=11.2,
        fontweight="bold",
        color="#0F172A",
    )

    cx = 52.0

    # Input & Expand
    _draw_box(
        ax_a,
        32.0,
        88.4,
        40.0,
        4.6,
        "Input Feature Map x\n(B, C_in, H, W)",
        facecolor="#F8FAFC",
        edgecolor="#475569",
        fontsize=9.0,
    )
    _draw_arrow(ax_a, cx, 88.4, cx, 85.8)

    _draw_box(
        ax_a,
        27.0,
        80.6,
        50.0,
        5.2,
        "1x1 Expand Conv + BN + ReLU6\nC_in -> C_exp (t=6)  |  (B, C_exp, H, W)",
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
        fontsize=8.8,
    )
    _draw_arrow(ax_a, cx, 80.6, cx, 75.4)

    # MS-DW Container
    _draw_container(
        ax_a,
        15.5,
        56.2,
        73.0,
        21.4,
        facecolor="#F0FDF4",
        edgecolor="#059669",
        lw=1.35,
    )
    ax_a.text(
        17.0,
        75.9,
        "MS-DW Module",
        ha="left",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#047857",
        zorder=4,
    )

    _draw_box(
        ax_a,
        32.0,
        71.8,
        40.0,
        3.6,
        "Channel Split (C_exp/2, C_exp/2)",
        facecolor="#FFFFFF",
        edgecolor="#059669",
        fontsize=8.6,
    )

    # Split branches into DWConv 3x3 (x=34) and DWConv 5x5 (x=70)
    _draw_arrow(ax_a, 34.0, 71.8, 34.0, 69.6, color="#047857")
    _draw_arrow(ax_a, 70.0, 71.8, 70.0, 69.6, color="#047857")

    _draw_box(
        ax_a,
        18.0,
        63.4,
        32.0,
        6.2,
        "DWConv 3x3 (stride s, pad=1)\n+ BN + ReLU6   [C_exp/2]",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        fontsize=8.5,
    )
    _draw_box(
        ax_a,
        54.0,
        63.4,
        32.0,
        6.2,
        "DWConv 5x5 (stride s, pad=2)\n+ BN + ReLU6   [C_exp/2]",
        facecolor="#F0FDFA",
        edgecolor="#0D9488",
        fontsize=8.5,
    )

    _draw_arrow(ax_a, 34.0, 63.4, 34.0, 61.4, color="#047857")
    _draw_arrow(ax_a, 70.0, 63.4, 70.0, 61.4, color="#047857")

    _draw_box(
        ax_a,
        32.0,
        57.6,
        40.0,
        3.8,
        "Concat (C_exp)  |  (B, C_exp, H', W')",
        facecolor="#FFFFFF",
        edgecolor="#059669",
        fontsize=8.6,
    )

    # Arrow down into Coordinate Attention container
    _draw_arrow(ax_a, cx, 57.6, cx, 51.2, color="#B45309")

    # Coordinate Attention Container
    _draw_container(
        ax_a,
        15.5,
        17.4,
        73.0,
        37.6,
        facecolor="#FFFBEB",
        edgecolor="#D97706",
        lw=1.35,
    )
    ax_a.text(
        87.0,
        53.3,
        "Coordinate Attention (r=32)",
        ha="right",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#B45309",
        zorder=4,
    )

    # Orthogonal distribution bus at y=51.2 inside CA (cleanly below CA header)
    ax_a.plot([21.0, 64.5], [51.2, 51.2], color="#B45309", lw=1.35, zorder=2)
    ax_a.scatter([cx], [51.2], s=18, color="#B45309", zorder=4)

    # Left CA Identity bypass line down to Scale box
    ax_a.plot([21.0, 21.0], [51.2, 20.3], color="#B45309", lw=1.35, zorder=2)
    _draw_arrow(ax_a, 21.0, 20.3, 35.0, 20.3, color="#B45309")
    ax_a.text(
        19.6,
        35.8,
        "Identity Feature (C_exp, H', W')",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFFBEB", "edgecolor": "none"},
        zorder=3,
    )

    # X-Pool & Y-Pool (vertically aligned with Conv_h & Conv_w at x=39.5 and x=64.5)
    _draw_arrow(ax_a, 39.5, 51.2, 39.5, 49.4, color="#B45309")
    _draw_arrow(ax_a, 64.5, 51.2, 64.5, 49.4, color="#B45309")

    _draw_box(
        ax_a,
        28.5,
        45.2,
        22.0,
        4.2,
        "X-Pool (H', 1)\nOut: (B, C_exp, H', 1)",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        fontsize=8.2,
    )
    _draw_box(
        ax_a,
        53.5,
        45.2,
        22.0,
        4.2,
        "Y-Pool (1, W')\nOut: (B, C_exp, 1, W')",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        fontsize=8.2,
    )

    _draw_arrow(ax_a, 39.5, 45.2, 39.5, 43.8, color="#B45309")
    _draw_arrow(ax_a, 64.5, 45.2, 64.5, 43.8, color="#B45309")

    _draw_box(
        ax_a,
        31.0,
        40.6,
        42.0,
        3.2,
        "Concat (dim=2)  ->  (B, C_exp, H'+W', 1)",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        fontsize=8.3,
    )
    _draw_arrow(ax_a, cx, 40.6, cx, 39.0, color="#B45309")

    _draw_box(
        ax_a,
        28.0,
        34.6,
        48.0,
        4.4,
        "Shared 1x1 Conv + BN + h-swish\nmip = max(8, C_exp / 32)",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        fontsize=8.4,
    )
    _draw_arrow(ax_a, cx, 34.6, cx, 33.0, color="#B45309")

    _draw_box(
        ax_a,
        34.0,
        30.0,
        36.0,
        3.0,
        "Split (H', W')",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        fontsize=8.4,
    )

    _draw_arrow(ax_a, 39.5, 30.0, 39.5, 28.4, color="#B45309")
    _draw_arrow(ax_a, 64.5, 30.0, 64.5, 28.4, color="#B45309")

    _draw_box(
        ax_a,
        28.5,
        24.0,
        22.0,
        4.4,
        "Conv_h 1x1 + Sigmoid\nWeight a_h: (H', 1)",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        fontsize=8.2,
    )
    _draw_box(
        ax_a,
        53.5,
        24.0,
        22.0,
        4.4,
        "Conv_w 1x1 + Sigmoid\nWeight a_w: (1, W')",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        fontsize=8.2,
    )

    _draw_arrow(ax_a, 39.5, 24.0, 39.5, 21.8, color="#B45309")
    _draw_arrow(ax_a, 64.5, 24.0, 64.5, 21.8, color="#B45309")

    _draw_box(
        ax_a,
        35.0,
        18.8,
        34.0,
        3.0,
        "Scale: feat * a_h * a_w",
        facecolor="#FDE68A",
        edgecolor="#B45309",
        fontsize=8.6,
        fontweight="bold",
    )

    # Linear Projection & Residual Add
    _draw_arrow(ax_a, cx, 18.8, cx, 15.6)
    _draw_box(
        ax_a,
        27.0,
        10.6,
        50.0,
        5.0,
        "1x1 Linear Projection Conv + BN (no ReLU6)\nC_exp -> C_out  |  (B, C_out, H', W')",
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
        fontsize=8.8,
    )

    _draw_arrow(ax_a, cx, 10.6, cx, 8.4)
    _draw_circle_op(ax_a, cx, 6.9, 1.5, "+", facecolor="#F8FAFC", edgecolor="#334155")
    ax_a.text(
        54.6,
        6.9,
        "Residual Add (if s=1 and C_in == C_out)",
        ha="left",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#1E293B",
    )

    # Outer Residual Skip path on the far left (x=7.5)
    ax_a.plot([32.0, 7.5, 7.5], [90.7, 90.7, 6.9], color="#334155", lw=1.45, zorder=2)
    _draw_arrow(ax_a, 7.5, 6.9, 50.4, 6.9, color="#334155", lw=1.45)
    ax_a.text(
        6.0,
        48.5,
        "Residual Skip Connection (stride s=1 and C_in == C_out)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CBD5E1"},
        zorder=3,
    )

    _draw_arrow(ax_a, cx, 5.4, cx, 3.6)
    _draw_box(
        ax_a,
        32.0,
        0.6,
        40.0,
        3.0,
        "Output (B, C_out, H', W')",
        facecolor="#F8FAFC",
        edgecolor="#475569",
        fontsize=8.8,
    )

    # Panel (b): Macro Backbone Stage Placement (5.082 in x 9.328 in -> 10 units = 1.0 in)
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
        fontsize=11.2,
        fontweight="bold",
        color="#0F172A",
    )

    mx = 25.5
    bw = 42.0
    bx = mx - bw / 2.0

    # Highlight container around Stages 4-6 (split left/right labels avoid center arrow)
    _draw_container(
        ax_b,
        2.0,
        25.6,
        47.0,
        29.2,
        facecolor="#FEF2F2",
        edgecolor="#DC2626",
        lw=1.45,
    )
    ax_b.text(
        3.4,
        53.2,
        "CA-MS Upgrade",
        ha="left",
        va="center",
        fontsize=8.3,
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
        fontsize=8.1,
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
        (
            79.8,
            4.8,
            "Stem: Conv 3x3 (s=2) -> (32, 112, 112)",
            "#EFF6FF",
            "#2563EB",
        ),
        (
            72.0,
            4.8,
            "Stage 1: Std InvRes (t=1, n=1, s=1) -> (16, 112, 112)",
            "#F8FAFC",
            "#64748B",
        ),
        (
            64.2,
            4.8,
            "Stage 2: Std InvRes (t=6, n=2, s=2) -> (24, 56, 56)",
            "#F8FAFC",
            "#64748B",
        ),
        (
            56.4,
            4.8,
            "Stage 3: Std InvRes (t=6, n=3, s=2) -> (32, 28, 28)",
            "#F8FAFC",
            "#64748B",
        ),
        (
            45.6,
            5.4,
            "Stage 4: CA_MS_InvRes (t=6, n=4, s=2)\n28x28 -> (64, 14, 14)",
            "#FFFFFF",
            "#DC2626",
        ),
        (
            36.8,
            5.4,
            "Stage 5: CA_MS_InvRes (t=6, n=3, s=1)\n14x14 -> (96, 14, 14)",
            "#FFFFFF",
            "#DC2626",
        ),
        (
            28.0,
            5.4,
            "Stage 6: CA_MS_InvRes (t=6, n=3, s=2)\n14x14 -> (160, 7, 7)",
            "#FFFFFF",
            "#DC2626",
        ),
        (
            18.4,
            4.8,
            "Stage 7: Std InvRes (t=6, n=1, s=1) -> (320, 7, 7)",
            "#F8FAFC",
            "#64748B",
        ),
        (
            9.8,
            5.4,
            "Classifier Head: Conv 1x1 (1280) -> GAP\n-> Dropout(0.2) -> Linear(1280, 6)",
            "#EFF6FF",
            "#2563EB",
        ),
    ]

    for idx, (y0, bh, label, fc, ec) in enumerate(macro_nodes):
        _draw_box(
            ax_b,
            bx,
            y0,
            bw,
            bh,
            label,
            facecolor=fc,
            edgecolor=ec,
            fontsize=8.2,
            fontweight="bold" if ec == "#DC2626" else "normal",
        )
        if idx < len(macro_nodes) - 1:
            next_y0, next_bh, *_ = macro_nodes[idx + 1]
            arrow_color = "#DC2626" if idx in (5, 6) else "#334155"
            _draw_arrow(ax_b, mx, y0, mx, next_y0 + next_bh, color=arrow_color)

    _draw_box(
        ax_b,
        2.2,
        0.6,
        46.6,
        6.6,
        "Design Rationale (Table 3 Ablation):\n"
        "Stages 4-6 preserve directional X/Y coordinates at 28x28 & 14x14\n"
        "while avoiding Stage 2-3 noise and coarse Stage 7 (7x7) pooling.",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        textcolor="#334155",
        fontsize=7.9,
        fontweight="normal",
        lw=1.0,
    )

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _load_base_config(config_path: Path) -> dict[str, Any]:
    """Load default YAML training configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config YAML not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {config_path}, got {type(raw).__name__}")
    return dict(raw)


def _validate_run_result(spec: RunSpec, result: dict[str, Any]) -> None:
    """Verify saved checkpoint, JSON history, and finite metrics immediately after a run."""
    import json

    ckpt_path = Path(result["checkpoint_path"])
    hist_path = Path(result["history_path"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Run {spec.index} missing checkpoint: {ckpt_path}")
    if not hist_path.is_file():
        raise FileNotFoundError(f"Run {spec.index} missing history JSON: {hist_path}")

    best_epoch = int(result.get("best_epoch", 0))
    val_f1 = float(result.get("val_macro_f1", float("nan")))
    val_acc = float(result.get("best_val_acc", float("nan")))
    if best_epoch <= 0 or not math.isfinite(val_f1) or not math.isfinite(val_acc):
        raise RuntimeError(
            f"Run {spec.index} ({spec.label}) produced invalid summary: "
            f"best_epoch={best_epoch}, val_f1={val_f1}, val_acc={val_acc}"
        )

    history = json.loads(hist_path.read_text(encoding="utf-8"))
    for key in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs"):
        series = history.get(key, [])
        if not series or not all(math.isfinite(float(v)) for v in series):
            raise RuntimeError(f"Run {spec.index} history['{key}'] has empty or non-finite values.")


def run_batch2_range(
    start: int,
    end: int,
    config_path: Path,
    save_dir: Path,
) -> list[dict[str, Any]]:
    """Run an inclusive slice [start, end] of the 7 sequential GPU training experiments."""
    if start < 0 or end >= len(BATCH2_RUNS) or start > end:
        raise ValueError(
            f"Invalid range [{start}, {end}]; valid indices are 0..{len(BATCH2_RUNS) - 1}."
        )

    import torch
    from src.engine.trainer import run_experiment

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Batch 2 training runs, but torch.cuda.is_available() is False.")

    base_cfg = _load_base_config(config_path)
    summaries: list[dict[str, Any]] = []

    for idx in range(start, end + 1):
        spec = BATCH2_RUNS[idx]
        run_cfg = dict(base_cfg)
        run_cfg.update(
            {
                "input_mode": "fusion_3ch",
                "use_enriched_train": True,
                "use_offline_aug": True,
                "ca_stages": list(spec.ca_stages),
                "use_multiscale": spec.use_multiscale,
                "use_ca": spec.use_ca,
                "checkpoint_tag": spec.checkpoint_tag,
            }
        )

        print(
            f"[START] Run {spec.index}/6: {spec.label} | "
            f"model={spec.model_name}, seed={spec.seed}, ca_stages={list(spec.ca_stages)}, "
            f"use_ms={spec.use_multiscale}, use_ca={spec.use_ca}, tag={spec.checkpoint_tag}",
            flush=True,
        )
        t0 = time.perf_counter()
        result = run_experiment(
            model_name=spec.model_name,
            seed=spec.seed,
            config=run_cfg,
            save_dir=str(save_dir),
        )
        elapsed_s = time.perf_counter() - t0
        _validate_run_result(spec, result)

        summary = {
            "index": spec.index,
            "label": spec.label,
            "seed": spec.seed,
            "best_epoch": int(result["best_epoch"]),
            "best_val_acc": float(result["best_val_acc"]),
            "val_macro_f1": float(result["val_macro_f1"]),
            "elapsed_s": round(elapsed_s, 1),
            "checkpoint_path": str(result["checkpoint_path"]),
            "history_path": str(result["history_path"]),
        }
        summaries.append(summary)
        print(
            f"[OK] Run {spec.index}/6 finished in {elapsed_s:.1f}s | "
            f"best_ep={summary['best_epoch']} | "
            f"val_acc={summary['best_val_acc'] * 100.0:.2f}% | "
            f"val_f1={summary['val_macro_f1'] * 100.0:.2f}% | "
            f"ckpt={Path(summary['checkpoint_path']).name}",
            flush=True,
        )

        del result
        gc.collect()
        torch.cuda.empty_cache()

    return summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Fig 3 generation and sequential GPU run slicing."""
    parser = argparse.ArgumentParser(
        description="Generate Fig 3 architecture diagram and run Batch 2 GPU experiments (0..6)."
    )
    parser.add_argument(
        "--fig3-only",
        action="store_true",
        help="Only generate reports/figures/fig3_ca_ms_architecture.png on CPU and exit.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Inclusive start run index in 0..6 (default: 0).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=len(BATCH2_RUNS) - 1,
        help=f"Inclusive end run index in 0..{len(BATCH2_RUNS) - 1} (default: {len(BATCH2_RUNS) - 1}).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "default.yaml",
        help="Path to default YAML config.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints",
        help="Directory for saved .pth checkpoints and _history.json logs.",
    )
    parser.add_argument(
        "--fig3-path",
        type=Path,
        default=PROJECT_ROOT / "reports" / "figures" / "fig3_ca_ms_architecture.png",
        help="Output path for Fig 3 PNG.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.fig3_only:
        out_path = generate_fig3_architecture(args.fig3_path, dpi=300)
        print(f"[OK] Saved Fig 3 architecture diagram to {out_path}", flush=True)
        return 0

    run_batch2_range(
        start=args.start,
        end=args.end,
        config_path=args.config,
        save_dir=args.save_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
