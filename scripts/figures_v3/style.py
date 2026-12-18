"""Unified Academic Minimalist Pastel-Vector Design System v3."""

from __future__ import annotations

import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PALETTE: dict[str, str] = {
    "navy": "#214E6E",
    "navy_stroke": "#1F5A8A",
    "navy_fill": "#EEF5FB",
    "teal": "#0D736D",
    "teal_stroke": "#0F766E",
    "teal_fill": "#ECF8F6",
    "ochre": "#B45309",
    "ochre_stroke": "#B45309",
    "ochre_fill": "#FEF6EC",
    "rose": "#A62C5B",
    "rose_stroke": "#A62C5B",
    "rose_fill": "#FDF1F5",
    "plum": "#6B4C7A",
    "plum_stroke": "#6B4C7A",
    "plum_fill": "#F5F0F8",
    "slate": "#64748B",
    "slate_dark": "#334155",
    "slate_stroke": "#475569",
    "slate_fill": "#F8FAFC",
    "ink": "#0F172A",
    "axis": "#94A3B8",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

MODEL_COLORS_V3: dict[str, str] = {
    "ca_ms_mobilenetv2_v2": PALETTE["rose"],
    "resnet18": PALETTE["navy"],
    "efficientnet_b0": PALETTE["teal"],
    "mobilevit_s": PALETTE["ochre"],
    "mobilenetv2": "#94A3B8",
    "cbam_mobilenetv2": PALETTE["slate"],
    "ca_ms_mobilenetv2": PALETTE["plum"],
}

MODEL_LABELS_V3: dict[str, str] = {
    "ca_ms_mobilenetv2_v2": "CA-MS v2 (V2-D)",
    "resnet18": "CA-ResNet-18",
    "efficientnet_b0": "MSF-EffNet-B0 V5",
    "mobilevit_s": "MobileViT-S V9",
    "mobilenetv2": "MobileNetV2 (Baseline)",
    "cbam_mobilenetv2": "CBAM-MV2",
    "ca_ms_mobilenetv2": "CA-MS v1",
}

CLASS_COLORS_V3: tuple[str, ...] = (
    PALETTE["navy"],
    PALETTE["ochre"],
    PALETTE["teal"],
    PALETTE["rose"],
    PALETTE["plum"],
    PALETTE["slate_dark"],
)

CLASS_VI_LABELS: tuple[str, ...] = (
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted Surface",
    "Rolled-in Scale",
    "Scratches",
)

CLASS_SHORT_LABELS: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted",
    "rolled",
    "scratches",
)


@contextmanager
def apply_v3_style() -> Iterator[None]:
    """Apply Tufte/Academic Minimalist Matplotlib styling with pure white canvas."""
    prev = dict(mpl.rcParams)
    try:
        mpl.rcParams.update(
            {
                "figure.facecolor": PALETTE["bg"],
                "axes.facecolor": PALETTE["bg"],
                "savefig.facecolor": PALETTE["bg"],
                "savefig.dpi": 600,
                "font.family": "sans-serif",
                "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
                "font.size": 10.0,
                "axes.titlesize": 11.2,
                "axes.titleweight": "bold",
                "axes.titlecolor": PALETTE["ink"],
                "axes.labelsize": 10.0,
                "axes.labelcolor": PALETTE["ink"],
                "axes.edgecolor": PALETTE["axis"],
                "axes.linewidth": 0.9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.color": PALETTE["grid"],
                "grid.linestyle": "-",
                "grid.linewidth": 0.6,
                "grid.alpha": 0.85,
                "xtick.color": PALETTE["slate_dark"],
                "ytick.color": PALETTE["slate_dark"],
                "xtick.labelsize": 9.2,
                "ytick.labelsize": 9.2,
                "legend.frameon": True,
                "legend.facecolor": "#FFFFFF",
                "legend.edgecolor": "#CBD5E1",
                "legend.framealpha": 0.95,
                "legend.fontsize": 8.8,
            }
        )
        yield
    finally:
        mpl.rcParams.update(prev)


def save_v3_figure(fig: plt.Figure, out_png: Path, pad_inches: float = 0.14) -> None:
    """Save crisp 600-DPI PNG on pure white background and close figure."""
    import time

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=600, bbox_inches="tight", pad_inches=pad_inches, facecolor="#FFFFFF")
    plt.close(fig)
    for attempt in range(4):
        try:
            os.replace(tmp_png, out_png)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(0.2)


def _find_browser_exe() -> str:
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if os.path.exists(chrome_path):
        return chrome_path
    if os.path.exists(edge_path):
        return edge_path
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for SVG rendering.")


def render_svg_to_png(
    svg_path: Path,
    png_path: Path,
    width: int,
    height: int,
    scale: float = 3.0,
) -> None:
    """Render an SVG file to a crisp high-DPI PNG via headless Chrome/Edge."""
    exe = _find_browser_exe()
    png_path = png_path.resolve()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    svg_content = svg_path.resolve().read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        html_p = td_p / "render.html"
        ud_p = td_p / "user_data"
        html_p.write_text(
            (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<style>html,body{margin:0;padding:0;background:#FFFFFF;overflow:hidden;}"
                "svg{display:block;}</style></head>"
                f"<body>{svg_content}</body></html>"
            ),
            encoding="utf-8",
        )
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--user-data-dir={ud_p}",
            f"--force-device-scale-factor={scale}",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            html_p.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not png_path.is_file():
            raise RuntimeError(f"Headless SVG render failed ({res.returncode}): {res.stderr}")

    with Image.open(png_path) as im:
        exp_w, exp_h = int(round(width * scale)), int(round(height * scale))
        if im.size != (exp_w, exp_h):
            im.crop((0, 0, min(im.width, exp_w), min(im.height, exp_h))).save(png_path)
        arr = np.asarray(im.convert("RGB"))
        if arr.std() < 1.0:
            raise RuntimeError(f"Rendered PNG appears blank: {png_path}")


def render_svg_batch(jobs: list[tuple[Path, Path, int, int]], scale: float = 3.0) -> None:
    """Render a batch of (svg_path, png_path, width, height) jobs."""
    for svg_p, png_p, w, h in jobs:
        render_svg_to_png(svg_p, png_p, w, h, scale=scale)
