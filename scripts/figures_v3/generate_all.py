"""Master runner for all v3 SVG blueprints and 600-DPI Matplotlib charts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.figures_v3.data_charts import (
    build_or_load_plot_cache,
    plot_ca_directional_profiles,
    plot_data_eda_and_fusion,
    plot_training_and_eval_suite,
    plot_u05_gradcam_grid,
    plot_unified_comparison_charts,
)
from scripts.figures_v3.svg_diagrams import generate_all_svg_diagrams


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all v3 SVG blueprints and data charts.")
    parser.add_argument("--from-cache", action="store_true", help="Reuse cached GPU arrays when available.")
    parser.add_argument("--recompute-cache", action="store_true", help="Force GPU cache recomputation.")
    parser.add_argument("--svg-only", action="store_true", help="Render only SVG architecture diagrams.")
    args = parser.parse_args()

    deep_fig_dir = PROJECT_ROOT / "reports/unified_4models/deep_figures"
    uni_fig_dir = PROJECT_ROOT / "reports/unified_4models/figures"

    print("[V3_GEN] Rendering 5 SVG architecture blueprints...")
    svg_pngs = generate_all_svg_diagrams(deep_fig_dir, scale=3.0)
    print(f"[V3_GEN] Rendered {len(svg_pngs)} SVG blueprints.")
    if args.svg_only:
        return

    cache = build_or_load_plot_cache(recompute=bool(args.recompute_cache and not args.from_cache))
    print("[V3_GEN] Plotting EDA, Fusion, and FastCA directional profiles...")
    plot_data_eda_and_fusion(deep_fig_dir)
    plot_ca_directional_profiles(deep_fig_dir, cache["ca_profiles"])

    print("[V3_GEN] Plotting unified cross-model comparison charts...")
    plot_unified_comparison_charts(uni_fig_dir)
    plot_u05_gradcam_grid(uni_fig_dir, cache["u05_samples"])

    print("[V3_GEN] Plotting training, CM, ROC/PR, t-SNE, Bootstrap CI, and Grad-CAM strips...")
    plot_training_and_eval_suite(deep_fig_dir, cache)
    print("[V3_GEN] ALL_V3_FIGURES_DONE")


if __name__ == "__main__":
    main()
