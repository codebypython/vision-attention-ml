"""Assemble publication-grade ML_report_final.docx from live JSON/CSV metrics and OMML equations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.docx_theme import configure_dut_document
from scripts.ml_omml import audit_docx_omml
from scripts.report_sections.ch1_intro import build_chapter1
from scripts.report_sections.ch2_methods import build_chapter2
from scripts.report_sections.ch3_experiments import build_chapter3
from scripts.report_sections.ch4_conclusion import build_chapter4
from scripts.report_sections.front_matter import build_front_matter


def main() -> None:
    uni_dir = PROJECT_ROOT / "reports/unified_4models"
    deep_dir = uni_dir / "deep_analysis"

    main_list: list[dict[str, Any]] = json.loads((uni_dir / "unified_main_comparison.json").read_text(encoding="utf-8"))
    main_stats = {row["model_key"]: row for row in main_list}
    prog_rows: list[dict[str, Any]] = json.loads((uni_dir / "unified_stress_progressive.json").read_text(encoding="utf-8"))

    layer_profiles = json.loads((deep_dir / "model_layer_profiles.json").read_text(encoding="utf-8"))
    deep_detail = json.loads((deep_dir / "per_model_detailed_metrics.json").read_text(encoding="utf-8"))
    manifold = json.loads((deep_dir / "feature_manifold_4models.json").read_text(encoding="utf-8"))
    stats_rows = json.loads((deep_dir / "statistical_tests.json").read_text(encoding="utf-8"))

    doc = configure_dut_document(
        header_text="Học máy và Ứng dụng  |  Nhóm 6",
        footer_text="Nguyễn Trung Kiên, Phan Thị Như Ngọc, Nguyễn Thanh Huyền, Lê Nguyễn Châu Anh",
    )

    build_front_matter(doc, PROJECT_ROOT, main_stats)
    build_chapter1(doc, main_stats)
    build_chapter2(doc, PROJECT_ROOT, layer_profiles)
    build_chapter3(doc, PROJECT_ROOT, main_stats, prog_rows, deep_detail, manifold, stats_rows)
    build_chapter4(doc, main_stats)

    out_docx = PROJECT_ROOT / "reports/ML_report_final.docx"
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))

    audit = audit_docx_omml(out_docx)
    print(f"BUILT_DOCX_OK: {out_docx} ({out_docx.stat().st_size} bytes) | audit={audit}")


if __name__ == "__main__":
    main()
