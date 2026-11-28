"""Wave 4 independent verification tests for IEEE paper, course report, design tokens, and HTML viewer."""

from __future__ import annotations

import ast
import csv
import json
import re
import unittest
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
VIEWER_DIR = REPORTS_DIR / "ieee_viewer"
PAPER_PAGES_DIR = VIEWER_DIR / "paper_pages"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

DESIGN_MD_PATH = PROJECT_ROOT / "DESIGN.md"
TOKENS_JSON_PATH = PROJECT_ROOT / "tokens.json"
PROGRESS_MD_PATH = PROJECT_ROOT / "PROGRESS.md"
IEEE_MD_PATH = REPORTS_DIR / "IEEE_Paper_CA_MS_MobileNetV2.md"
IEEE_PDF_PATH = REPORTS_DIR / "IEEE_Paper_CA_MS_MobileNetV2.pdf"
REPORT_MD_PATH = REPORTS_DIR / "Bao_Cao_Do_An.md"
REPORT_PDF_PATH = REPORTS_DIR / "Bao_Cao_Do_An.pdf"
VIEWER_HTML_PATH = VIEWER_DIR / "index.html"

EXPECTED_FIGURE_STEMS: tuple[str, ...] = (
    "fig01_architecture_overview",
    "fig02_preprocessing_fusion_grid",
    "fig03_dataset_distribution_enrichment",
    "fig04_training_dynamics_80ep",
    "fig05_data_ablation_progression",
    "fig06_confusion_matrices_comparison",
    "fig07_roc_pr_curves",
    "fig08_per_class_f1_radar_bar",
    "fig09_progressive_stress_degradation",
    "fig10_gradcam_ca_directional_profiles",
    "fig11_tsne_feature_space",
    "fig12_pareto_accuracy_latency_params",
)

STALE_PRE_UPGRADE_STRINGS: tuple[str, ...] = (
    "17/80",
    "63.72",
    "16 checkpoints",
    "16/16",
    "54.22",
    "98.06",
    "98.98 +/- 0.58",
    "96.30 +/- 2.87",
    "8,667,884",
    "fig1_",
    "fig8_",
)

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)
RAW_TEX_PATTERN = re.compile(
    r"\\(frac|sigma|rho|beta|alpha|le|ge|times|pm|cdot|begin|end|textbf|textit|bm)\b"
)
HEX_COLOR_PATTERN = re.compile(r"#[0-9a-fA-F]{6}\b")


def _assert_clean_text(text: str, label: str, *, allow_dollar: bool = False) -> None:
    """Assert text has zero decorative emojis, zero raw LaTeX commands, and optional zero '$'."""
    emojis = EMOJI_PATTERN.findall(text)
    if emojis:
        raise AssertionError(f"Decorative emojis detected in {label}: {emojis}")
    raw_tex = RAW_TEX_PATTERN.findall(text)
    if raw_tex:
        raise AssertionError(f"Raw LaTeX tokens detected in {label}: {raw_tex}")
    if not allow_dollar and "$" in text:
        raise AssertionError(f"Disallowed '$' character detected in {label}")


def _fmt2(val: Any) -> str:
    """Format numeric value to 2 decimal places matching table markdown/prose conventions."""
    return f"{float(val):.2f}"


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """Load CSV rows cleanly using UTF-8."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestWave5Publications(unittest.TestCase):
    """Independent Wave 4 verification suite for publications, design tokens, PDFs, and viewer."""

    def test_required_files_exist_and_tokens_schema(self) -> None:
        """Verify all Wave 4 deliverables exist, are non-empty, and tokens.json matches Academic Editorial Light."""
        required_files = (
            DESIGN_MD_PATH,
            TOKENS_JSON_PATH,
            IEEE_MD_PATH,
            IEEE_PDF_PATH,
            REPORT_MD_PATH,
            REPORT_PDF_PATH,
            VIEWER_HTML_PATH,
            SCRIPTS_DIR / "build_ieee_paper_pdf.py",
            SCRIPTS_DIR / "build_report_pdf.py",
        )
        for path in required_files:
            with self.subTest(path=str(path.relative_to(PROJECT_ROOT))):
                self.assertTrue(path.is_file(), f"Missing deliverable: {path}")
                self.assertGreater(path.stat().st_size, 0, f"Empty deliverable: {path}")

        page_pngs = sorted(PAPER_PAGES_DIR.glob("page_*.png"))
        self.assertGreaterEqual(len(page_pngs), 6, "Expected >= 6 rendered IEEE paper pages")
        for png_path in page_pngs:
            self.assertGreater(png_path.stat().st_size, 10_000, f"Too small page PNG: {png_path}")
            with Image.open(png_path) as img:
                w, h = img.size
                self.assertGreaterEqual(w, 900)
                self.assertGreaterEqual(h, 1100)

        tokens = json.loads(TOKENS_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(tokens.get("preset"), "Academic Editorial Light")
        self.assertEqual(tokens.get("defaultMode"), "light")
        self.assertTrue(tokens.get("supportsDarkToggle"))
        self.assertFalse(tokens["iconography"]["decorativeEmojisAllowed"])

        light = tokens["modes"]["light"]
        expected_light = {
            "bgBase": "#FAFAF9",
            "bgSurface": "#FFFFFF",
            "bgCanvas": "#F4F4F5",
            "textPrimary": "#18181B",
            "textSecondary": "#3F3F46",
            "textMuted": "#64748B",
            "borderSubtle": "#E4E4E7",
            "accentPrimary": "#1D4ED8",
        }
        for key, expected_val in expected_light.items():
            self.assertEqual(light[key], expected_val, f"Token mismatch for modes.light.{key}")

        self.assertEqual(light["semantic"]["proposed"], "#B91C1C")
        self.assertEqual(light["semantic"]["baseline"], "#0072B2")
        self.assertEqual(light["semantic"]["cbam"], "#D55E00")

        dark = tokens["modes"]["dark"]
        for key in ("bgBase", "bgSurface", "bgCanvas", "textPrimary", "borderSubtle", "accentPrimary"):
            self.assertIn(key, dark)
            self.assertRegex(dark[key], r"^#[0-9a-fA-F]{6}$")

    def test_zero_emoji_zero_dollar_zero_raw_tex_and_ast(self) -> None:
        """Verify zero decorative emojis, zero '$', and zero raw TeX across all Wave 4 docs and scripts."""
        strict_no_dollar_files = (
            DESIGN_MD_PATH,
            TOKENS_JSON_PATH,
            PROGRESS_MD_PATH,
            IEEE_MD_PATH,
            REPORT_MD_PATH,
            VIEWER_HTML_PATH,
        )
        for path in strict_no_dollar_files:
            label = str(path.relative_to(PROJECT_ROOT))
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=label):
                _assert_clean_text(text, label, allow_dollar=False)

        for py_path in (
            SCRIPTS_DIR / "build_ieee_paper_pdf.py",
            SCRIPTS_DIR / "build_report_pdf.py",
            Path(__file__),
        ):
            label = str(py_path.relative_to(PROJECT_ROOT))
            source = py_path.read_text(encoding="utf-8")
            with self.subTest(py=label):
                ast.parse(source, filename=label)
                _assert_clean_text(source, label, allow_dollar=True)

    def test_csv_and_json_numerical_parity_and_no_stale_values(self) -> None:
        """Programmatically verify Table 1-5 CSV and eval JSON metrics match IEEE MD, Bao Cao MD, and HTML."""
        ieee_md = IEEE_MD_PATH.read_text(encoding="utf-8")
        report_md = REPORT_MD_PATH.read_text(encoding="utf-8")
        viewer_html = VIEWER_HTML_PATH.read_text(encoding="utf-8")

        t1_rows = _read_csv_rows(TABLES_DIR / "table1_data_ablation.csv")
        t2_rows = _read_csv_rows(TABLES_DIR / "table2_main_comparison.csv")
        t3_rows = _read_csv_rows(TABLES_DIR / "table3_arch_ablation.csv")
        t4_rows = _read_csv_rows(TABLES_DIR / "table4_stress_test.csv")
        t5_rows = _read_csv_rows(TABLES_DIR / "table5_per_class_metrics.csv")
        all_eval = json.loads((TABLES_DIR / "all_checkpoints_eval.json").read_text(encoding="utf-8"))

        self.assertEqual(len(all_eval), 22)
        self.assertEqual(len(t1_rows), 4)
        self.assertEqual(len(t2_rows), 3)
        self.assertEqual(len(t3_rows), 6)
        self.assertEqual(len(t4_rows), 3)
        self.assertEqual(len(t5_rows), 54)

        expected_values: list[tuple[str, str]] = []
        for row in t1_rows:
            for col in (
                "val_f1_mean",
                "neu_clean_acc_mean",
                "neu_clean_f1_mean",
                "enriched_acc_mean",
                "enriched_f1_mean",
                "blur_f1_mean",
                "glare_f1_mean",
            ):
                expected_values.append((f"table1:{row['config_id']}:{col}", _fmt2(row[col])))

        for row in t2_rows:
            for col in (
                "val_f1_mean",
                "neu_clean_f1_mean",
                "enriched_f1_mean",
                "blur_f1_mean",
                "glare_f1_mean",
                "file_size_mb",
            ):
                expected_values.append((f"table2:{row['model_key']}:{col}", _fmt2(row[col])))
            expected_values.append((f"table2:{row['model_key']}:params", f"{float(row['params_m']):.3f}"))

        for row in t3_rows:
            for col in ("val_f1", "neu_clean_f1", "enriched_f1", "blur_f1", "glare_f1"):
                expected_values.append((f"table3:{row['short_name']}:{col}", _fmt2(row[col])))

        for row in t4_rows:
            for col in (
                "blur_7px_f1_mean",
                "blur_11px_f1_mean",
                "blur_f1_mean",
                "glare_f1_mean",
                "prog_blur_5px_f1_mean",
                "prog_blur_9px_f1_mean",
                "prog_blur_15px_f1_mean",
                "prog_glare_0p20_f1_mean",
                "prog_glare_0p50_f1_mean",
            ):
                expected_values.append((f"table4:{row['model_key']}:{col}", _fmt2(row[col])))

        for row in t5_rows:
            for col in ("precision_mean", "recall_mean", "f1_mean"):
                expected_values.append(
                    (f"table5:{row['model_key']}:{row['split']}:{row['class_name']}:{col}", _fmt2(row[col]))
                )

        # Spot-check analytics summary metrics & best epochs from Wave 2/3 artifacts
        self.assertEqual(
            [all_eval[f"ca_ms_mobilenetv2_seed{s}_best.pth"]["best_epoch"] for s in (42, 123, 2026)],
            [50, 49, 73],
        )
        for token in ("0.9534", "0.8767", "0.4643", "0.4665", "0.4815", "1.0362", "1.0665", "1.0612"):
            expected_values.append(("analytics_meta", token))

        for doc_label, doc_text in (
            ("IEEE_Paper_CA_MS_MobileNetV2.md", ieee_md),
            ("Bao_Cao_Do_An.md", report_md),
            ("ieee_viewer/index.html", viewer_html),
        ):
            missing = [item for item in expected_values if item[1] not in doc_text]
            self.assertEqual(
                missing,
                [],
                f"Missing CSV/JSON metrics in {doc_label}: {missing[:10]}",
            )
            for stale in STALE_PRE_UPGRADE_STRINGS:
                self.assertNotIn(stale, doc_text, f"Stale string '{stale}' found in {doc_label}")

        # Verify section structure in both manuscripts
        for heading in ("## Abstract", "## I. Introduction", "## VII. Conclusion", "## References"):
            self.assertIn(heading, ieee_md)
        for ch_idx in range(1, 7):
            self.assertIn(f"## CHƯƠNG {ch_idx}.", report_md)
        self.assertIn("## TÀI LIỆU THAM KHẢO", report_md)

    def test_pdfs_open_cleanly_and_match_page_renders(self) -> None:
        """Verify both PDFs open cleanly with PyMuPDF, extract non-empty text, and match page PNGs."""
        ieee_doc = pymupdf.open(IEEE_PDF_PATH)
        try:
            ieee_pages = len(ieee_doc)
            self.assertGreaterEqual(ieee_pages, 6)
            self.assertLessEqual(ieee_pages, 12)
            self.assertGreater(ieee_doc.xref_length(), 0)
            ieee_texts = [ieee_doc[i].get_text("text") for i in range(ieee_pages)]
        finally:
            ieee_doc.close()

        for idx, page_txt in enumerate(ieee_texts, start=1):
            self.assertGreater(len(page_txt.strip()), 200, f"Sparse/blank IEEE PDF page {idx}")
        full_ieee_txt = "\n".join(ieee_texts)
        _assert_clean_text(full_ieee_txt, "IEEE_Paper_CA_MS_MobileNetV2.pdf", allow_dollar=False)
        for stale in STALE_PRE_UPGRADE_STRINGS:
            self.assertNotIn(stale, full_ieee_txt, f"Stale '{stale}' in IEEE PDF")
        for key_metric in ("99.45", "87.75", "98.52", "62.01", "0.9534", "0.8767", "0.4643"):
            self.assertIn(key_metric, full_ieee_txt)

        rendered_pages = sorted(PAPER_PAGES_DIR.glob("page_*.png"))
        self.assertEqual(
            [p.name for p in rendered_pages],
            [f"page_{i:02d}.png" for i in range(1, ieee_pages + 1)],
        )

        report_doc = pymupdf.open(REPORT_PDF_PATH)
        try:
            report_pages = len(report_doc)
            self.assertGreaterEqual(report_pages, 20)
            self.assertGreater(report_doc.xref_length(), 0)
            report_texts = [report_doc[i].get_text("text") for i in range(report_pages)]
        finally:
            report_doc.close()

        for idx, page_txt in enumerate(report_texts, start=1):
            self.assertGreater(len(page_txt.strip()), 80, f"Sparse/blank Bao_Cao_Do_An.pdf page {idx}")
        full_report_txt = "\n".join(report_texts)
        _assert_clean_text(full_report_txt, "Bao_Cao_Do_An.pdf", allow_dollar=False)
        for stale in STALE_PRE_UPGRADE_STRINGS:
            self.assertNotIn(stale, full_report_txt, f"Stale '{stale}' in Bao Cao PDF")
        for key_metric in ("99.45", "87.75", "98.52", "62.01", "0.9534", "0.8767", "0.4643", "CHƯƠNG 6"):
            self.assertIn(key_metric, full_report_txt)

    def test_viewer_html_links_tokens_and_zero_rogue_hex(self) -> None:
        """Verify ieee_viewer/index.html resolves all relative assets and avoids rogue CSS hexes."""
        html = VIEWER_HTML_PATH.read_text(encoding="utf-8")

        # Verify zero fetch() / XHR network dependencies (works cleanly over file:// and http://)
        self.assertNotIn("fetch(", html)
        self.assertNotIn("XMLHttpRequest", html)

        # Verify relative links and figure/page arrays resolve to real files
        refs = re.findall(r'(?:src|href)="([^"]*)"', html) + re.findall(r'src:\s*"([^"]+)"', html)
        checked_targets: set[str] = set()
        for rel in refs:
            if not rel or rel.startswith("#") or rel.startswith("data:"):
                continue
            target = (VIEWER_DIR / rel).resolve()
            self.assertTrue(target.is_file(), f"Broken relative target in viewer: {rel} -> {target}")
            checked_targets.add(rel)

        for stem in EXPECTED_FIGURE_STEMS:
            fig_rel = f"../figures/{stem}.png"
            self.assertIn(fig_rel, checked_targets, f"Viewer missing {fig_rel}")
            self.assertTrue((FIGURES_DIR / f"{stem}.png").is_file())

        page_count = len(list(PAPER_PAGES_DIR.glob("page_*.png")))
        for idx in range(1, page_count + 1):
            self.assertIn(f"./paper_pages/page_{idx:02d}.png", checked_targets)

        self.assertIn("../IEEE_Paper_CA_MS_MobileNetV2.pdf", checked_targets)
        self.assertIn("../Bao_Cao_Do_An.pdf", checked_targets)

        # Verify zero rogue hex colors outside :root and [data-theme="dark"] token blocks
        style_match = re.search(r"<style>(.*?)</style>", html, flags=re.DOTALL)
        self.assertIsNotNone(style_match, "Missing inline <style> block in ieee_viewer/index.html")
        css_text = style_match.group(1)
        css_without_tokens = re.sub(
            r"(?::root|\[data-theme=\"dark\"\])\s*\{[^}]*\}",
            "",
            css_text,
            flags=re.DOTALL,
        )
        rogue_hexes = HEX_COLOR_PATTERN.findall(css_without_tokens)
        self.assertEqual(rogue_hexes, [], f"Rogue CSS hex values outside token blocks: {rogue_hexes}")

        # Verify accessibility & 4 boundary states presence
        for marker in (
            'role="dialog"',
            'aria-modal="true"',
            "skeleton-box",
            'id="fig-empty"',
            "Reset Filters",
            "error-fallback",
            "Retry Image",
            'class="table-scroll"',
        ):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
