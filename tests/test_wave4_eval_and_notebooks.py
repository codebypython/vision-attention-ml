"""Wave 3 verification tests for 22-checkpoint evaluation, 5 tables, 12 IEEE PNG/PDF figures, and standalone notebooks."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import nbformat
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "src"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
IEEE_PDF_DIR = FIGURES_DIR / "ieee_pdf"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
MANIFEST_DIR = PROJECT_ROOT / "data" / "processed" / "manifests"
CLEANROOM_TEMP_DIR = Path(r"C:\Users\kien1\AppData\Local\Temp\agy_cleanroom_nb_test")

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

EXPECTED_TABLE_STEMS: tuple[str, ...] = (
    "table1_data_ablation",
    "table2_main_comparison",
    "table3_arch_ablation",
    "table4_stress_test",
    "table5_per_class_metrics",
)

EXPECTED_CHECKPOINTS: tuple[str, ...] = (
    "t1_cfgA_mobilenetv2_seed42_best.pth",
    "t1_cfgA_mobilenetv2_seed123_best.pth",
    "t1_cfgA_mobilenetv2_seed2026_best.pth",
    "t1_cfgB_mobilenetv2_seed42_best.pth",
    "t1_cfgB_mobilenetv2_seed123_best.pth",
    "t1_cfgB_mobilenetv2_seed2026_best.pth",
    "t1_cfgC_mobilenetv2_seed42_best.pth",
    "t1_cfgC_mobilenetv2_seed123_best.pth",
    "t1_cfgC_mobilenetv2_seed2026_best.pth",
    "mobilenetv2_seed42_best.pth",
    "mobilenetv2_seed123_best.pth",
    "mobilenetv2_seed2026_best.pth",
    "cbam_mobilenetv2_seed42_best.pth",
    "cbam_mobilenetv2_seed123_best.pth",
    "cbam_mobilenetv2_seed2026_best.pth",
    "ca_ms_mobilenetv2_seed42_best.pth",
    "ca_ms_mobilenetv2_seed123_best.pth",
    "ca_ms_mobilenetv2_seed2026_best.pth",
    "t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_stage7_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth",
)

SEED42_DEMO_CHECKPOINTS: tuple[str, ...] = (
    "mobilenetv2_seed42_best.pth",
    "cbam_mobilenetv2_seed42_best.pth",
    "ca_ms_mobilenetv2_seed42_best.pth",
)

SEEDS: tuple[int, ...] = (42, 123, 2026)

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
    r"\\(frac|sigma|rho|beta|alpha|le|ge|times|pm|cdot|begin|end|textbf|textit)\b"
)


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


def _assert_finite_json(obj: Any, label: str) -> None:
    """Recursively verify JSON values contain no unexpected None or non-finite floats."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if val is None and key not in ("gpu_latency_ms", "gpu_fps"):
                raise AssertionError(f"Unexpected null value for '{key}' in {label}")
            _assert_finite_json(val, label)
    elif isinstance(obj, list):
        for item in obj:
            _assert_finite_json(item, label)
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float {obj!r} in {label}")


def _assert_no_src_imports(source: str, cell_label: str) -> None:
    """Assert a notebook code cell parses via AST and contains zero imports from 'src'."""
    tree = ast.parse(source, filename=cell_label)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    raise AssertionError(f"Forbidden src import in {cell_label}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "src" or mod.startswith("src."):
                raise AssertionError(f"Forbidden src import in {cell_label}: from {mod} import ...")


def _stage_cleanroom_directory(target_dir: Path) -> None:
    """Stage isolated temp folder with 2 notebooks, 3 seed-42 .pth files, and 12 test images."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for nb_name in ("01_Train_Pipeline.ipynb", "02_Demo_Upload_Inspect.ipynb"):
        shutil.copy2(NOTEBOOKS_DIR / nb_name, target_dir / nb_name)

    for ckpt_name in SEED42_DEMO_CHECKPOINTS:
        shutil.copy2(CHECKPOINTS_DIR / ckpt_name, target_dir / ckpt_name)

    test_csv = MANIFEST_DIR / "test_neu_clean.csv"
    sample_dir = target_dir / "sample_images"
    per_class: dict[str, int] = {}
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cls_name = str(row["class_name"]).strip()
            if per_class.get(cls_name, 0) >= 2:
                continue
            src_img = PROJECT_ROOT / row["filepath"]
            dst_dir = sample_dir / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_dir / src_img.name)
            per_class[cls_name] = per_class.get(cls_name, 0) + 1

    if len(per_class) != 6 or sum(per_class.values()) != 12:
        raise AssertionError(f"Expected 12 sample images (2 per 6 classes), got {per_class}")


def _run_notebook_isolated(notebook_path: Path, work_dir: Path, extra_env: dict[str, str]) -> dict[str, Any]:
    """Execute a notebook via nbclient inside an isolated subprocess without repo PYTHONPATH."""
    runner_code = (
        "import base64, json, sys\n"
        "from pathlib import Path\n"
        "import nbformat\n"
        "from nbclient import NotebookClient\n"
        "nb_path = Path(sys.argv[1])\n"
        "nb = nbformat.read(nb_path, as_version=4)\n"
        "client = NotebookClient(nb, timeout=300, kernel_name='python3', "
        "resources={'metadata': {'path': str(nb_path.parent)}})\n"
        "client.execute()\n"
        "texts = []\n"
        "png_count = 0\n"
        "for cell in nb.cells:\n"
        "    if cell.cell_type != 'code':\n"
        "        continue\n"
        "    for out in cell.outputs:\n"
        "        if out.output_type == 'stream':\n"
        "            texts.append(out.text)\n"
        "        elif out.output_type in ('display_data', 'execute_result'):\n"
        "            data = out.get('data', {})\n"
        "            if 'text/plain' in data:\n"
        "                texts.append(data['text/plain'])\n"
        "            if 'image/png' in data:\n"
        "                raw = base64.b64decode(data['image/png'])\n"
        "                if len(raw) > 1000:\n"
        "                    png_count += 1\n"
        "print(json.dumps({'png_count': png_count, 'text': '\\n'.join(texts)}))\n"
    )

    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env.update(extra_env)

    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(notebook_path)],
        cwd=str(work_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=360,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Notebook execution failed ({notebook_path.name}, exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


class TestWave4EvalAndNotebooks(unittest.TestCase):
    """Comprehensive Wave 3 verification suite for 22 checkpoints, 5 tables, 12 IEEE figures, and standalone notebooks."""

    def test_eval_script_ast_and_repo_hygiene(self) -> None:
        """Verify Wave 3 evaluation scripts AST validity and zero emojis/raw LaTeX."""
        for py_path in (
            SCRIPTS_DIR / "generate_all_results.py",
            SRC_DIR / "evaluation" / "plots.py",
            Path(__file__),
        ):
            self.assertTrue(py_path.is_file(), f"Missing {py_path}")
            src_text = py_path.read_text(encoding="utf-8")
            ast.parse(src_text, filename=str(py_path))
            _assert_clean_text(src_text, str(py_path.relative_to(PROJECT_ROOT)), allow_dollar=True)

    def test_tables_exist_no_nans_consistent_and_clean(self) -> None:
        """Verify all_checkpoints_eval.json (22 runs) and Tables 1-5 (.csv, .json, .md) completeness and hygiene."""
        all_eval_path = TABLES_DIR / "all_checkpoints_eval.json"
        self.assertTrue(all_eval_path.is_file(), f"Missing {all_eval_path}")
        all_eval = json.loads(all_eval_path.read_text(encoding="utf-8"))
        self.assertEqual(set(all_eval.keys()), set(EXPECTED_CHECKPOINTS))
        _assert_finite_json(all_eval, "all_checkpoints_eval.json")

        for stem in EXPECTED_TABLE_STEMS:
            for ext in (".csv", ".json", ".md"):
                file_path = TABLES_DIR / f"{stem}{ext}"
                self.assertTrue(file_path.is_file(), f"Missing table artifact: {file_path}")
                content = file_path.read_text(encoding="utf-8")
                self.assertGreater(len(content.strip()), 0, f"Empty table file: {file_path}")
                _assert_clean_text(content, str(file_path.relative_to(PROJECT_ROOT)), allow_dollar=False)

                if ext == ".csv":
                    with file_path.open("r", encoding="utf-8", newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    self.assertGreater(len(rows), 0, f"Empty CSV: {file_path}")
                    for row in rows:
                        for col, val in row.items():
                            self.assertIsNotNone(val, f"None cell in {file_path}:{col}")
                            cleaned = str(val).strip().lower()
                            self.assertNotIn(cleaned, ("", "nan", "null", "none", "inf", "-inf"))
                elif ext == ".json":
                    payload = json.loads(content)
                    _assert_finite_json(payload, str(file_path.relative_to(PROJECT_ROOT)))

        t1_json = json.loads((TABLES_DIR / "table1_data_ablation.json").read_text(encoding="utf-8"))
        t2_json = json.loads((TABLES_DIR / "table2_main_comparison.json").read_text(encoding="utf-8"))
        t3_json = json.loads((TABLES_DIR / "table3_arch_ablation.json").read_text(encoding="utf-8"))
        t4_json = json.loads((TABLES_DIR / "table4_stress_test.json").read_text(encoding="utf-8"))
        t5_json = json.loads((TABLES_DIR / "table5_per_class_metrics.json").read_text(encoding="utf-8"))

        t1 = t1_json["rows"]
        t2 = t2_json["rows"]
        t3 = t3_json["rows"]
        t4 = t4_json["rows"]
        t5 = t5_json["rows"]

        self.assertEqual(len(t1), 4)
        self.assertEqual(len(t2), 3)
        self.assertEqual(len(t3), 6)
        self.assertEqual(len(t4), 3)
        self.assertEqual(len(t5), 54)

        # Cross-check Table 1 3-seed means against all_checkpoints_eval.json
        for row in t1:
            ckpts = row["checkpoints"]
            self.assertEqual(len(ckpts), 3)
            for split_key, col_prefix in (
                ("val", "val"),
                ("test_neu_clean", "neu_clean"),
                ("test_enriched", "enriched"),
                ("test_blur", "blur"),
                ("test_glare", "glare"),
            ):
                vals = [float(all_eval[c]["splits"][split_key]["macro_f1"]) for c in ckpts]
                expected_mean = sum(vals) / len(vals)
                self.assertAlmostEqual(float(row[f"{col_prefix}_f1_mean"]), expected_mean, delta=0.02)

        # Cross-check Table 2 & Table 4 consistency + progressive blur/glare curves
        self.assertEqual([r["model_key"] for r in t2], ["mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"])
        self.assertEqual(t4_json["progressive_blur_lengths"], [0, 3, 5, 7, 9, 11, 15])
        self.assertEqual(t4_json["progressive_glare_amplitudes"], [0.0, 0.2, 0.35, 0.5])

        for r2, r4 in zip(t2, t4):
            model_key = r2["model_key"]
            self.assertEqual(model_key, r4["model_key"])
            self.assertAlmostEqual(float(r2["neu_clean_f1_mean"]), float(r4["neu_clean_f1_mean"]), places=2)
            self.assertLess(float(r4["delta_blur_f1_pp_mean"]), 0.0)
            self.assertLess(float(r4["delta_glare_f1_pp_mean"]), 0.0)

            seed_ckpts = [f"{model_key}_seed{s}_best.pth" for s in SEEDS]
            for split_key, col_prefix in (
                ("val", "val"),
                ("test_neu_clean", "neu_clean"),
                ("test_enriched", "enriched"),
                ("test_blur", "blur"),
                ("test_glare", "glare"),
            ):
                vals = [float(all_eval[c]["splits"][split_key]["macro_f1"]) for c in seed_ckpts]
                self.assertAlmostEqual(float(r2[f"{col_prefix}_f1_mean"]), sum(vals) / len(vals), delta=0.02)

            self.assertEqual(list(r4["progressive_blur"].keys()), ["0px", "3px", "5px", "7px", "9px", "11px", "15px"])
            self.assertEqual(list(r4["progressive_glare"].keys()), ["0.00", "0.20", "0.35", "0.50"])
            for entry in list(r4["progressive_blur"].values()) + list(r4["progressive_glare"].values()):
                self.assertGreaterEqual(float(entry["f1_mean"]), 0.0)
                self.assertLessEqual(float(entry["f1_mean"]), 100.0)

        # Cross-check Table 3 seed-42 runs against all_checkpoints_eval.json
        self.assertEqual(t3[0]["checkpoint"], "mobilenetv2_seed42_best.pth")
        self.assertEqual(t3[-1]["checkpoint"], "ca_ms_mobilenetv2_seed42_best.pth")
        self.assertEqual(t3[-1]["ca_stages"], "[4, 5, 6]")
        for row in t3:
            ckpt_eval = all_eval[row["checkpoint"]]
            self.assertAlmostEqual(float(row["neu_clean_f1"]), float(ckpt_eval["splits"]["test_neu_clean"]["macro_f1"]), places=2)
            self.assertAlmostEqual(float(row["blur_f1"]), float(ckpt_eval["splits"]["test_blur"]["macro_f1"]), places=2)
            self.assertAlmostEqual(float(row["glare_f1"]), float(ckpt_eval["splits"]["test_glare"]["macro_f1"]), places=2)

        # Cross-check Table 5 per-class metrics bounds
        self.assertEqual(t5_json["splits"], ["test_neu_clean", "test_enriched", "test_blur"])
        self.assertEqual(len(t5_json["classes"]), 6)
        for row in t5:
            self.assertGreater(int(row["support"]), 0)
            for metric_col in ("precision_mean", "recall_mean", "f1_mean"):
                self.assertGreaterEqual(float(row[metric_col]), 0.0)
                self.assertLessEqual(float(row[metric_col]), 100.0)

    def test_all_12_figures_and_pdfs_high_res_600_dpi_and_no_legacy(self) -> None:
        """Verify exact 12 600-DPI PNGs, exact 12 matching vector PDFs, and zero legacy fig1..fig8 artifacts."""
        expected_pngs = {f"{stem}.png" for stem in EXPECTED_FIGURE_STEMS}
        expected_pdfs = {f"{stem}.pdf" for stem in EXPECTED_FIGURE_STEMS}

        self.assertEqual(list(FIGURES_DIR.glob("fig[1-8]_*.png")), [], "Legacy fig1_..fig8_ PNGs must be removed.")
        self.assertEqual(list(IEEE_PDF_DIR.glob("fig[1-8]_*.pdf")), [], "Legacy fig1_..fig8_ PDFs must be removed.")

        actual_pngs = {p.name for p in FIGURES_DIR.glob("*.png")}
        actual_pdfs = {p.name for p in IEEE_PDF_DIR.glob("*.pdf")}
        self.assertEqual(actual_pngs, expected_pngs)
        self.assertEqual(actual_pdfs, expected_pdfs)

        for stem in EXPECTED_FIGURE_STEMS:
            png_path = FIGURES_DIR / f"{stem}.png"
            pdf_path = IEEE_PDF_DIR / f"{stem}.pdf"
            with self.subTest(figure=stem):
                self.assertTrue(png_path.is_file(), f"Missing PNG: {png_path}")
                self.assertGreater(png_path.stat().st_size, 100_000, f"PNG too small: {png_path}")
                with Image.open(png_path) as img:
                    width, height = img.size
                    self.assertGreaterEqual(width, 3000)
                    self.assertGreaterEqual(height, 2000)
                    dpi = img.info.get("dpi")
                    self.assertIsNotNone(dpi, f"Missing DPI metadata on {png_path.name}")
                    self.assertGreaterEqual(float(dpi[0]), 599.0)
                    self.assertGreaterEqual(float(dpi[1]), 599.0)

                self.assertTrue(pdf_path.is_file(), f"Missing PDF: {pdf_path}")
                self.assertGreater(pdf_path.stat().st_size, 10_000, f"PDF too small: {pdf_path}")
                self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"), f"Invalid PDF header: {pdf_path}")

    def test_notebooks_hygiene_and_isolated_cleanroom_execution(self) -> None:
        """Verify notebooks are self-contained and Run All passes inside isolated temp directory."""
        for nb_name in ("01_Train_Pipeline.ipynb", "02_Demo_Upload_Inspect.ipynb"):
            nb_path = NOTEBOOKS_DIR / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = nbformat.read(nb_path, as_version=4)
            nbformat.validate(nb)

            full_text = "\n".join(cell.source for cell in nb.cells)
            _assert_clean_text(full_text, f"notebooks/{nb_name}", allow_dollar=False)

            for cell_idx, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                _assert_no_src_imports(cell.source, f"{nb_name}#cell{cell_idx}")

        try:
            _stage_cleanroom_directory(CLEANROOM_TEMP_DIR)
            self.assertFalse((CLEANROOM_TEMP_DIR / "src").exists())

            # 1. Run 02_Demo_Upload_Inspect.ipynb untouched on co-located .pth + 12 images (clean + blur/glare + CA profiles)
            demo_out = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "02_Demo_Upload_Inspect.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={},
            )
            self.assertGreaterEqual(demo_out["png_count"], 6)
            for marker in (
                "Probability (%)",
                "Latency (ms/image)",
                "Throughput (FPS)",
                "Accuracy (%)",
                "Macro-F1 (%)",
                "Conveyor Stress Single-Sample Inspection",
                "Motion Blur (7px)",
                "Motion Blur (11px)",
                "Specular Glare (0.35)",
                "Stage-5 Coordinate Attention Directional Profiles (a_h(y) and a_w(x))",
                "Batch Conveyor Stress Robustness Summary",
            ):
                self.assertIn(marker, demo_out["text"])

            # 2. Run 01_Train_Pipeline.ipynb (NB_EPOCHS=2 smoke mode + Grad-CAM + Stage-5 CA profile extraction)
            train_out = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "01_Train_Pipeline.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={"NB_EPOCHS": "2"},
            )
            self.assertGreaterEqual(train_out["png_count"], 3)
            self.assertIn("Verified Contract 4.3 checkpoint round-trip reload", train_out["text"])
            self.assertIn("[OK] Stage-5 CA Directional Profiles extracted:", train_out["text"])
            self.assertIn("leaked_hooks=0", train_out["text"])

            # 3. Verify 02_Demo_Upload_Inspect.ipynb remains idempotent even after 01 outputs exist
            demo_recheck = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "02_Demo_Upload_Inspect.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={},
            )
            self.assertGreaterEqual(demo_recheck["png_count"], 6)
            self.assertIn("Macro-F1 (%)", demo_recheck["text"])
            self.assertIn("Batch Conveyor Stress Robustness Summary", demo_recheck["text"])
        finally:
            if CLEANROOM_TEMP_DIR.exists():
                shutil.rmtree(CLEANROOM_TEMP_DIR)
        self.assertFalse(CLEANROOM_TEMP_DIR.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
