"""Wave 4 verification tests for Tables 1-4, Figures 1-8, and isolated clean-room notebooks."""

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
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
MANIFEST_DIR = PROJECT_ROOT / "data" / "processed" / "manifests"
CLEANROOM_TEMP_DIR = Path(r"C:\Users\kien1\AppData\Local\Temp\agy_cleanroom_nb_test")

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_class_distribution.png",
    "fig2_preprocessing_grid.png",
    "fig3_ca_ms_architecture.png",
    "fig4_learning_curves.png",
    "fig5_confusion_matrices.png",
    "fig6_gradcam_comparison.png",
    "fig7_tsne_embeddings.png",
    "fig8_efficiency_and_stress.png",
)

EXPECTED_TABLE_STEMS: tuple[str, ...] = (
    "table1_data_ablation",
    "table2_main_comparison",
    "table3_arch_ablation",
    "table4_stress_test",
)

SEED42_DEMO_CHECKPOINTS: tuple[str, ...] = (
    "mobilenetv2_seed42_best.pth",
    "cbam_mobilenetv2_seed42_best.pth",
    "ca_ms_mobilenetv2_seed42_best.pth",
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
    """Recursively verify JSON values contain no None or non-finite floats."""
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
    """Comprehensive Wave 4 checks for evaluation scripts, tables, 8 figures, and notebooks."""

    def test_eval_script_ast_and_repo_hygiene(self) -> None:
        """Verify scripts/generate_all_results.py AST validity and zero emojis/raw LaTeX in Wave 4 scripts."""
        gen_script = SCRIPTS_DIR / "generate_all_results.py"
        self.assertTrue(gen_script.is_file(), f"Missing {gen_script}")
        src_text = gen_script.read_text(encoding="utf-8")
        ast.parse(src_text, filename=str(gen_script))
        # Python source may reference "$" inside guard checks (e.g., if "$" in content), so only enforce emoji/raw TeX here.
        _assert_clean_text(src_text, "scripts/generate_all_results.py", allow_dollar=True)
        _assert_clean_text(Path(__file__).read_text(encoding="utf-8"), Path(__file__).name, allow_dollar=True)

    def test_tables_exist_no_nans_consistent_and_clean(self) -> None:
        """Verify all_checkpoints_eval.json and Tables 1-4 (.csv, .json, .md) completeness and hygiene."""
        all_eval_path = TABLES_DIR / "all_checkpoints_eval.json"
        self.assertTrue(all_eval_path.is_file(), f"Missing {all_eval_path}")
        all_eval = json.loads(all_eval_path.read_text(encoding="utf-8"))
        self.assertEqual(len(all_eval), 16)
        _assert_finite_json(all_eval, "all_checkpoints_eval.json")

        for stem in EXPECTED_TABLE_STEMS:
            for ext in (".csv", ".json", ".md"):
                file_path = TABLES_DIR / f"{stem}{ext}"
                self.assertTrue(file_path.is_file(), f"Missing table artifact: {file_path}")
                content = file_path.read_text(encoding="utf-8")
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

        t1 = json.loads((TABLES_DIR / "table1_data_ablation.json").read_text(encoding="utf-8"))["rows"]
        t2 = json.loads((TABLES_DIR / "table2_main_comparison.json").read_text(encoding="utf-8"))["rows"]
        t3 = json.loads((TABLES_DIR / "table3_arch_ablation.json").read_text(encoding="utf-8"))["rows"]
        t4 = json.loads((TABLES_DIR / "table4_stress_test.json").read_text(encoding="utf-8"))["rows"]

        self.assertEqual(len(t1), 4)
        self.assertEqual(len(t2), 3)
        self.assertEqual(len(t3), 6)
        self.assertEqual(len(t4), 3)

        # Cross-check Table 1 values against all_checkpoints_eval.json
        for row in t1:
            ckpt_eval = all_eval[row["checkpoint"]]
            self.assertEqual(row["input_mode"], ckpt_eval["input_mode"])
            self.assertAlmostEqual(row["neu_clean_f1"], ckpt_eval["splits"]["test_neu_clean"]["macro_f1"], places=2)
            self.assertAlmostEqual(row["blur_f1"], ckpt_eval["splits"]["test_blur"]["macro_f1"], places=2)

        # Cross-check Table 2 & Table 4 share identical model keys and clean NEU F1
        self.assertEqual([r["model_key"] for r in t2], ["mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"])
        for r2, r4 in zip(t2, t4):
            self.assertEqual(r2["model_key"], r4["model_key"])
            self.assertAlmostEqual(r2["neu_clean_f1_mean"], r4["neu_clean_f1_mean"], places=2)
            self.assertLess(r4["delta_blur_f1_pp_mean"], 0.0)
            self.assertLess(r4["delta_glare_f1_pp_mean"], 0.0)

        # Cross-check Table 3 Config 1 and Config 6 match seed-42 baseline and proposed runs
        self.assertEqual(t3[0]["checkpoint"], "mobilenetv2_seed42_best.pth")
        self.assertEqual(t3[-1]["checkpoint"], "ca_ms_mobilenetv2_seed42_best.pth")
        self.assertEqual(t3[-1]["ca_stages"], "[4, 5, 6]")

    def test_all_8_figures_exist_high_res_and_300_dpi(self) -> None:
        """Verify all 8 figures in reports/figures/ exist, are large PNGs, and have ~300 DPI."""
        for fig_name in EXPECTED_FIGURES:
            fig_path = FIGURES_DIR / fig_name
            with self.subTest(figure=fig_name):
                self.assertTrue(fig_path.is_file(), f"Missing figure: {fig_path}")
                self.assertGreater(fig_path.stat().st_size, 100_000, f"Figure too small: {fig_path}")
                with Image.open(fig_path) as img:
                    width, height = img.size
                    self.assertGreaterEqual(width, 2400)
                    self.assertGreaterEqual(height, 1200)
                    dpi = img.info.get("dpi")
                    self.assertIsNotNone(dpi, f"Missing DPI metadata on {fig_name}")
                    self.assertGreaterEqual(float(dpi[0]), 299.0)
                    self.assertGreaterEqual(float(dpi[1]), 299.0)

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
                ast.parse(cell.source, filename=f"{nb_name}#cell{cell_idx}")
                for line in cell.source.splitlines():
                    stripped = line.strip()
                    self.assertFalse(
                        stripped.startswith("from src") or stripped.startswith("import src"),
                        f"Forbidden src import in {nb_name}: {line}",
                    )

        try:
            _stage_cleanroom_directory(CLEANROOM_TEMP_DIR)
            self.assertFalse((CLEANROOM_TEMP_DIR / "src").exists())

            # 1. Run 02_Demo_Upload_Inspect.ipynb untouched on co-located .pth + 12 images
            demo_out = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "02_Demo_Upload_Inspect.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={},
            )
            self.assertGreaterEqual(demo_out["png_count"], 2)
            self.assertIn("Probability (%)", demo_out["text"])
            self.assertIn("Latency (ms/image)", demo_out["text"])
            self.assertIn("Throughput (FPS)", demo_out["text"])
            self.assertIn("Accuracy (%)", demo_out["text"])
            self.assertIn("Macro-F1 (%)", demo_out["text"])

            # 2. Run 01_Train_Pipeline.ipynb (NB_EPOCHS=2 smoke mode)
            train_out = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "01_Train_Pipeline.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={"NB_EPOCHS": "2"},
            )
            self.assertGreaterEqual(train_out["png_count"], 2)
            self.assertIn("Verified Contract 4.3 checkpoint round-trip reload", train_out["text"])

            # 3. Verify 02_Demo_Upload_Inspect.ipynb remains idempotent even after 01 outputs exist
            demo_recheck = _run_notebook_isolated(
                CLEANROOM_TEMP_DIR / "02_Demo_Upload_Inspect.ipynb",
                work_dir=CLEANROOM_TEMP_DIR,
                extra_env={},
            )
            self.assertGreaterEqual(demo_recheck["png_count"], 2)
            self.assertIn("Macro-F1 (%)", demo_recheck["text"])
        finally:
            if CLEANROOM_TEMP_DIR.exists():
                shutil.rmtree(CLEANROOM_TEMP_DIR)
        self.assertFalse(CLEANROOM_TEMP_DIR.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
