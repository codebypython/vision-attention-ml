"""Contract and end-to-end verification tests for unified 4-model benchmark infrastructure."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import nbformat
import numpy as np
import pandas as pd
import torch

from src.datasets import CLASS_NAMES
from src.evaluation.gradcam import GradCAM
from src.models.ca_ms_mobilenet_v2_v2 import V2_SCREENING_CANDIDATES
from src.models.external_backbones import align_state_dict_keys
from src.models.factory import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


def _create_synthetic_benchmark_dataset(base_dir: Path) -> Path:
    """Create tiny deterministic manifests across all splits for fast unified benchmark testing."""
    rng = np.random.default_rng(42)
    m_dir = base_dir / "manifests"
    s_dir = base_dir / "stress_test"
    i_dir = base_dir / "images"
    m_dir.mkdir(parents=True, exist_ok=True)
    s_dir.mkdir(parents=True, exist_ok=True)

    specs = (
        ("train_aug.csv", m_dir, 2),
        ("val.csv", m_dir, 2),
        ("test_neu_clean.csv", m_dir, 2),
        ("test_enriched.csv", m_dir, 2),
        ("test_blur_7px.csv", s_dir, 2),
        ("test_blur_11px.csv", s_dir, 2),
        ("test_blur.csv", s_dir, 2),
        ("test_glare.csv", s_dir, 2),
    )
    for csv_name, out_dir, per_cls in specs:
        rows = []
        tag = csv_name.replace(".csv", "")
        for lbl_idx, cls_name in enumerate(CLASS_NAMES):
            c_dir = i_dir / tag / cls_name
            c_dir.mkdir(parents=True, exist_ok=True)
            for k in range(per_cls):
                fp = c_dir / f"{tag}_{cls_name}_{k:02d}.png"
                cv2.imwrite(str(fp), rng.integers(25, 230, size=(224, 224), dtype=np.uint8))
                rows.append(
                    {
                        "filepath": fp.as_posix(),
                        "label": lbl_idx,
                        "class_name": cls_name,
                        "origin_id": f"{tag}_{cls_name}_{k:02d}",
                        "source": "synth",
                        "aug_tag": "raw",
                    }
                )
        pd.DataFrame(rows).to_csv(out_dir / csv_name, index=False)
    return m_dir


class TestUnified4ModelBenchmark(unittest.TestCase):
    """Verify external backbone adapters, state_dict key alignment, unified script, and notebook."""

    def test_external_backbones_shapes_gradcam_and_key_alignment(self) -> None:
        """Verify ResNet-18, EfficientNet-B0, MobileViT-S handling, GradCAM, and align_state_dict_keys."""
        x = torch.randn(2, 3, 224, 224)
        single = torch.randn(1, 3, 224, 224)

        for model_key, expected_feat_dim in (("resnet18", 512), ("efficientnet_b0", 1280)):
            with self.subTest(model=model_key):
                m = build_model(model_key, num_classes=6, dropout=0.2).eval()
                self.assertTrue(hasattr(m, "conv_head"))
                with torch.no_grad():
                    logits = m(x)
                    feats = m.extract_features(x)
                self.assertEqual(tuple(logits.shape), (2, 6))
                self.assertEqual(tuple(feats.shape), (2, expected_feat_dim))

                with GradCAM(m) as cam:
                    cam_map, pred_idx, probs = cam.generate(single, target_class=0)
                self.assertEqual(cam_map.shape, (224, 224))
                self.assertEqual(probs.shape, (6,))
                self.assertGreaterEqual(pred_idx, 0)
                self.assertEqual(len(m.conv_head._forward_hooks), 0)
                self.assertEqual(len(m.conv_head._backward_hooks), 0)

        # Verify state_dict key alignment across wrapper/DataParallel/head variants.
        r18 = build_model("resnet18", num_classes=6, dropout=0.2)
        sd_backbone = r18.state_dict()
        # 1. Stripped torchvision resnet18 keys + fc.weight instead of fc.1.weight
        sd_bare = {
            (k[9:] if k.startswith("backbone.") else k): v for k, v in sd_backbone.items()
        }
        sd_bare["fc.weight"] = sd_bare.pop("fc.1.weight")
        sd_bare["fc.bias"] = sd_bare.pop("fc.1.bias")
        aligned_bare = align_state_dict_keys(sd_bare, r18)
        r18.load_state_dict(aligned_bare, strict=True)

        # 2. DataParallel + model. prefix
        sd_dp_model = {f"module.model.{k}": v for k, v in sd_bare.items()}
        aligned_dp = align_state_dict_keys(sd_dp_model, r18)
        r18.load_state_dict(aligned_dp, strict=True)

        # 3. MobileViT-S: either works if timm is installed or raises clear ImportError.
        if importlib.util.find_spec("timm") is None:
            with self.assertRaises(ImportError):
                build_model("mobilevit_s", num_classes=6)
        else:
            mvit = build_model("mobilevit_s", num_classes=6).eval()
            with torch.no_grad():
                self.assertEqual(tuple(mvit(x).shape), (2, 6))
                self.assertEqual(tuple(mvit.extract_features(x).shape), (2, 640))

    def test_unified_benchmark_script_end_to_end_synthetic(self) -> None:
        """Run scripts/run_unified_4model_benchmark.py end-to-end on synthetic data with 4 models."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="unified_4m_test_"))
        try:
            manifest_dir = _create_synthetic_benchmark_dataset(tmp_dir / "data")
            ckpt_dir = tmp_dir / "ckpts"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            out_dir = tmp_dir / "out"

            specs = (
                ("mobilenetv2", {}),
                ("ca_ms_mobilenetv2_v2", dict(V2_SCREENING_CANDIDATES["V2-D"])),
                ("resnet18", {}),
                ("efficientnet_b0", {}),
            )
            plan = {}
            for mkey, kw in specs:
                model = build_model(mkey, **kw)
                p = ckpt_dir / f"{mkey}_seed42_best.pth"
                torch.save(
                    {
                        "model_name": mkey,
                        "model_kwargs": kw,
                        "seed": 42,
                        "model_state_dict": model.state_dict(),
                    },
                    p,
                )
                plan[mkey] = [{"seed": 42, "path": str(p), "model_kwargs": kw}]

            cfg_path = tmp_dir / "checkpoints_config.json"
            cfg_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_unified_4model_benchmark.py"),
                "--manifest-dir",
                str(manifest_dir),
                "--checkpoints-config",
                str(cfg_path),
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--batch-size",
                "4",
                "--gpu-warmup",
                "1",
                "--gpu-runs",
                "2",
                "--cpu-warmup",
                "1",
                "--cpu-runs",
                "2",
                "--skip-progressive",
            ]
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"Benchmark failed:\n{proc.stdout}\n{proc.stderr}")

            for fname in (
                "unified_main_comparison.csv",
                "unified_main_comparison.json",
                "unified_main_comparison.md",
                "unified_per_class_metrics.csv",
                "unified_all_runs.json",
                "environment.json",
            ):
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing output: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0)

            df_main = pd.read_csv(out_dir / "unified_main_comparison.csv")
            self.assertEqual(len(df_main), 4)
            self.assertIn("MACs (G)", (out_dir / "unified_main_comparison.md").read_text(encoding="utf-8"))

            fig_dir = out_dir / "figures"
            for stem in (
                "fig_u01_pareto_blur_latency_macs",
                "fig_u03_per_class_blur_comparison",
                "fig_u04_gradcam_4models_grid",
            ):
                self.assertTrue((fig_dir / f"{stem}.png").is_file())
                self.assertTrue((fig_dir / "ieee_pdf" / f"{stem}.pdf").is_file())
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_notebook_04_structure_isolation_and_hygiene(self) -> None:
        """Validate 04_Kaggle_Unified_4Model_Benchmark.ipynb nbformat, /tmp isolation, and hygiene."""
        nb_path = PROJECT_ROOT / "notebooks" / "04_Kaggle_Unified_4Model_Benchmark.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        full_text = "\n".join(cell.source for cell in nb.cells)
        self.assertEqual(EMOJI_PATTERN.findall(full_text), [])
        self.assertNotIn(chr(36), full_text)
        self.assertIn("/tmp/vision-attention-ml", full_text)
        self.assertIn("STEEL_CACHE_DIR", full_text)
        self.assertIn("run_unified_4model_benchmark.py", full_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
