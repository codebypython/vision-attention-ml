"""Wave 1 upgrade verification tests (IEEE plotting, progressive stress, fast cache, and trainer tie-breaking)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src.datasets import CLASS_NAMES, SteelDefectDataset
from src.datasets.steel_dataset import _make_dataloader, _resolve_cache_dir
from src.engine.stress_generator import (
    make_progressive_blur_arrays,
    make_progressive_glare_arrays,
)
from src.engine.trainer import run_experiment
from src.evaluation.gradcam import extract_ca_directional_profiles
from src.evaluation.ieee_style import (
    IEEE_CLASS_COLORS,
    IEEE_MODEL_COLORS,
    add_panel_tag,
    get_ieee_rcparams,
    ieee_style_context,
    save_ieee_dual,
)
from src.evaluation.plots import plot_ca_directional_profiles, plot_progressive_degradation
from src.models.factory import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_manifest_dataset(
    base_dir: Path,
    train_per_class: int = 2,
    val_per_class: int = 1,
) -> Path:
    """Create tiny synthetic grayscale images and train_aug/val CSV manifests under base_dir."""
    img_dir = base_dir / "images"
    manifest_dir = base_dir / "manifests"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    idx = 0
    for split_name, count in (("train", train_per_class), ("val", val_per_class)):
        for cls_name in CLASS_NAMES:
            for _ in range(count):
                arr = rng.integers(30, 225, size=(64, 64), dtype=np.uint8)
                img_path = img_dir / f"synth_{idx:03d}_{cls_name}.png"
                if not cv2.imwrite(str(img_path), arr):
                    raise RuntimeError(f"Failed to write synthetic image: {img_path}")
                rows.append(
                    {
                        "split": split_name,
                        "filepath": img_path.as_posix(),
                        "label": cls_name,
                        "origin_id": f"orig_{idx:03d}",
                        "source": "neu_det",
                    }
                )
                idx += 1

    df = pd.DataFrame(rows)
    df[df["split"] == "train"].drop(columns=["split"]).to_csv(
        manifest_dir / "train_aug.csv", index=False
    )
    df[df["split"] == "val"].drop(columns=["split"]).to_csv(
        manifest_dir / "val.csv", index=False
    )
    return manifest_dir


class TestWave1IeeeUpgrade(unittest.TestCase):
    """Independent verification suite for Wave 1 optimization and IEEE publication upgrades."""

    def test_default_config_hyperparameters(self) -> None:
        """Verify configs/default.yaml disables early stopping and uses weight_decay=0.0005."""
        cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
        with cfg_path.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)

        self.assertEqual(cfg["early_stopping_patience"], 0)
        self.assertAlmostEqual(float(cfg["weight_decay"]), 0.0005, places=8)

    def test_steel_dataset_disk_cache_and_vectorized_getitems(self) -> None:
        """Verify C: disk cache populates, reloads in <0.5s, and __getitems__ matches __getitem__."""
        val_csv = PROJECT_ROOT / "data" / "processed" / "manifests" / "val.csv"
        self.assertTrue(val_csv.is_file(), f"Missing manifest: {val_csv}")

        prev_env = os.environ.pop("STEEL_CACHE_DIR", None)
        tmp_cache = Path(tempfile.mkdtemp(prefix="steel_cache_u1_"))
        try:
            default_cache_dir = _resolve_cache_dir()
            self.assertEqual(default_cache_dir.drive.upper(), "C:")
            self.assertEqual(tmp_cache.drive.upper(), "C:")

            os.environ["STEEL_CACHE_DIR"] = str(tmp_cache)

            ds_cold = SteelDefectDataset(
                val_csv,
                input_mode="fusion_3ch",
                cache_in_ram=True,
            )
            self.assertEqual(len(ds_cold), 342)
            self.assertIsNotNone(ds_cold.cached_images)
            self.assertEqual(ds_cold.cached_images.shape, (342, 224, 224, 3))
            self.assertEqual(ds_cold.cached_images.dtype, np.uint8)

            npy_files = list(tmp_cache.glob("*.npy"))
            tmp_files = list(tmp_cache.glob("*.tmp.npy"))
            self.assertEqual(len(npy_files), 1)
            self.assertEqual(len(tmp_files), 0)

            t0 = time.perf_counter()
            ds_warm = SteelDefectDataset(
                val_csv,
                input_mode="fusion_3ch",
                cache_in_ram=True,
            )
            warm_elapsed = time.perf_counter() - t0
            self.assertLess(
                warm_elapsed,
                0.5,
                f"Expected warm disk cache reload < 0.5s, took {warm_elapsed:.3f}s",
            )
            self.assertTrue(np.array_equal(ds_cold.cached_images, ds_warm.cached_images))

            indices = [0, 5, 17, 42]
            for norm_pair in (
                (None, None),
                ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ):
                ds_warm.set_norm_stats(norm_pair[0], norm_pair[1])
                batch_imgs, batch_labels = ds_warm.__getitems__(indices)
                per_item = [ds_warm[i] for i in indices]
                stacked_imgs = torch.stack([item[0] for item in per_item], dim=0)
                stacked_labels = torch.tensor([item[1] for item in per_item], dtype=torch.long)

                max_abs_diff = float((batch_imgs - stacked_imgs).abs().max().item())
                self.assertLess(
                    max_abs_diff,
                    1e-6,
                    f"__getitems__ diverged from stacked __getitem__: max_abs_diff={max_abs_diff}",
                )
                self.assertTrue(torch.equal(batch_labels, stacked_labels))

            loader = _make_dataloader(
                ds_warm,
                batch_size=32,
                num_workers=0,
                shuffle=False,
                drop_last=False,
                seed=42,
            )
            first_imgs, first_labels = next(iter(loader))
            expected_first = torch.stack([ds_warm[i][0] for i in range(32)], dim=0)
            self.assertLess(float((first_imgs - expected_first).abs().max().item()), 1e-6)
            self.assertEqual(tuple(first_labels.shape), (32,))

            ds_uncached = SteelDefectDataset(
                val_csv,
                input_mode="fusion_3ch",
                norm_mean=[0.485, 0.456, 0.406],
                norm_std=[0.229, 0.224, 0.225],
                cache_in_ram=False,
            )
            uncached_items = ds_uncached.__getitems__([0, 5])
            self.assertIsInstance(uncached_items, list)
            self.assertEqual(len(uncached_items), 2)
        finally:
            if prev_env is None:
                os.environ.pop("STEEL_CACHE_DIR", None)
            else:
                os.environ["STEEL_CACHE_DIR"] = prev_env
            shutil.rmtree(tmp_cache, ignore_errors=True)

    def test_trainer_full_epochs_and_val_loss_tie_breaker(self) -> None:
        """Verify trainer completes all 3 epochs with patience=0 and breaks F1 ties via val_loss."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="trainer_u1_"))
        try:
            manifest_dir = _write_synthetic_manifest_dataset(tmp_dir)
            with (PROJECT_ROOT / "configs" / "default.yaml").open("r", encoding="utf-8") as handle:
                base_cfg = yaml.safe_load(handle)

            base_cfg["manifest_dir"] = str(manifest_dir)
            base_cfg["epochs"] = 3
            base_cfg["batch_size"] = 6
            base_cfg["num_workers"] = 0
            base_cfg["warmup_epochs"] = 1

            real_out = run_experiment(
                model_name="mobilenetv2",
                seed=42,
                config=dict(base_cfg),
                save_dir=str(tmp_dir / "ckpt_real"),
            )
            self.assertEqual(len(real_out["history"]["train_loss"]), 3)
            self.assertEqual(len(real_out["history"]["val_loss"]), 3)
            self.assertEqual(len(real_out["history"]["val_f1"]), 3)
            self.assertIn("best_val_loss", real_out)

            history_payload = json.loads(Path(real_out["history_path"]).read_text(encoding="utf-8"))
            self.assertIn("best_val_loss", history_payload)
            best_idx = int(real_out["best_epoch"]) - 1
            self.assertAlmostEqual(
                float(real_out["best_val_loss"]),
                float(real_out["history"]["val_loss"][best_idx]),
                places=6,
            )

            # Tie-breaker + non-improvement full-epoch completion under patience=0.
            tie_cfg = dict(base_cfg)
            tie_cfg["early_stopping_patience"] = 0
            with (
                patch("src.engine.trainer._train_one_epoch", return_value=(0.35, 0.80, True)),
                patch(
                    "src.engine.trainer._evaluate_epoch",
                    side_effect=[
                        (0.80, 0.80, 0.800000),  # Epoch 1: initial best
                        (0.50, 0.80, 0.800005),  # Epoch 2: |dF1|=5e-6 <= 1e-5 & lower val_loss -> tie-break!
                        (0.60, 0.80, 0.800009),  # Epoch 3: |dF1|=4e-6 <= 1e-5 & higher val_loss -> keep Ep 2
                    ],
                ),
            ):
                tie_out = run_experiment(
                    model_name="mobilenetv2",
                    seed=123,
                    config=tie_cfg,
                    save_dir=str(tmp_dir / "ckpt_tie"),
                )

            self.assertEqual(len(tie_out["history"]["val_loss"]), 3)
            self.assertEqual(int(tie_out["best_epoch"]), 2)
            self.assertAlmostEqual(float(tie_out["best_val_loss"]), 0.50, places=6)
            self.assertAlmostEqual(float(tie_out["val_macro_f1"]), 0.800005, places=6)

            tie_history = json.loads(Path(tie_out["history_path"]).read_text(encoding="utf-8"))
            self.assertEqual(int(tie_history["best_epoch"]), 2)
            self.assertAlmostEqual(float(tie_history["best_val_loss"]), 0.50, places=6)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_extract_ca_directional_profiles_and_zero_leaked_hooks(self) -> None:
        """Verify CA directional profiles return (224,) floats in [0, 1] without leaking hooks."""
        model = build_model("ca_ms_mobilenetv2", num_classes=6)
        model.train()
        x = torch.randn(1, 3, 224, 224)

        out = extract_ca_directional_profiles(model, x, stage_idx=5)
        self.assertTrue(model.training, "Model training mode must be restored after extraction.")
        self.assertEqual(set(out.keys()), {"y_profile", "x_profile", "pred_idx", "probs"})

        for key in ("y_profile", "x_profile"):
            arr = out[key]
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.shape, (224,))
            self.assertTrue(np.issubdtype(arr.dtype, np.floating))
            self.assertTrue(bool(np.isfinite(arr).all()))
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)

        probs = out["probs"]
        self.assertEqual(probs.shape, (6,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertGreaterEqual(int(out["pred_idx"]), 0)
        self.assertLess(int(out["pred_idx"]), 6)

        leaked_hooks = sum(
            len(m._forward_hooks) + len(m._backward_hooks) + len(m._forward_pre_hooks)
            for m in model.modules()
        )
        self.assertEqual(leaked_hooks, 0, f"Detected {leaked_hooks} leaked PyTorch hooks.")

        with self.assertRaises(ValueError):
            extract_ca_directional_profiles(model, x, stage_idx=1)

        leaked_after_err = sum(
            len(m._forward_hooks) + len(m._backward_hooks) + len(m._forward_pre_hooks)
            for m in model.modules()
        )
        self.assertEqual(leaked_after_err, 0)

    def test_save_ieee_dual_and_progressive_stress_arrays(self) -> None:
        """Verify save_ieee_dual PNG>=300 DPI + PDF outputs and progressive stress array shapes."""
        rc = get_ieee_rcparams()
        self.assertEqual(rc["pdf.fonttype"], 42)
        self.assertEqual(rc["ps.fonttype"], 42)
        self.assertEqual(IEEE_MODEL_COLORS["Baseline"], "#0072B2")
        self.assertEqual(IEEE_MODEL_COLORS["CBAM"], "#D55E00")
        self.assertEqual(IEEE_MODEL_COLORS["Proposed"], "#B91C1C")
        self.assertEqual(len(IEEE_CLASS_COLORS), 6)

        tmp_dir = Path(tempfile.mkdtemp(prefix="ieee_stress_u1_"))
        try:
            with ieee_style_context():
                fig, ax = plt.subplots(figsize=(3.5, 2.5))
                ax.plot([0, 1, 2], [90.0, 80.0, 75.0], color=IEEE_MODEL_COLORS["Proposed"])
                add_panel_tag(ax, "(a)")
                fig_num = fig.number
                out_png, out_pdf = save_ieee_dual(
                    fig,
                    tmp_dir / "dual_test.png",
                    pdf_path=tmp_dir / "dual_test.pdf",
                    dpi=600,
                )

            self.assertFalse(plt.fignum_exists(fig_num))
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 0)
            self.assertIsNotNone(out_pdf)
            self.assertTrue(out_pdf.is_file() and out_pdf.stat().st_size > 0)
            self.assertTrue(out_pdf.read_bytes().startswith(b"%PDF-"))

            with Image.open(out_png) as pil_img:
                dpi_x, dpi_y = pil_img.info.get("dpi", (0, 0))
            self.assertGreaterEqual(float(dpi_x), 300.0)
            self.assertGreaterEqual(float(dpi_y), 300.0)

            # Verify progressive degradation & CA profile IEEE plot helpers export dual PNG+PDF.
            blur_data = {
                "Baseline": {0: [98.0, 97.5], 7: [62.0, 60.0], 15: [42.0, 40.0]},
                "Proposed": {0: [99.0, 98.8], 7: [76.0, 75.0], 15: [59.0, 58.0]},
            }
            glare_data = {
                "Baseline": {0.0: [98.0, 97.5], 0.35: [91.0, 90.0], 0.50: [84.0, 83.0]},
                "Proposed": {0.0: [99.0, 98.8], 0.35: [96.0, 95.5], 0.50: [93.0, 92.5]},
            }
            deg_png = plot_progressive_degradation(
                blur_data,
                glare_data,
                save_path=tmp_dir / "deg.png",
                pdf_path=tmp_dir / "deg.pdf",
                dpi=300,
            )
            self.assertTrue(deg_png.is_file() and (tmp_dir / "deg.pdf").is_file())

            gray_sample = np.full((224, 224), 120, dtype=np.uint8)
            ca_png = plot_ca_directional_profiles(
                gray_sample,
                y_profile=np.linspace(0.1, 0.9, 224, dtype=np.float32),
                x_profile=np.linspace(0.2, 0.8, 224, dtype=np.float32),
                save_path=tmp_dir / "ca_prof.png",
                pdf_path=tmp_dir / "ca_prof.pdf",
                class_label="scratches",
                pred_conf=98.4,
                dpi=300,
            )
            self.assertTrue(ca_png.is_file() and (tmp_dir / "ca_prof.pdf").is_file())

            # Verify progressive blur and glare array shapes on a tiny clean manifest.
            img_dir = tmp_dir / "stress_imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            stress_rows: list[dict[str, object]] = []
            base_grays: list[np.ndarray] = []
            for idx, cls_name in enumerate(CLASS_NAMES):
                gray = rng.integers(40, 180, size=(224, 224), dtype=np.uint8)
                base_grays.append(gray)
                img_path = img_dir / f"clean_{idx}_{cls_name}.png"
                self.assertTrue(cv2.imwrite(str(img_path), gray))
                stress_rows.append({"filepath": img_path.as_posix(), "label": cls_name})

            clean_csv = tmp_dir / "test_clean_mini.csv"
            pd.DataFrame(stress_rows).to_csv(clean_csv, index=False)

            blur_arrays = make_progressive_blur_arrays(clean_csv)
            self.assertEqual(list(blur_arrays.keys()), [0, 3, 5, 7, 9, 11, 15])
            for length, (imgs, labels) in blur_arrays.items():
                self.assertEqual(len(imgs), 6)
                self.assertEqual(labels, list(range(6)))
                for arr in imgs:
                    self.assertEqual(arr.shape, (224, 224))
                    self.assertEqual(arr.dtype, np.uint8)
            self.assertTrue(np.array_equal(blur_arrays[0][0][0], base_grays[0]))
            self.assertFalse(np.array_equal(blur_arrays[15][0][0], base_grays[0]))

            glare_arrays = make_progressive_glare_arrays(clean_csv)
            self.assertEqual(list(glare_arrays.keys()), [0.0, 0.20, 0.35, 0.50])
            for amp, (imgs, labels) in glare_arrays.items():
                self.assertEqual(len(imgs), 6)
                self.assertEqual(labels, list(range(6)))
                for arr in imgs:
                    self.assertEqual(arr.shape, (224, 224))
                    self.assertEqual(arr.dtype, np.uint8)
            self.assertTrue(np.array_equal(glare_arrays[0.0][0][0], base_grays[0]))
            self.assertGreater(
                float(glare_arrays[0.50][0][0].mean()),
                float(glare_arrays[0.0][0][0].mean()),
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
