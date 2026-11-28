"""Wave 2 Gate 1 (15-epoch NEU training) and Gate 2 (manifest/lock/zero-leakage) tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.datasets import CLASS_NAMES, build_dataloaders
from src.engine.trainer import run_experiment
from src.evaluation.metrics import evaluate_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_ROOT / "data" / "processed" / "manifests"
STRESS_DIR = PROJECT_ROOT / "data" / "stress_test"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
LOCK_PATH = MANIFEST_DIR / "MANIFEST_LOCK.json"


def _sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestWave2Gate(unittest.TestCase):
    """Independent verification tests for Wave 2 Gate 2 (data lock) and Gate 1 (15-epoch GPU)."""

    def test_gate2_manifests_zero_leakage_and_lock(self) -> None:
        """Verify MANIFEST_LOCK SHA256 hashes, split counts, zero origin_id leakage, and loaders."""
        self.assertTrue(LOCK_PATH.is_file(), f"Missing manifest lock: {LOCK_PATH}")
        lock_data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

        # 1. Verify SHA256 hashes and row counts for every locked CSV.
        locked_files = lock_data["files"]
        self.assertEqual(len(locked_files), 11)
        for rel_path, meta in locked_files.items():
            csv_path = PROJECT_ROOT / rel_path
            self.assertTrue(csv_path.is_file(), f"Missing locked CSV: {csv_path}")
            self.assertEqual(_sha256_file(csv_path), meta["sha256"], f"SHA256 mismatch: {rel_path}")
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), int(meta["rows"]), f"Row mismatch: {rel_path}")

        # 2. Verify NEU-DET ROI directory has 1,800 images (300 per class).
        neu_root = PROJECT_ROOT / "data" / "processed" / "roi_224" / "neu_det"
        self.assertEqual(len(list(neu_root.rglob("*.png"))), 1800)
        for cls_name in CLASS_NAMES:
            self.assertEqual(len(list((neu_root / cls_name).glob("*.png"))), 300)

        # 3. Verify exact split counts and zero origin_id intersection across train* vs val/tests.
        expected_counts = {
            "test_neu_clean": 360,
            "test_enriched": 210,
            "val": 342,
            "train_raw": 1938,
            "train_neu_raw": 1224,
            "train_aug": 6600,
            "train_neu_aug": 4500,
        }
        frames: dict[str, pd.DataFrame] = {}
        for split_name, expected_rows in expected_counts.items():
            df = pd.read_csv(MANIFEST_DIR / f"{split_name}.csv")
            self.assertEqual(len(df), expected_rows, f"Unexpected count in {split_name}.csv")
            frames[split_name] = df

        test_neu_df = frames["test_neu_clean"]
        for cls_idx in range(len(CLASS_NAMES)):
            self.assertEqual(int((test_neu_df["label"] == cls_idx).sum()), 60)

        train_splits = ("train_raw", "train_neu_raw", "train_aug", "train_neu_aug")
        eval_splits = ("val", "test_neu_clean", "test_enriched")
        for tr_name in train_splits:
            tr_ids = set(frames[tr_name]["origin_id"].astype(str))
            for ev_name in eval_splits:
                ev_ids = set(frames[ev_name]["origin_id"].astype(str))
                self.assertEqual(
                    tr_ids.intersection(ev_ids),
                    set(),
                    f"Data leakage between {tr_name} and {ev_name}",
                )

        # Verify eval splits are pairwise disjoint too.
        eval_id_sets = [set(frames[name]["origin_id"].astype(str)) for name in eval_splits]
        for i in range(len(eval_splits)):
            for j in range(i + 1, len(eval_splits)):
                self.assertEqual(eval_id_sets[i].intersection(eval_id_sets[j]), set())

        # Verify stress manifests exist and stay scoped to test_neu_clean origin_ids.
        test_neu_ids = set(test_neu_df["origin_id"].astype(str))
        for stress_name, expected_rows in (
            ("test_blur_7px.csv", 360),
            ("test_blur_11px.csv", 360),
            ("test_blur.csv", 720),
            ("test_glare.csv", 360),
        ):
            sdf = pd.read_csv(STRESS_DIR / stress_name)
            self.assertEqual(len(sdf), expected_rows)
            self.assertTrue(set(sdf["origin_id"].astype(str)).issubset(test_neu_ids))

        # 4. Verify report figures exist and are non-empty.
        for fig_name in ("fig03_dataset_distribution_enrichment.png", "fig02_preprocessing_fusion_grid.png"):
            fig_path = FIGURES_DIR / fig_name
            self.assertTrue(fig_path.is_file())
            self.assertGreater(fig_path.stat().st_size, 0)

        # 5. Verify build_dataloaders returns all 6 expected loaders for fusion_3ch.
        loaders, norm_stats = build_dataloaders(
            manifest_dir=str(MANIFEST_DIR),
            batch_size=32,
            num_workers=0,
            input_mode="fusion_3ch",
            use_enriched_train=True,
            use_offline_aug=True,
            seed=42,
        )
        self.assertEqual(
            set(loaders.keys()),
            {"train", "val", "test_neu_clean", "test_enriched", "test_blur", "test_glare"},
        )
        self.assertEqual(len(norm_stats["mean"]), 3)
        self.assertEqual(len(norm_stats["std"]), 3)
        sample_x, sample_y = next(iter(loaders["val"]))
        self.assertEqual(tuple(sample_x.shape[1:]), (3, 224, 224))
        self.assertEqual(sample_x.shape[0], sample_y.shape[0])

    def test_gate1_neu_15ep_gpu_training_and_eval(self) -> None:
        """Run 15-epoch NEU-only MobileNetV2 Gate 1 test on GPU and verify evaluate_checkpoint."""
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required for Gate 1 test.")

        with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)

        cfg.update(
            {
                "manifest_dir": str(MANIFEST_DIR),
                "epochs": 15,
                "use_enriched_train": False,
                "use_offline_aug": False,
                "input_mode": "gray_3ch",
                "checkpoint_tag": "gate1_neu15ep",
            }
        )

        save_dir = PROJECT_ROOT / "tmp_gate1"
        shutil.rmtree(save_dir, ignore_errors=True)
        try:
            train_res = run_experiment(
                "mobilenetv2",
                seed=42,
                config=cfg,
                save_dir=str(save_dir),
            )
            history = train_res["history"]
            train_losses = history["train_loss"]
            val_losses = history["val_loss"]
            val_f1s = history["val_f1"]

            self.assertEqual(len(train_losses), 15)
            self.assertEqual(len(val_losses), 15)
            self.assertEqual(len(val_f1s), 15)
            for loss_val in train_losses + val_losses:
                self.assertTrue(pd.notna(loss_val) and float(loss_val) > 0.0)

            # Verify loss drops smoothly across 15 epochs and Val Macro-F1 exceeds 45%.
            self.assertLess(train_losses[-1], train_losses[0] * 0.75)
            self.assertGreater(float(train_res["val_macro_f1"]), 0.45)

            ckpt_path = Path(train_res["checkpoint_path"])
            self.assertTrue(ckpt_path.is_file())
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

            loaders, _ = build_dataloaders(
                manifest_dir=str(MANIFEST_DIR),
                batch_size=int(cfg["batch_size"]),
                num_workers=0,
                input_mode=ckpt["input_mode"],
                use_enriched_train=False,
                use_offline_aug=False,
                seed=42,
                norm_stats={"mean": ckpt["norm_mean"], "std": ckpt["norm_std"]},
            )
            eval_out = evaluate_checkpoint(str(ckpt_path), loaders, device="cuda")

            val_eval = eval_out["splits"]["val"]
            test_neu_eval = eval_out["splits"]["test_neu_clean"]
            self.assertAlmostEqual(
                val_eval["macro_f1"],
                float(train_res["val_macro_f1"]) * 100.0,
                places=3,
            )
            self.assertGreater(val_eval["macro_f1"], 45.0)
            self.assertGreater(test_neu_eval["macro_f1"], 45.0)

            print(
                "[Gate1] 15-epoch MobileNetV2 (NEU raw, gray_3ch, seed=42): "
                f"train_loss {train_losses[0]:.4f} -> {train_losses[-1]:.4f}, "
                f"val_loss {val_losses[0]:.4f} -> {val_losses[-1]:.4f}, "
                f"best_epoch={train_res['best_epoch']}, "
                f"best_val_acc={train_res['best_val_acc'] * 100.0:.2f}%, "
                f"best_val_macro_f1={val_eval['macro_f1']:.2f}%, "
                f"test_neu_clean_acc={test_neu_eval['accuracy']:.2f}%, "
                f"test_neu_clean_macro_f1={test_neu_eval['macro_f1']:.2f}%, "
                f"params={eval_out['params_m']:.4f}M, "
                f"flops={eval_out['flops_g']:.4f}G, "
                f"gpu_ms={eval_out['gpu_latency_ms']:.3f}"
            )
        finally:
            shutil.rmtree(save_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
