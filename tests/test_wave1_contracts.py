"""Wave 1 integration and contract verification tests."""

from __future__ import annotations

import copy
import inspect
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from thop import profile as thop_profile

from src import CLASS_NAMES as TOP_CLASS_NAMES
from src import CLASS_TO_IDX as TOP_CLASS_TO_IDX
from src import IDX_TO_CLASS as TOP_IDX_TO_CLASS
from src.datasets import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    apply_input_mode,
    build_dataloaders,
    rotate_and_flip_reflect,
)
from src.engine.stress_generator import generate_stress_sets
from src.engine.trainer import run_experiment
from src.evaluation.gradcam import GradCAM, overlay_cam_on_gray, plot_gradcam_grid
from src.evaluation.metrics import benchmark_latency, evaluate_checkpoint, load_model_from_checkpoint
from src.models.factory import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# Option A locked thresholds from coordinator decision #15.
MAX_PARAMS_DEFAULT_M = 2.65
MAX_PARAMS_ABLATION_M = 2.80
MAX_FLOPS_G = 0.36
MAX_CKPT_SIZE_MB = 12.0

TABLE3_AND_BENCHMARK_CONFIGS: list[tuple[str, str, dict, float]] = [
    ("MobileNetV2 (Baseline)", "mobilenetv2", {}, MAX_PARAMS_DEFAULT_M),
    ("CBAM-MobileNetV2", "cbam_mobilenetv2", {}, MAX_PARAMS_DEFAULT_M),
    (
        "Table3-2: CA-MS (+MS-DW only)",
        "ca_ms_mobilenetv2",
        {"ca_stages": (4, 5, 6), "use_multiscale": True, "use_ca": False},
        MAX_PARAMS_DEFAULT_M,
    ),
    (
        "Table3-3: CA-MS (+CA only)",
        "ca_ms_mobilenetv2",
        {"ca_stages": (4, 5, 6), "use_multiscale": False, "use_ca": True},
        MAX_PARAMS_DEFAULT_M,
    ),
    (
        "Table3-4: CA-MS (Stage 7)",
        "ca_ms_mobilenetv2",
        {"ca_stages": (7,), "use_multiscale": True, "use_ca": True},
        MAX_PARAMS_DEFAULT_M,
    ),
    (
        "Table3-5: CA-MS (Stage 2-7)",
        "ca_ms_mobilenetv2",
        {"ca_stages": (2, 3, 4, 5, 6, 7), "use_multiscale": True, "use_ca": True},
        MAX_PARAMS_ABLATION_M,
    ),
    (
        "Table3-6: CA-MS (Proposed Stage 4-6)",
        "ca_ms_mobilenetv2",
        {"ca_stages": (4, 5, 6), "use_multiscale": True, "use_ca": True},
        MAX_PARAMS_DEFAULT_M,
    ),
]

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


def _profile_cpu(model: nn.Module) -> tuple[float, float]:
    """Compute Params (M) and MACs/FLOPs (G) on an isolated CPU deepcopy."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        macs, params = thop_profile(model_cpu, inputs=(dummy,), verbose=False)
    return float(params) / 1e6, float(macs) / 1e9


class TestWave1Contracts(unittest.TestCase):
    """Verification suite for Wave 1 modules and Technical Design contracts."""

    def test_cuda_rtx3050_available(self) -> None:
        """Verify CUDA PyTorch is operational on the local RTX 3050 GPU."""
        self.assertTrue(torch.cuda.is_available())
        device_name = torch.cuda.get_device_name(0)
        self.assertIn("3050", device_name)
        probe = torch.randn((4, 4), device="cuda")
        self.assertEqual(probe.device.type, "cuda")

    def test_class_mapping_constants(self) -> None:
        """Verify canonical 6-class mappings exported identically across modules."""
        self.assertEqual(CLASS_NAMES, EXPECTED_CLASSES)
        self.assertEqual(TOP_CLASS_NAMES, EXPECTED_CLASSES)
        expected_to_idx = {name: idx for idx, name in enumerate(EXPECTED_CLASSES)}
        expected_to_cls = {idx: name for idx, name in enumerate(EXPECTED_CLASSES)}
        self.assertEqual(CLASS_TO_IDX, expected_to_idx)
        self.assertEqual(TOP_CLASS_TO_IDX, expected_to_idx)
        self.assertEqual(IDX_TO_CLASS, expected_to_cls)
        self.assertEqual(TOP_IDX_TO_CLASS, expected_to_cls)

    def test_metrics_steady_state_warmup_defaults(self) -> None:
        """Verify benchmark_latency uses steady-state GPU warmup/runs defaults."""
        sig = inspect.signature(benchmark_latency)
        self.assertEqual(sig.parameters["gpu_warmup"].default, 100)
        self.assertEqual(sig.parameters["gpu_runs"].default, 300)

    def test_build_model_shapes_and_budget(self) -> None:
        """Verify forward/feature shapes, conv_head attribute, and Params/FLOPs budget."""
        x = torch.randn(2, 3, 224, 224)
        for label, model_name, kwargs, max_params_m in TABLE3_AND_BENCHMARK_CONFIGS:
            with self.subTest(config=label, model_name=model_name, **kwargs):
                model = build_model(model_name, num_classes=6, **kwargs)
                self.assertIsInstance(model, nn.Module)
                self.assertTrue(hasattr(model, "conv_head"))

                model.eval()
                with torch.no_grad():
                    logits = model(x)
                    feats = model.extract_features(x)

                self.assertEqual(tuple(logits.shape), (2, 6))
                self.assertEqual(tuple(feats.shape), (2, 1280))
                self.assertTrue(bool(torch.isfinite(logits).all()))
                self.assertTrue(bool(torch.isfinite(feats).all()))

                params_m, flops_g = _profile_cpu(model)
                self.assertLess(
                    params_m,
                    max_params_m,
                    f"{label} Params={params_m:.4f}M exceeded {max_params_m}M",
                )
                self.assertLess(
                    flops_g,
                    MAX_FLOPS_G,
                    f"{label} FLOPs={flops_g:.4f}G exceeded {MAX_FLOPS_G}G",
                )

    def test_build_model_rejects_unknown_name(self) -> None:
        """Verify factory raises ValueError on invalid architecture names."""
        with self.assertRaises(ValueError):
            build_model("unknown_resnet_backbone")

    def test_transforms_reflect_rotation_and_input_modes(self) -> None:
        """Verify BORDER_REFLECT_101 preserves corners and apply_input_mode outputs (224, 224, 3) uint8."""
        yy, xx = np.mgrid[0:224, 0:224]
        textured = (60 + ((xx * 3 + yy * 5) % 150)).astype(np.uint8)
        self.assertGreaterEqual(int(textured.min()), 60)

        for angle in (-30.0, -15.0, 15.0, 30.0, 90.0, 180.0, 270.0):
            rotated = rotate_and_flip_reflect(textured, angle=angle, flip_h=True, flip_v=True)
            self.assertEqual(rotated.shape, (224, 224))
            self.assertEqual(rotated.dtype, np.uint8)
            corners = [
                rotated[:16, :16],
                rotated[:16, -16:],
                rotated[-16:, :16],
                rotated[-16:, -16:],
            ]
            for corner in corners:
                self.assertGreater(
                    int(corner.min()),
                    0,
                    f"Detected zero-padded corner pixels at angle={angle}",
                )

        for mode in ("fusion_3ch", "gray_3ch", "clahe_3ch"):
            out = apply_input_mode(textured, input_mode=mode)
            self.assertEqual(out.shape, (224, 224, 3))
            self.assertEqual(out.dtype, np.uint8)

        fusion = apply_input_mode(textured, input_mode="fusion_3ch")
        self.assertTrue(np.array_equal(fusion[:, :, 0], textured))
        self.assertFalse(np.array_equal(fusion[:, :, 0], fusion[:, :, 2]))

        gray_3ch = apply_input_mode(textured, input_mode="gray_3ch")
        self.assertTrue(np.array_equal(gray_3ch[:, :, 0], gray_3ch[:, :, 1]))
        self.assertTrue(np.array_equal(gray_3ch[:, :, 0], gray_3ch[:, :, 2]))

    def test_end_to_end_pipeline_checkpoint_eval_and_gradcam(self) -> None:
        """Run 2-epoch dummy-dataset training, checkpoint validation, evaluation, and Grad-CAM."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="wave1_e2e_"))
        try:
            img_dir = tmp_dir / "images"
            manifest_dir = tmp_dir / "manifests"
            save_dir = tmp_dir / "checkpoints"
            img_dir.mkdir(parents=True, exist_ok=True)
            manifest_dir.mkdir(parents=True, exist_ok=True)

            rng = np.random.default_rng(42)
            rows: list[dict[str, object]] = []
            img_idx = 0
            # 24 tiny random images: 2 train + 1 val + 1 test_neu_clean per class.
            for split_name, count_per_class in (("train", 2), ("val", 1), ("test_neu_clean", 1)):
                for cls_name in EXPECTED_CLASSES:
                    for _ in range(count_per_class):
                        arr = rng.integers(30, 225, size=(64, 64), dtype=np.uint8)
                        img_path = img_dir / f"sample_{img_idx:03d}_{cls_name}.png"
                        self.assertTrue(cv2.imwrite(str(img_path), arr))
                        rows.append(
                            {
                                "split": split_name,
                                "filepath": img_path.as_posix(),
                                "label": cls_name,
                                "origin_id": f"orig_{img_idx:03d}",
                                "source": "neu_det",
                            }
                        )
                        img_idx += 1

            self.assertEqual(img_idx, 24)
            full_df = pd.DataFrame(rows)
            full_df[full_df["split"] == "train"].drop(columns=["split"]).to_csv(
                manifest_dir / "train_aug.csv", index=False
            )
            full_df[full_df["split"] == "val"].drop(columns=["split"]).to_csv(
                manifest_dir / "val.csv", index=False
            )
            test_neu_csv = manifest_dir / "test_neu_clean.csv"
            full_df[full_df["split"] == "test_neu_clean"].drop(columns=["split"]).to_csv(
                test_neu_csv, index=False
            )

            stress_paths = generate_stress_sets(test_neu_csv, manifest_dir, seed=42)
            self.assertTrue(stress_paths["test_blur"].is_file())
            self.assertTrue(stress_paths["test_glare"].is_file())

            with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            cfg["manifest_dir"] = str(manifest_dir)
            cfg["epochs"] = 2
            cfg["batch_size"] = 6
            cfg["num_workers"] = 0
            cfg["warmup_epochs"] = 1

            train_result = run_experiment(
                model_name="ca_ms_mobilenetv2",
                seed=42,
                config=cfg,
                save_dir=str(save_dir),
            )
            ckpt_path = Path(train_result["checkpoint_path"])
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(Path(train_result["history_path"]).is_file())

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            expected_ckpt_keys = {
                "model_name",
                "model_kwargs",
                "input_mode",
                "norm_mean",
                "norm_std",
                "class_names",
                "seed",
                "best_epoch",
                "val_macro_f1",
                "model_state_dict",
            }
            self.assertEqual(set(ckpt.keys()), expected_ckpt_keys)
            expected_model_kwargs_keys = {
                "num_classes",
                "width_mult",
                "dropout",
                "ca_stages",
                "use_multiscale",
                "use_ca",
            }
            self.assertEqual(set(ckpt["model_kwargs"].keys()), expected_model_kwargs_keys)
            self.assertIsInstance(ckpt["model_kwargs"]["ca_stages"], list)
            self.assertEqual(ckpt["class_names"], EXPECTED_CLASSES)
            self.assertEqual(len(ckpt["norm_mean"]), 3)
            self.assertEqual(len(ckpt["norm_std"]), 3)
            self.assertGreaterEqual(int(ckpt["best_epoch"]), 1)
            self.assertLessEqual(int(ckpt["best_epoch"]), 2)

            loaders, norm_stats = build_dataloaders(
                manifest_dir=str(manifest_dir),
                batch_size=6,
                num_workers=0,
                input_mode=ckpt["input_mode"],
                use_enriched_train=True,
                use_offline_aug=True,
                seed=42,
                norm_stats={"mean": ckpt["norm_mean"], "std": ckpt["norm_std"]},
            )
            self.assertEqual(norm_stats["mean"], ckpt["norm_mean"])

            eval_out = evaluate_checkpoint(str(ckpt_path), loaders, device="cuda")
            self.assertLess(eval_out["params_m"], MAX_PARAMS_DEFAULT_M)
            self.assertLess(eval_out["flops_g"], MAX_FLOPS_G)
            self.assertGreater(eval_out["file_size_mb"], 0.0)
            self.assertLess(eval_out["file_size_mb"], MAX_CKPT_SIZE_MB)
            self.assertIsNotNone(eval_out["gpu_latency_ms"])
            self.assertGreater(eval_out["gpu_latency_ms"], 0.0)
            self.assertGreater(eval_out["cpu_latency_ms"], 0.0)

            for split_name in ("val", "test_neu_clean", "test_blur", "test_glare"):
                self.assertIn(split_name, eval_out["splits"])
                split_res = eval_out["splits"][split_name]
                self.assertEqual(split_res["confusion_matrix"].shape, (6, 6))
                self.assertEqual(split_res["confusion_matrix_normalized"].shape, (6, 6))
                self.assertEqual(split_res["embeddings"].shape[1], 1280)
                self.assertEqual(split_res["logits"].shape[1], 6)

            loaded_model, _ = load_model_from_checkpoint(ckpt_path, device="cuda")
            sample_tensor, sample_label = next(iter(loaders["test_neu_clean"]))
            single_tensor = sample_tensor[0]
            with GradCAM(loaded_model) as cam_extractor:
                cam_map, pred_idx, probs = cam_extractor.generate(
                    single_tensor, target_class=int(sample_label[0])
                )
                self.assertEqual(cam_map.shape, (224, 224))
                self.assertEqual(cam_map.dtype, np.float32)
                self.assertGreaterEqual(float(cam_map.min()), 0.0)
                self.assertLessEqual(float(cam_map.max()), 1.0)
                self.assertEqual(probs.shape, (6,))
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
                self.assertGreaterEqual(pred_idx, 0)
                self.assertLess(pred_idx, 6)

            self.assertEqual(len(loaded_model.conv_head._forward_hooks), 0)
            self.assertEqual(len(loaded_model.conv_head._backward_hooks), 0)

            gray_sample = np.full((224, 224), 128, dtype=np.uint8)
            overlay = overlay_cam_on_gray(gray_sample, cam_map)
            self.assertEqual(overlay.shape, (224, 224, 3))
            self.assertEqual(overlay.dtype, np.uint8)

            grid_out = plot_gradcam_grid(
                samples=[
                    {
                        "gray": gray_sample,
                        "tensor": single_tensor,
                        "label_idx": int(sample_label[0]),
                        "label_name": EXPECTED_CLASSES[int(sample_label[0])],
                    }
                ],
                models={"ca_ms_mobilenetv2": loaded_model},
                save_path=tmp_dir / "gradcam_smoke.png",
                device="cuda",
            )
            self.assertTrue(grid_out.is_file())
            self.assertGreater(grid_out.stat().st_size, 0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_zero_decorative_emojis_in_code_and_configs(self) -> None:
        """Ensure src/, configs/, and tests/ contain zero decorative emojis."""
        violations: list[str] = []
        for folder_name in ("src", "configs", "tests"):
            folder = PROJECT_ROOT / folder_name
            if not folder.exists():
                continue
            for file_path in folder.rglob("*"):
                if not file_path.is_file() or "__pycache__" in file_path.parts:
                    continue
                if file_path.suffix.lower() not in (".py", ".yaml", ".yml", ".json", ".md", ".txt"):
                    continue
                text = file_path.read_text(encoding="utf-8", errors="replace")
                matches = EMOJI_PATTERN.findall(text)
                if matches:
                    violations.append(f"{file_path.relative_to(PROJECT_ROOT)}: {matches}")
        self.assertEqual(violations, [], f"Decorative emojis detected: {violations}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
