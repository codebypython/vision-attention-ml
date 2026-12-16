"""Contract verification suite for CA-MS-MobileNetV2 v2 (BlurPool, RepMSDW, FastCA, AMP scheduler)."""

from __future__ import annotations

import copy
import io
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import nbformat
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from thop import profile as thop_profile

from src.datasets import CLASS_NAMES
from src.engine.trainer import run_experiment
from src.evaluation.gradcam import GradCAM, extract_ca_directional_profiles
from src.evaluation.metrics import load_model_from_checkpoint
from src.models.blur_pool import BlurPool2d
from src.models.ca_ms_mobilenet_v2_v2 import V2_SCREENING_CANDIDATES
from src.models.factory import build_model
from src.models.rep_ms_dw import RepMSDW

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_V2_PARAMS_M = 3.95
MAX_V2_MACS_G = 0.55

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
    """Compute Params (M) and MACs (G) on an isolated CPU deepcopy."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        macs, params = thop_profile(model_cpu, inputs=(dummy,), verbose=False)
    return float(params) / 1e6, float(macs) / 1e9


def _write_synthetic_v2_dataset(base_dir: Path) -> Path:
    """Create tiny synthetic grayscale images and train_aug/val CSV manifests."""
    img_dir = base_dir / "images"
    manifest_dir = base_dir / "manifests"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    idx = 0
    for split_name, count in (("train", 2), ("val", 1)):
        for cls_name in CLASS_NAMES:
            for _ in range(count):
                arr = rng.integers(30, 225, size=(64, 64), dtype=np.uint8)
                img_path = img_dir / f"v2_synth_{idx:03d}_{cls_name}.png"
                if not cv2.imwrite(str(img_path), arr):
                    raise RuntimeError(f"Failed to write synthetic image: {img_path}")
                rows.append(
                    {
                        "split": split_name,
                        "filepath": img_path.as_posix(),
                        "label": cls_name,
                        "origin_id": f"v2_orig_{idx:03d}",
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


class TestCAMSV2Contracts(unittest.TestCase):
    """Contract, budget, re-parameterization, AMP, XAI, and trainer smoke tests for v2."""

    def test_blurpool_zero_params_and_odd_shapes(self) -> None:
        """BlurPool2d has 0 learnable parameters and handles odd spatial dimensions cleanly."""
        pool = BlurPool2d(channels=16, stride=2)
        learnable_params = sum(p.numel() for p in pool.parameters() if p.requires_grad)
        self.assertEqual(learnable_params, 0)

        x_odd = torch.randn(2, 16, 15, 15)
        y_odd = pool(x_odd)
        self.assertEqual(tuple(y_odd.shape), (2, 16, 8, 8))
        self.assertTrue(bool(torch.isfinite(y_odd).all()))

        x_tiny = torch.randn(1, 16, 1, 1)
        y_tiny = pool(x_tiny)
        self.assertEqual(tuple(y_tiny.shape), (1, 16, 1, 1))

    def test_candidates_and_ablation_shapes_and_budget(self) -> None:
        """All V2-A..D candidates & ablations match (2,6)/(2,1280) and stay within <=3.95M/<=0.55G."""
        x = torch.randn(2, 3, 224, 224)
        for name, kw in V2_SCREENING_CANDIDATES.items():
            with self.subTest(candidate=name):
                model = build_model("ca_ms_mobilenetv2_v2", num_classes=6, **kw)
                self.assertTrue(hasattr(model, "conv_head"))
                model.eval()
                with torch.no_grad():
                    logits = model(x)
                    feats = model.extract_features(x)
                self.assertEqual(tuple(logits.shape), (2, 6))
                self.assertEqual(tuple(feats.shape), (2, 1280))
                self.assertTrue(bool(torch.isfinite(logits).all()))

                p_tr, m_tr = _profile_cpu(model)
                self.assertLessEqual(p_tr, MAX_V2_PARAMS_M, f"{name} train params {p_tr:.4f}M > {MAX_V2_PARAMS_M}")
                self.assertLessEqual(m_tr, MAX_V2_MACS_G, f"{name} train MACs {m_tr:.4f}G > {MAX_V2_MACS_G}")

                deployed = copy.deepcopy(model).eval().switch_to_deploy()
                p_dp, m_dp = _profile_cpu(deployed)
                self.assertLessEqual(p_dp, MAX_V2_PARAMS_M, f"{name} deploy params {p_dp:.4f}M > {MAX_V2_PARAMS_M}")
                self.assertLessEqual(m_dp, MAX_V2_MACS_G, f"{name} deploy MACs {m_dp:.4f}G > {MAX_V2_MACS_G}")

        ablation_flags = (
            {"use_blurpool": False, "use_rep_ms": True, "use_ca": True},
            {"use_blurpool": True, "use_rep_ms": False, "use_ca": True},
            {"use_blurpool": True, "use_rep_ms": True, "use_ca": False},
        )
        for flags in ablation_flags:
            with self.subTest(ablation=flags):
                m = build_model("ca_ms_mobilenetv2_v2", num_classes=6, **flags)
                m.eval()
                with torch.no_grad():
                    self.assertEqual(tuple(m(x).shape), (2, 6))
                    self.assertEqual(tuple(m.extract_features(x).shape), (2, 1280))

    def test_repmsdw_and_full_model_deploy_equivalence(self) -> None:
        """Verify mathematical equivalence (max_abs_diff < 1e-5) with non-trivial BN running stats."""
        torch.manual_seed(7)
        for stride in (1, 2):
            block = RepMSDW(channels=24, stride=stride)
            block.train()
            for _ in range(3):
                _ = block(torch.randn(4, 24, 28, 28) * 2.5 + 1.2)
            block.eval()

            x = torch.randn(2, 24, 28, 28)
            with torch.no_grad():
                y_train = block(x)
                block.switch_to_deploy()
                # Call twice to ensure idempotency.
                block.switch_to_deploy()
                y_deploy = block(x)
            diff = float((y_train - y_deploy).abs().max().item())
            self.assertLess(diff, 1e-5, f"RepMSDW stride={stride} diff={diff}")

        x_img = torch.randn(2, 3, 224, 224)
        for name, kw in V2_SCREENING_CANDIDATES.items():
            with self.subTest(candidate=name):
                model = build_model("ca_ms_mobilenetv2_v2", num_classes=6, **kw)
                model.train()
                for _ in range(3):
                    _ = model(torch.randn(4, 3, 224, 224) * 1.8 - 0.4)
                model.eval()

                with torch.no_grad():
                    out_before = model(x_img)
                    feat_before = model.extract_features(x_img)
                    model.switch_to_deploy()
                    out_after = model(x_img)
                    feat_after = model.extract_features(x_img)

                out_diff = float((out_before - out_after).abs().max().item())
                feat_diff = float((feat_before - feat_after).abs().max().item())
                self.assertLess(out_diff, 1e-5, f"{name} logits diff={out_diff}")
                self.assertLess(feat_diff, 1e-5, f"{name} feats diff={feat_diff}")

    def test_amp_fp16_forward_backward_safety(self) -> None:
        """Verify forward + backward under AMP autocast produces finite logits, loss, and grads."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        model = build_model("ca_ms_mobilenetv2_v2", **V2_SCREENING_CANDIDATES["V2-B"]).to(device)
        model.train()

        x = torch.randn(2, 3, 224, 224, device=device)
        y = torch.tensor([0, 3], dtype=torch.long, device=device)
        criterion = nn.CrossEntropyLoss()

        with torch.amp.autocast(device.type, dtype=amp_dtype):
            logits = model(x)
            loss = criterion(logits, y)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        self.assertTrue(bool(torch.isfinite(loss).all()))

        loss.backward()
        for p_name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(
                    bool(torch.isfinite(param.grad).all()),
                    f"Non-finite gradient in {p_name}",
                )

    def test_gradcam_and_ca_profiles_zero_leaked_hooks(self) -> None:
        """Verify Grad-CAM and Stage-5 CA directional profiles work cleanly on V2-A..D."""
        single = torch.randn(1, 3, 224, 224)
        for name, kw in V2_SCREENING_CANDIDATES.items():
            with self.subTest(candidate=name):
                model = build_model("ca_ms_mobilenetv2_v2", **kw).eval()
                with GradCAM(model) as cam_extractor:
                    cam_map, pred_idx, probs = cam_extractor.generate(single, target_class=2)
                self.assertEqual(cam_map.shape, (224, 224))
                self.assertGreaterEqual(float(cam_map.min()), 0.0)
                self.assertLessEqual(float(cam_map.max()), 1.0)
                self.assertEqual(probs.shape, (6,))
                self.assertGreaterEqual(pred_idx, 0)
                self.assertEqual(len(model.conv_head._forward_hooks), 0)
                self.assertEqual(len(model.conv_head._backward_hooks), 0)

                prof = extract_ca_directional_profiles(model, single, stage_idx=5)
                self.assertEqual(prof["y_profile"].shape, (224,))
                self.assertEqual(prof["x_profile"].shape, (224,))
                self.assertGreaterEqual(float(prof["y_profile"].min()), 0.0)
                self.assertLessEqual(float(prof["y_profile"].max()), 1.0)
                self.assertGreaterEqual(float(prof["x_profile"].min()), 0.0)
                self.assertLessEqual(float(prof["x_profile"].max()), 1.0)

    def test_run_experiment_smoke_scheduler_and_checkpoint_reload(self) -> None:
        """Smoke test 2-epoch training, AMP scheduler LR progression, weights_only=True, and reload."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="ca_ms_v2_smoke_"))
        try:
            manifest_dir = _write_synthetic_v2_dataset(tmp_dir / "data")
            save_dir = tmp_dir / "checkpoints"
            cfg = {
                "manifest_dir": str(manifest_dir),
                "epochs": 2,
                "batch_size": 4,
                "num_workers": 0,
                "learning_rate": 0.001,
                "weight_decay": 0.0005,
                "warmup_epochs": 5,
                "eta_min": 0.00001,
                "label_smoothing": 0.05,
                "early_stopping_patience": 0,
                "grad_clip_norm": 2.0,
                "input_mode": "fusion_3ch",
                "use_enriched_train": True,
                "use_offline_aug": True,
                **V2_SCREENING_CANDIDATES["V2-B"],
            }
            out = run_experiment(
                model_name="ca_ms_mobilenetv2_v2",
                seed=42,
                config=cfg,
                save_dir=str(save_dir),
            )
            lrs = out["history"]["lrs"]
            self.assertEqual(len(lrs), 2)
            self.assertAlmostEqual(float(lrs[0]), 0.0002, places=7)
            self.assertAlmostEqual(float(lrs[1]), 0.0004, places=7)

            ckpt_path = Path(out["checkpoint_path"])
            self.assertTrue(ckpt_path.is_file())
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(raw_ckpt["model_name"], "ca_ms_mobilenetv2_v2")

            reloaded, _ = load_model_from_checkpoint(ckpt_path, device="cpu")
            orig = build_model("ca_ms_mobilenetv2_v2", **raw_ckpt["model_kwargs"]).eval()
            orig.load_state_dict(raw_ckpt["model_state_dict"], strict=True)

            probe = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                diff = float((reloaded(probe) - orig(probe)).abs().max().item())
            self.assertLess(diff, 1e-5)

            # Verify log_every=1 prints per-epoch progress lines.
            buf = io.StringIO()
            with redirect_stdout(buf):
                run_experiment(
                    model_name="ca_ms_mobilenetv2_v2",
                    seed=42,
                    config={**cfg, "log_every": 1, "checkpoint_tag": "logcheck"},
                    save_dir=str(save_dir),
                )
            log_text = buf.getvalue()
            self.assertIn("[ep 01/02]", log_text)
            self.assertIn("[ep 02/02]", log_text)

            # Verify deploy=True single-branch checkpoint export and reload roundtrip.
            import copy

            deploy_model = copy.deepcopy(reloaded).eval().switch_to_deploy()
            self.assertTrue(deploy_model.deploy)
            deploy_ckpt_path = save_dir / "v2_deploy_roundtrip.pth"
            torch.save(
                {
                    "model_name": raw_ckpt["model_name"],
                    "model_kwargs": {**raw_ckpt["model_kwargs"], "deploy": True},
                    "deploy": True,
                    "norm_mean": raw_ckpt["norm_mean"],
                    "norm_std": raw_ckpt["norm_std"],
                    "model_state_dict": deploy_model.state_dict(),
                },
                deploy_ckpt_path,
            )
            reloaded_deploy, reloaded_deploy_ckpt = load_model_from_checkpoint(deploy_ckpt_path, device="cpu")
            self.assertTrue(bool(reloaded_deploy_ckpt.get("deploy", False)))
            self.assertTrue(getattr(reloaded_deploy, "deploy", False))
            with torch.no_grad():
                deploy_diff = float((reloaded_deploy(probe) - orig(probe)).abs().max().item())
            self.assertLess(deploy_diff, 1e-5)
            deploy_params = sum(p.numel() for p in reloaded_deploy.parameters())
            train_params = sum(p.numel() for p in orig.parameters())
            self.assertLess(deploy_params, train_params)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_kaggle_v2_notebook_structure_isolation_and_hygiene(self) -> None:
        """Validate 03_Kaggle_CAMS_V2_Experiment.ipynb nbformat, /tmp isolation, num_workers=0, and hygiene."""
        nb_path = PROJECT_ROOT / "notebooks" / "03_Kaggle_CAMS_V2_Experiment.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        full_text = "\n".join(cell.source for cell in nb.cells)
        self.assertEqual(EMOJI_PATTERN.findall(full_text), [], "Emoji found in notebook")
        self.assertNotIn(chr(36), full_text, "Dollar sign found in notebook")
        raw_tex = re.findall(
            r"\\(frac|sigma|rho|beta|alpha|le|ge|times|pm|cdot|begin|end|textbf|textit)\b",
            full_text,
        )
        self.assertEqual(raw_tex, [], f"Raw LaTeX tokens found in notebook: {raw_tex}")
        self.assertIn("/tmp/vision-attention-ml", full_text)
        self.assertIn("STEEL_CACHE_DIR", full_text)
        self.assertIn('"num_workers": 0', full_text)
        self.assertIn("generate_stress_sets", full_text)
        self.assertIn("data/stress_test", full_text)
        self.assertIn("normalized_crlf", full_text)
        self.assertIn("_AUG_SPEC_MAP", full_text)
        self.assertIn("rotate_and_flip_reflect", full_text)
        self.assertIn("resolve_manifest_filepath", full_text)
        self.assertNotIn("roi_extractor", full_text)

    def test_v2_files_hygiene_zero_emojis_and_dollars(self) -> None:
        """Ensure new v2 source and test files contain zero decorative emojis or dollar signs."""
        targets = (
            PROJECT_ROOT / "src" / "models" / "blur_pool.py",
            PROJECT_ROOT / "src" / "models" / "rep_ms_dw.py",
            PROJECT_ROOT / "src" / "models" / "ca_ms_mobilenet_v2_v2.py",
            PROJECT_ROOT / "tests" / "test_ca_ms_v2_contracts.py",
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(EMOJI_PATTERN.findall(text), [], f"Emoji found in {path}")
            self.assertNotIn(chr(36), text, f"Dollar sign found in {path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
