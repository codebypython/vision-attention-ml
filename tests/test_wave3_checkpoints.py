"""Wave 3 verification tests for all 16 official checkpoints, histories, Fig 3, and seed-42 eval."""

from __future__ import annotations

import json
import math
import re
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.datasets import CLASS_NAMES
from src.datasets.steel_dataset import SteelDefectDataset
from src.evaluation.metrics import evaluate_checkpoint, load_model_from_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
MANIFEST_DIR = PROJECT_ROOT / "data" / "processed" / "manifests"
STRESS_DIR = PROJECT_ROOT / "data" / "stress_test"
FIG3_PATH = PROJECT_ROOT / "reports" / "figures" / "fig3_ca_ms_architecture.png"

REQUIRED_CKPT_KEYS: frozenset[str] = frozenset(
    {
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
)
REQUIRED_MODEL_KWARGS_KEYS: frozenset[str] = frozenset(
    {
        "num_classes",
        "width_mult",
        "dropout",
        "ca_stages",
        "use_multiscale",
        "use_ca",
    }
)
HISTORY_SERIES_KEYS: tuple[str, ...] = (
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "val_f1",
    "lrs",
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


@dataclass(frozen=True)
class OfficialRunSpec:
    """Contract specification for one of the 16 official Wave 3 training runs."""

    group: str
    label: str
    model_name: str
    seed: int
    checkpoint_tag: str | None
    input_mode: str
    ca_stages: tuple[int, ...]
    use_multiscale: bool
    use_ca: bool

    @property
    def stem(self) -> str:
        prefix = f"{self.checkpoint_tag}_" if self.checkpoint_tag else ""
        return f"{prefix}{self.model_name}_seed{self.seed}"

    @property
    def ckpt_path(self) -> Path:
        return CHECKPOINTS_DIR / f"{self.stem}_best.pth"

    @property
    def history_path(self) -> Path:
        return CHECKPOINTS_DIR / f"{self.stem}_history.json"


OFFICIAL_RUNS: tuple[OfficialRunSpec, ...] = (
    # Table 1 Data Ablation (3 runs; Config D is mobilenetv2 seed 42 below)
    OfficialRunSpec("table1", "t1_cfgA", "mobilenetv2", 42, "t1_cfgA", "gray_3ch", (), False, False),
    OfficialRunSpec("table1", "t1_cfgB", "mobilenetv2", 42, "t1_cfgB", "gray_3ch", (), False, False),
    OfficialRunSpec("table1", "t1_cfgC", "mobilenetv2", 42, "t1_cfgC", "gray_3ch", (), False, False),
    # Main 3-model x 3-seed runs (9 runs)
    OfficialRunSpec("main", "m1_s42", "mobilenetv2", 42, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m1_s123", "mobilenetv2", 123, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m1_s2026", "mobilenetv2", 2026, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m2_s42", "cbam_mobilenetv2", 42, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m2_s123", "cbam_mobilenetv2", 123, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m2_s2026", "cbam_mobilenetv2", 2026, None, "fusion_3ch", (), False, False),
    OfficialRunSpec("main", "m3_s42", "ca_ms_mobilenetv2", 42, None, "fusion_3ch", (4, 5, 6), True, True),
    OfficialRunSpec("main", "m3_s123", "ca_ms_mobilenetv2", 123, None, "fusion_3ch", (4, 5, 6), True, True),
    OfficialRunSpec("main", "m3_s2026", "ca_ms_mobilenetv2", 2026, None, "fusion_3ch", (4, 5, 6), True, True),
    # Table 3 Architectural Ablations (4 runs; Row 1 is m1_s42 and Row 6 is m3_s42)
    OfficialRunSpec("table3", "t3_ms_only", "ca_ms_mobilenetv2", 42, "t3_ms_only", "fusion_3ch", (4, 5, 6), True, False),
    OfficialRunSpec("table3", "t3_ca_only", "ca_ms_mobilenetv2", 42, "t3_ca_only", "fusion_3ch", (4, 5, 6), False, True),
    OfficialRunSpec("table3", "t3_stage7", "ca_ms_mobilenetv2", 42, "t3_stage7", "fusion_3ch", (7,), True, True),
    OfficialRunSpec("table3", "t3_stage2to7", "ca_ms_mobilenetv2", 42, "t3_stage2to7", "fusion_3ch", (2, 3, 4, 5, 6, 7), True, True),
)


def _build_eval_datasets(input_mode: str) -> dict[str, SteelDefectDataset]:
    """Load evaluation split datasets once per input_mode for fast multi-checkpoint evaluation."""
    split_csvs = {
        "val": MANIFEST_DIR / "val.csv",
        "test_neu_clean": MANIFEST_DIR / "test_neu_clean.csv",
        "test_enriched": MANIFEST_DIR / "test_enriched.csv",
        "test_blur": STRESS_DIR / "test_blur.csv",
        "test_glare": STRESS_DIR / "test_glare.csv",
    }
    return {
        split_name: SteelDefectDataset(csv_path, input_mode=input_mode, cache_in_ram=True)
        for split_name, csv_path in split_csvs.items()
    }


def _make_eval_loaders(
    datasets: dict[str, SteelDefectDataset],
    norm_mean: list[float],
    norm_std: list[float],
    batch_size: int = 32,
) -> dict[str, DataLoader]:
    """Attach checkpoint normalization stats to cached datasets and wrap into eval DataLoaders."""
    pin_mem = torch.cuda.is_available()
    loaders: dict[str, DataLoader] = {}
    for split_name, ds in datasets.items():
        ds.set_norm_stats(norm_mean, norm_std)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_mem,
            drop_last=False,
        )
    return loaders


class TestWave3Checkpoints(unittest.TestCase):
    """Comprehensive verification of all 16 Wave 3 official checkpoints, histories, and Fig 3."""

    def test_exact_16_official_checkpoints_and_histories_exist(self) -> None:
        """Verify checkpoints/ contains exactly the 16 official .pth and 16 _history.json files."""
        self.assertTrue(CHECKPOINTS_DIR.is_dir(), f"Missing checkpoints dir: {CHECKPOINTS_DIR}")
        actual_files = {p.name for p in CHECKPOINTS_DIR.iterdir() if p.is_file()}
        expected_files: set[str] = set()
        for spec in OFFICIAL_RUNS:
            expected_files.add(spec.ckpt_path.name)
            expected_files.add(spec.history_path.name)
        self.assertEqual(len(OFFICIAL_RUNS), 16)
        self.assertEqual(actual_files, expected_files)

    def test_all_16_checkpoints_schema_weights_history_and_forward(self) -> None:
        """Verify Contract 4.3 schema, finite weights/histories, and clean batch forward pass for all 16 runs."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dummy_batch = torch.randn((4, 3, 224, 224), dtype=torch.float32, device=device)
        fusion_norm_ref: tuple[list[float], list[float]] | None = None

        for spec in OFFICIAL_RUNS:
            with self.subTest(run=spec.label, stem=spec.stem):
                self.assertTrue(spec.ckpt_path.is_file(), f"Missing checkpoint: {spec.ckpt_path}")
                self.assertTrue(spec.history_path.is_file(), f"Missing history: {spec.history_path}")
                size_mb = spec.ckpt_path.stat().st_size / (1024.0 * 1024.0)
                self.assertGreater(size_mb, 1.0)
                self.assertLess(size_mb, 12.0)

                history = json.loads(spec.history_path.read_text(encoding="utf-8"))
                self.assertEqual(history.get("model_name"), spec.model_name)
                self.assertEqual(int(history.get("seed", -1)), spec.seed)
                self.assertEqual(history.get("checkpoint_tag"), spec.checkpoint_tag)

                hist_best_epoch = int(history.get("best_epoch", 0))
                hist_best_f1 = float(history.get("best_val_macro_f1", float("nan")))
                hist_best_acc = float(history.get("best_val_acc", float("nan")))
                self.assertGreater(hist_best_epoch, 0)
                self.assertTrue(math.isfinite(hist_best_f1) and 0.0 < hist_best_f1 <= 1.0)
                self.assertTrue(math.isfinite(hist_best_acc) and 0.0 < hist_best_acc <= 1.0)

                series_lengths: set[int] = set()
                for key in HISTORY_SERIES_KEYS:
                    series = history.get(key)
                    self.assertIsInstance(series, list)
                    self.assertGreater(len(series), 0)
                    series_lengths.add(len(series))
                    for item in series:
                        self.assertTrue(math.isfinite(float(item)))
                self.assertEqual(len(series_lengths), 1)
                epochs_ran = next(iter(series_lengths))
                self.assertLessEqual(hist_best_epoch, epochs_ran)
                self.assertLessEqual(epochs_ran, 80)
                self.assertAlmostEqual(
                    float(history["val_f1"][hist_best_epoch - 1]),
                    hist_best_f1,
                    places=7,
                )

                model, ckpt = load_model_from_checkpoint(spec.ckpt_path, device=device)
                try:
                    self.assertEqual(set(ckpt.keys()), REQUIRED_CKPT_KEYS)
                    self.assertEqual(ckpt["model_name"], spec.model_name)
                    self.assertEqual(ckpt["input_mode"], spec.input_mode)
                    self.assertEqual(ckpt["class_names"], CLASS_NAMES)
                    self.assertEqual(int(ckpt["seed"]), spec.seed)
                    self.assertEqual(int(ckpt["best_epoch"]), hist_best_epoch)
                    self.assertAlmostEqual(float(ckpt["val_macro_f1"]), hist_best_f1, places=7)

                    kwargs = ckpt["model_kwargs"]
                    self.assertEqual(set(kwargs.keys()), REQUIRED_MODEL_KWARGS_KEYS)
                    self.assertEqual(int(kwargs["num_classes"]), 6)
                    self.assertAlmostEqual(float(kwargs["width_mult"]), 1.0, places=6)
                    self.assertAlmostEqual(float(kwargs["dropout"]), 0.2, places=6)
                    self.assertEqual(list(kwargs["ca_stages"]), list(spec.ca_stages))
                    self.assertEqual(bool(kwargs["use_multiscale"]), spec.use_multiscale)
                    self.assertEqual(bool(kwargs["use_ca"]), spec.use_ca)

                    norm_mean = [float(x) for x in ckpt["norm_mean"]]
                    norm_std = [float(x) for x in ckpt["norm_std"]]
                    self.assertEqual(len(norm_mean), 3)
                    self.assertEqual(len(norm_std), 3)
                    self.assertTrue(all(math.isfinite(x) for x in norm_mean))
                    self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in norm_std))

                    if spec.input_mode == "fusion_3ch":
                        if fusion_norm_ref is None:
                            fusion_norm_ref = (norm_mean, norm_std)
                        else:
                            for idx in range(3):
                                self.assertAlmostEqual(norm_mean[idx], fusion_norm_ref[0][idx], places=6)
                                self.assertAlmostEqual(norm_std[idx], fusion_norm_ref[1][idx], places=6)

                    for tensor_name, tensor in ckpt["model_state_dict"].items():
                        self.assertTrue(
                            bool(torch.isfinite(tensor).all()),
                            f"Non-finite state_dict tensor '{tensor_name}' in {spec.stem}",
                        )

                    with torch.inference_mode():
                        logits = model(dummy_batch)
                        feats = model.extract_features(dummy_batch)
                    self.assertEqual(tuple(logits.shape), (4, 6))
                    self.assertEqual(tuple(feats.shape), (4, 1280))
                    self.assertTrue(bool(torch.isfinite(logits).all()))
                    self.assertTrue(bool(torch.isfinite(feats).all()))
                finally:
                    del model, ckpt

    def test_fig3_architecture_diagram_and_zero_emojis(self) -> None:
        """Verify Fig 3 PNG resolution/DPI and zero decorative emojis in scripts/ and tests/."""
        self.assertTrue(FIG3_PATH.is_file(), f"Missing Fig 3: {FIG3_PATH}")
        self.assertGreater(FIG3_PATH.stat().st_size, 100_000)

        with Image.open(FIG3_PATH) as img:
            width, height = img.size
            self.assertGreaterEqual(width, 3000)
            self.assertGreaterEqual(height, 2000)
            dpi = img.info.get("dpi")
            if dpi is not None:
                self.assertGreaterEqual(float(dpi[0]), 299.0)
                self.assertGreaterEqual(float(dpi[1]), 299.0)

        violations: list[str] = []
        for folder_name in ("scripts", "tests"):
            folder = PROJECT_ROOT / folder_name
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

    def test_seed42_val_and_stress_evaluation(self) -> None:
        """Evaluate all 10 seed-42 checkpoints on val, test_neu_clean, test_enriched, blur, and glare."""
        seed42_specs = [spec for spec in OFFICIAL_RUNS if spec.seed == 42]
        self.assertEqual(len(seed42_specs), 10)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        datasets_by_mode: dict[str, dict[str, SteelDefectDataset]] = {
            "gray_3ch": _build_eval_datasets("gray_3ch"),
            "fusion_3ch": _build_eval_datasets("fusion_3ch"),
        }

        rows: list[dict[str, Any]] = []
        for spec in seed42_specs:
            ckpt = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
            norm_mean = [float(x) for x in ckpt["norm_mean"]]
            norm_std = [float(x) for x in ckpt["norm_std"]]
            del ckpt

            loaders = _make_eval_loaders(
                datasets_by_mode[spec.input_mode],
                norm_mean=norm_mean,
                norm_std=norm_std,
                batch_size=32,
            )
            eval_res = evaluate_checkpoint(str(spec.ckpt_path), loaders, device=device)

            val_f1 = eval_res["splits"]["val"]["macro_f1"]
            ckpt_val_f1 = float(eval_res["val_macro_f1_ckpt"]) * 100.0
            self.assertLess(
                abs(val_f1 - ckpt_val_f1),
                1.0,
                f"{spec.label} FP32 eval val_f1={val_f1:.2f}% drifted from ckpt={ckpt_val_f1:.2f}%",
            )

            for split_name in ("val", "test_neu_clean", "test_enriched", "test_blur", "test_glare"):
                split_metrics = eval_res["splits"][split_name]
                self.assertTrue(math.isfinite(split_metrics["accuracy"]))
                self.assertTrue(math.isfinite(split_metrics["macro_f1"]))
                if spec.input_mode == "fusion_3ch" and split_name in ("val", "test_neu_clean"):
                    self.assertGreater(split_metrics["macro_f1"], 90.0)

            rows.append(
                {
                    "label": spec.label,
                    "mode": spec.input_mode,
                    "params_m": eval_res["params_m"],
                    "flops_g": eval_res["flops_g"],
                    "val_f1": val_f1,
                    "neu_f1": eval_res["splits"]["test_neu_clean"]["macro_f1"],
                    "enr_f1": eval_res["splits"]["test_enriched"]["macro_f1"],
                    "blur_f1": eval_res["splits"]["test_blur"]["macro_f1"],
                    "glare_f1": eval_res["splits"]["test_glare"]["macro_f1"],
                }
            )

        print("\n[Wave3 Seed-42 Honest Evaluation Summary (Macro-F1 %)]", flush=True)
        print(
            f"{'Config':<14} {'Mode':<10} {'Params':>7} {'FLOPs':>6} "
            f"{'Val':>7} {'NEU_Clean':>9} {'Enriched':>8} {'Blur':>7} {'Glare':>7}",
            flush=True,
        )
        for row in rows:
            print(
                f"{row['label']:<14} {row['mode']:<10} "
                f"{row['params_m']:>6.3f}M {row['flops_g']:>5.3f}G "
                f"{row['val_f1']:>6.2f}% {row['neu_f1']:>8.2f}% "
                f"{row['enr_f1']:>7.2f}% {row['blur_f1']:>6.2f}% {row['glare_f1']:>6.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
