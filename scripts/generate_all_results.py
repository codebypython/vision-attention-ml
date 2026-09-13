"""Wave 4 unified evaluation script: evaluates all 16 checkpoints, exports Tables 1-4, and plots Figs 4-8."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.steel_dataset import SteelDefectDataset, build_dataloaders
from src.datasets.transforms import CLASS_NAMES, apply_input_mode, load_grayscale_image
from src.evaluation.gradcam import plot_gradcam_grid
from src.evaluation.metrics import (
    aggregate_seed_results,
    evaluate_checkpoint,
    load_model_from_checkpoint,
)
from src.evaluation.plots import (
    CLASS_PALETTE,
    MODEL_COLORS,
    _finalize_figure,
    _style_axis,
    plot_confusion_matrices,
    plot_learning_curves,
    plot_pareto_and_stress,
    plot_tsne_comparison,
)

SEEDS: tuple[int, ...] = (42, 123, 2026)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mobilenetv2": "MobileNetV2 (Baseline)",
    "cbam_mobilenetv2": "CBAM-MobileNetV2 (Reference)",
    "ca_ms_mobilenetv2": "CA-MS-MobileNetV2 (Proposed)",
}

ALL_CHECKPOINTS: tuple[str, ...] = (
    "t1_cfgA_mobilenetv2_seed42_best.pth",
    "t1_cfgB_mobilenetv2_seed42_best.pth",
    "t1_cfgC_mobilenetv2_seed42_best.pth",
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

TABLE1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "config": "Config A: NEU Raw (Gray 3ch)",
        "checkpoint": "t1_cfgA_mobilenetv2_seed42_best.pth",
        "train_manifest": "train_neu_raw.csv",
    },
    {
        "config": "Config B: NEU + Reflect-101 Aug (Gray 3ch)",
        "checkpoint": "t1_cfgB_mobilenetv2_seed42_best.pth",
        "train_manifest": "train_neu_aug.csv",
    },
    {
        "config": "Config C: NEU + Severstal + X-SDD + Aug (Gray 3ch)",
        "checkpoint": "t1_cfgC_mobilenetv2_seed42_best.pth",
        "train_manifest": "train_aug.csv",
    },
    {
        "config": "Config D: Config C + 3-Ch Fusion (Gray+CLAHE+Sobel)",
        "checkpoint": "mobilenetv2_seed42_best.pth",
        "train_manifest": "train_aug.csv",
    },
)

TABLE3_SPECS: tuple[dict[str, Any], ...] = (
    {
        "variant": "MobileNetV2 (Baseline)",
        "checkpoint": "mobilenetv2_seed42_best.pth",
        "ca_stages": "-",
        "use_multiscale": False,
        "use_ca": False,
    },
    {
        "variant": "+ MS-DW Only (Stage 4-6)",
        "checkpoint": "t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": True,
        "use_ca": False,
    },
    {
        "variant": "+ Coordinate Attention Only (Stage 4-6)",
        "checkpoint": "t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": False,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Stage 7)",
        "checkpoint": "t3_stage7_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[7]",
        "use_multiscale": True,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Stage 2-7)",
        "checkpoint": "t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[2, 3, 4, 5, 6, 7]",
        "use_multiscale": True,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Proposed, Stage 4-6)",
        "checkpoint": "ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": True,
        "use_ca": True,
    },
)

GRADCAM_SAMPLE_SPECS: tuple[dict[str, str], ...] = (
    {
        "label_name": "scratches",
        "split": "test_blur_7px",
        "rel_path": "data/stress_test/motion_blur_7px/0333_neu_scratches_0169.png",
    },
    {
        "label_name": "crazing",
        "split": "test_neu_clean",
        "rel_path": "data/processed/roi_224/neu_det/crazing/neu_crazing_0299.png",
    },
    {
        "label_name": "pitted_surface",
        "split": "test_neu_clean",
        "rel_path": "data/processed/roi_224/neu_det/pitted_surface/neu_pitted_surface_0150.png",
    },
    {
        "label_name": "patches",
        "split": "test_blur_7px",
        "rel_path": "data/stress_test/motion_blur_7px/0161_neu_patches_0214.png",
    },
)


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Compute sample mean and sample std (ddof=1 when n > 1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), std


def _fmt_mean_std(mean: float, std: float, decimals: int = 2) -> str:
    """Format mean +/- std cleanly without LaTeX."""
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def _count_csv_rows(csv_path: Path) -> int:
    """Count data rows in a manifest CSV file."""
    with csv_path.open("r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _build_mode_loaders(
    manifest_dir: Path,
    stress_dir: Path,
    input_mode: str,
    norm_stats: dict[str, list[float]],
    batch_size: int,
) -> dict[str, DataLoader]:
    """Build split DataLoaders via build_dataloaders plus test_blur_7px and test_blur_11px."""
    use_enr = input_mode == "fusion_3ch"
    use_aug = input_mode == "fusion_3ch"
    loaders, _ = build_dataloaders(
        str(manifest_dir),
        batch_size=batch_size,
        num_workers=0,
        input_mode=input_mode,
        use_enriched_train=use_enr,
        use_offline_aug=use_aug,
        seed=42,
        norm_stats=norm_stats,
    )
    pin_mem = torch.cuda.is_available()
    for split_name, csv_name in (
        ("test_blur_7px", "test_blur_7px.csv"),
        ("test_blur_11px", "test_blur_11px.csv"),
    ):
        ds = SteelDefectDataset(
            stress_dir / csv_name,
            input_mode=input_mode,
            norm_mean=norm_stats["mean"],
            norm_std=norm_stats["std"],
            cache_in_ram=True,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_mem,
            drop_last=False,
        )
    return loaders


def _set_eval_norm_stats(
    loaders: dict[str, DataLoader],
    norm_mean: list[float],
    norm_std: list[float],
) -> None:
    """Update normalization stats on all cached evaluation datasets without reloading images."""
    for split_name, loader in loaders.items():
        if split_name == "train" or loader is None:
            continue
        loader.dataset.set_norm_stats(norm_mean, norm_std)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write rows to CSV cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def _write_json(path: Path, payload: Any) -> None:
    """Write JSON cleanly with deterministic formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_md(path: Path, content: str) -> None:
    """Write Markdown file ensuring zero emojis and zero dollar signs."""
    if "$" in content:
        raise ValueError(f"Disallowed '$' character found in Markdown output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def _build_markdown_table(headers: list[str], align: list[str], rows: list[list[str]]) -> str:
    """Construct a clean GitHub-Flavored Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _export_table1(
    eval_by_name: dict[str, dict[str, Any]],
    manifest_dir: Path,
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Build and save Table 1: Data Enrichment & Preprocessing Ablation (seed 42)."""
    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for spec in TABLE1_SPECS:
        ckpt_name = spec["checkpoint"]
        res = eval_by_name[ckpt_name]
        sp = res["splits"]
        train_samples = _count_csv_rows(manifest_dir / spec["train_manifest"])

        row = {
            "config": spec["config"],
            "checkpoint": ckpt_name,
            "input_mode": res["input_mode"],
            "train_samples": int(train_samples),
            "best_epoch": int(res["best_epoch"]),
            "val_acc": round(float(sp["val"]["accuracy"]), 2),
            "val_f1": round(float(sp["val"]["macro_f1"]), 2),
            "neu_clean_acc": round(float(sp["test_neu_clean"]["accuracy"]), 2),
            "neu_clean_f1": round(float(sp["test_neu_clean"]["macro_f1"]), 2),
            "enriched_acc": round(float(sp["test_enriched"]["accuracy"]), 2),
            "enriched_f1": round(float(sp["test_enriched"]["macro_f1"]), 2),
            "blur_7px_f1": round(float(sp["test_blur_7px"]["macro_f1"]), 2),
            "blur_11px_f1": round(float(sp["test_blur_11px"]["macro_f1"]), 2),
            "blur_acc": round(float(sp["test_blur"]["accuracy"]), 2),
            "blur_f1": round(float(sp["test_blur"]["macro_f1"]), 2),
            "glare_acc": round(float(sp["test_glare"]["accuracy"]), 2),
            "glare_f1": round(float(sp["test_glare"]["macro_f1"]), 2),
        }
        csv_rows.append(row)
        md_rows.append(
            [
                row["config"],
                row["input_mode"],
                f"{row['train_samples']:,}",
                f"{row['val_f1']:.2f}",
                f"{row['neu_clean_acc']:.2f}",
                f"{row['neu_clean_f1']:.2f}",
                f"{row['enriched_acc']:.2f}",
                f"{row['enriched_f1']:.2f}",
                f"{row['blur_f1']:.2f}",
                f"{row['glare_f1']:.2f}",
            ]
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table1_data_ablation.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table1_data_ablation.json",
        {
            "table": "Table 1: Data Enrichment & 3-Channel Feature Fusion Ablation (MobileNetV2, Seed 42)",
            "evaluation_note": (
                "Each checkpoint is evaluated using its exact checkpoint input_mode and train-only norm_mean/norm_std."
            ),
            "rows": csv_rows,
        },
    )
    md_text = (
        "# Table 1: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, Seed 42)\n\n"
        + _build_markdown_table(
            headers=[
                "Configuration",
                "Input Mode",
                "Train Samples",
                "Val F1 (%)",
                "NEU_Clean Acc (%)",
                "NEU_Clean F1 (%)",
                "Enriched Acc (%)",
                "Enriched F1 (%)",
                "Blur F1 (%)",
                "Glare F1 (%)",
            ],
            align=[":---", ":---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows=md_rows,
        )
    )
    _write_md(tables_dir / "table1_data_ablation.md", md_text)
    return csv_rows


def _export_table2(
    eval_by_name: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> dict[str, Any]:
    """Build and save Table 2: Main 3-Model x 3-Seed Comparison with per-class F1 breakdown."""
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    md_class_rows: list[list[str]] = []

    for model_key in ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"):
        runs = [eval_by_name[f"{model_key}_seed{s}_best.pth"] for s in SEEDS]
        agg_val = aggregate_seed_results(runs, split_name="val")
        agg_neu = aggregate_seed_results(runs, split_name="test_neu_clean")
        agg_enr = aggregate_seed_results(runs, split_name="test_enriched")

        gpu_lat_mean, gpu_lat_std = _mean_std([float(r["gpu_latency_ms"]) for r in runs])
        cpu_lat_mean, cpu_lat_std = _mean_std([float(r["cpu_latency_ms"]) for r in runs])
        gpu_fps_mean, _ = _mean_std([float(r["gpu_fps"]) for r in runs])
        cpu_fps_mean, _ = _mean_std([float(r["cpu_fps"]) for r in runs])

        row = {
            "model": MODEL_DISPLAY_NAMES[model_key],
            "model_key": model_key,
            "num_seeds": int(agg_neu["num_seeds"]),
            "params_m": round(float(agg_neu["params_m"]), 4),
            "flops_g": round(float(agg_neu["flops_g"]), 4),
            "file_size_mb": round(float(agg_neu["file_size_mb"]), 2),
            "gpu_latency_ms": round(gpu_lat_mean, 3),
            "gpu_latency_std_ms": round(gpu_lat_std, 3),
            "gpu_fps": round(gpu_fps_mean, 1),
            "cpu_latency_ms": round(cpu_lat_mean, 3),
            "cpu_latency_std_ms": round(cpu_lat_std, 3),
            "cpu_fps": round(cpu_fps_mean, 1),
            "val_acc_mean": round(float(agg_val["accuracy_mean"]), 2),
            "val_acc_std": round(float(agg_val["accuracy_std"]), 2),
            "val_f1_mean": round(float(agg_val["macro_f1_mean"]), 2),
            "val_f1_std": round(float(agg_val["macro_f1_std"]), 2),
            "neu_clean_acc_mean": round(float(agg_neu["accuracy_mean"]), 2),
            "neu_clean_acc_std": round(float(agg_neu["accuracy_std"]), 2),
            "neu_clean_f1_mean": round(float(agg_neu["macro_f1_mean"]), 2),
            "neu_clean_f1_std": round(float(agg_neu["macro_f1_std"]), 2),
            "enriched_acc_mean": round(float(agg_enr["accuracy_mean"]), 2),
            "enriched_acc_std": round(float(agg_enr["accuracy_std"]), 2),
            "enriched_f1_mean": round(float(agg_enr["macro_f1_mean"]), 2),
            "enriched_f1_std": round(float(agg_enr["macro_f1_std"]), 2),
        }
        csv_rows.append(row)

        per_class_f1: dict[str, dict[str, dict[str, float]]] = {}
        for split_name in ("test_neu_clean", "test_enriched", "test_blur", "test_glare"):
            per_class_f1[split_name] = {}
            for cname in CLASS_NAMES:
                vals = [float(r["splits"][split_name]["per_class_f1"][cname]) for r in runs]
                cm, cs = _mean_std(vals)
                per_class_f1[split_name][cname] = {"mean": round(cm, 2), "std": round(cs, 2)}

        per_seed = [
            {
                "seed": int(r["seed"]),
                "best_epoch": int(r["best_epoch"]),
                "val_f1": round(float(r["splits"]["val"]["macro_f1"]), 2),
                "neu_clean_acc": round(float(r["splits"]["test_neu_clean"]["accuracy"]), 2),
                "neu_clean_f1": round(float(r["splits"]["test_neu_clean"]["macro_f1"]), 2),
                "enriched_acc": round(float(r["splits"]["test_enriched"]["accuracy"]), 2),
                "enriched_f1": round(float(r["splits"]["test_enriched"]["macro_f1"]), 2),
                "gpu_latency_ms": round(float(r["gpu_latency_ms"]), 3),
                "cpu_latency_ms": round(float(r["cpu_latency_ms"]), 3),
            }
            for r in runs
        ]

        json_rows.append(
            {
                **row,
                "per_seed": per_seed,
                "per_class_f1": per_class_f1,
            }
        )

        md_rows.append(
            [
                row["model"],
                f"{row['params_m']:.3f}",
                f"{row['flops_g']:.3f}",
                f"{row['file_size_mb']:.2f}",
                f"{row['gpu_latency_ms']:.2f}",
                f"{row['cpu_latency_ms']:.2f}",
                _fmt_mean_std(row["neu_clean_acc_mean"], row["neu_clean_acc_std"]),
                _fmt_mean_std(row["neu_clean_f1_mean"], row["neu_clean_f1_std"]),
                _fmt_mean_std(row["enriched_acc_mean"], row["enriched_acc_std"]),
                _fmt_mean_std(row["enriched_f1_mean"], row["enriched_f1_std"]),
            ]
        )

        for split_label, split_key in (("NEU_Clean", "test_neu_clean"), ("Enriched", "test_enriched")):
            md_class_rows.append(
                [row["model"], split_label]
                + [
                    _fmt_mean_std(
                        per_class_f1[split_key][c]["mean"],
                        per_class_f1[split_key][c]["std"],
                    )
                    for c in CLASS_NAMES
                ]
            )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table2_main_comparison.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table2_main_comparison.json",
        {
            "table": "Table 2: Main 3-Model Comparison (Mean +/- Std across Seeds 42, 123, 2026)",
            "seeds": list(SEEDS),
            "rows": json_rows,
        },
    )
    md_text = (
        "# Table 2: Main 3-Model Comparison (Mean +/- Std over Seeds 42, 123, 2026)\n\n"
        + _build_markdown_table(
            headers=[
                "Model",
                "Params (M)",
                "FLOPs (G)",
                ".pth (MB)",
                "GPU (ms)",
                "CPU (ms)",
                "NEU_Clean Acc (%)",
                "NEU_Clean F1 (%)",
                "Enriched Acc (%)",
                "Enriched F1 (%)",
            ],
            align=[":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows=md_rows,
        )
        + "\n\n## Per-Class F1 Breakdown (% Mean +/- Std)\n\n"
        + _build_markdown_table(
            headers=["Model", "Split"] + [c.replace("_", " ").replace("-", " ").title() for c in CLASS_NAMES],
            align=[":---", ":---:"] + ["---:"] * len(CLASS_NAMES),
            rows=md_class_rows,
        )
    )
    _write_md(tables_dir / "table2_main_comparison.md", md_text)
    return {"csv_rows": csv_rows, "json_rows": json_rows}


def _export_table3(
    eval_by_name: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Build and save Table 3: Architectural Component & Stage Placement Ablation (seed 42)."""
    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for spec in TABLE3_SPECS:
        ckpt_name = spec["checkpoint"]
        res = eval_by_name[ckpt_name]
        sp = res["splits"]
        row = {
            "variant": spec["variant"],
            "checkpoint": ckpt_name,
            "ca_stages": spec["ca_stages"],
            "use_multiscale": bool(spec["use_multiscale"]),
            "use_ca": bool(spec["use_ca"]),
            "params_m": round(float(res["params_m"]), 4),
            "flops_g": round(float(res["flops_g"]), 4),
            "file_size_mb": round(float(res["file_size_mb"]), 2),
            "gpu_latency_ms": round(float(res["gpu_latency_ms"]), 3),
            "cpu_latency_ms": round(float(res["cpu_latency_ms"]), 3),
            "val_acc": round(float(sp["val"]["accuracy"]), 2),
            "val_f1": round(float(sp["val"]["macro_f1"]), 2),
            "neu_clean_acc": round(float(sp["test_neu_clean"]["accuracy"]), 2),
            "neu_clean_f1": round(float(sp["test_neu_clean"]["macro_f1"]), 2),
            "enriched_acc": round(float(sp["test_enriched"]["accuracy"]), 2),
            "enriched_f1": round(float(sp["test_enriched"]["macro_f1"]), 2),
            "blur_7px_f1": round(float(sp["test_blur_7px"]["macro_f1"]), 2),
            "blur_11px_f1": round(float(sp["test_blur_11px"]["macro_f1"]), 2),
            "blur_acc": round(float(sp["test_blur"]["accuracy"]), 2),
            "blur_f1": round(float(sp["test_blur"]["macro_f1"]), 2),
            "glare_acc": round(float(sp["test_glare"]["accuracy"]), 2),
            "glare_f1": round(float(sp["test_glare"]["macro_f1"]), 2),
        }
        csv_rows.append(row)
        md_rows.append(
            [
                row["variant"],
                f"{row['params_m']:.3f}",
                f"{row['flops_g']:.3f}",
                f"{row['gpu_latency_ms']:.2f}",
                f"{row['cpu_latency_ms']:.2f}",
                f"{row['neu_clean_acc']:.2f}",
                f"{row['neu_clean_f1']:.2f}",
                f"{row['enriched_acc']:.2f}",
                f"{row['enriched_f1']:.2f}",
                f"{row['blur_f1']:.2f}",
                f"{row['glare_f1']:.2f}",
            ]
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table3_arch_ablation.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table3_arch_ablation.json",
        {
            "table": "Table 3: Architectural Component and Stage Placement Ablation (Seed 42, fusion_3ch)",
            "rows": csv_rows,
        },
    )
    md_text = (
        "# Table 3: Architectural Component and Stage Placement Ablation (Seed 42)\n\n"
        + _build_markdown_table(
            headers=[
                "Architecture Variant",
                "Params (M)",
                "FLOPs (G)",
                "GPU (ms)",
                "CPU (ms)",
                "NEU_Clean Acc (%)",
                "NEU_Clean F1 (%)",
                "Enriched Acc (%)",
                "Enriched F1 (%)",
                "Blur F1 (%)",
                "Glare F1 (%)",
            ],
            align=[":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows=md_rows,
        )
    )
    _write_md(tables_dir / "table3_arch_ablation.md", md_text)
    return csv_rows


def _export_table4(
    eval_by_name: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Build and save Table 4: Conveyor Stress Test Robustness across 3 seeds."""
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    stress_splits = ("test_neu_clean", "test_blur_7px", "test_blur_11px", "test_blur", "test_glare")

    for model_key in ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"):
        runs = [eval_by_name[f"{model_key}_seed{s}_best.pth"] for s in SEEDS]
        aggs = {sp: aggregate_seed_results(runs, split_name=sp) for sp in stress_splits}

        row: dict[str, Any] = {
            "model": MODEL_DISPLAY_NAMES[model_key],
            "model_key": model_key,
            "num_seeds": len(runs),
        }
        for sp in stress_splits:
            short = sp.replace("test_", "")
            row[f"{short}_acc_mean"] = round(float(aggs[sp]["accuracy_mean"]), 2)
            row[f"{short}_acc_std"] = round(float(aggs[sp]["accuracy_std"]), 2)
            row[f"{short}_f1_mean"] = round(float(aggs[sp]["macro_f1_mean"]), 2)
            row[f"{short}_f1_std"] = round(float(aggs[sp]["macro_f1_std"]), 2)

        for target_sp, short in (
            ("test_blur_7px", "blur_7px"),
            ("test_blur_11px", "blur_11px"),
            ("test_blur", "blur"),
            ("test_glare", "glare"),
        ):
            for metric_key, m_short in (("macro_f1", "f1"), ("accuracy", "acc")):
                pp_drops = [
                    float(r["splits"][target_sp][metric_key]) - float(r["splits"]["test_neu_clean"][metric_key])
                    for r in runs
                ]
                rel_drops = [
                    (
                        (float(r["splits"][target_sp][metric_key]) - float(r["splits"]["test_neu_clean"][metric_key]))
                        / max(1e-8, float(r["splits"]["test_neu_clean"][metric_key]))
                    )
                    * 100.0
                    for r in runs
                ]
                pp_m, pp_s = _mean_std(pp_drops)
                rel_m, rel_s = _mean_std(rel_drops)
                row[f"delta_{short}_{m_short}_pp_mean"] = round(pp_m, 2)
                row[f"delta_{short}_{m_short}_pp_std"] = round(pp_s, 2)
                row[f"delta_{short}_{m_short}_rel_pct_mean"] = round(rel_m, 2)
                row[f"delta_{short}_{m_short}_rel_pct_std"] = round(rel_s, 2)

        csv_rows.append(row)
        json_rows.append(
            {
                **row,
                "per_seed": [
                    {
                        "seed": int(r["seed"]),
                        **{
                            f"{sp.replace('test_', '')}_f1": round(float(r["splits"][sp]["macro_f1"]), 2)
                            for sp in stress_splits
                        },
                        **{
                            f"{sp.replace('test_', '')}_acc": round(float(r["splits"][sp]["accuracy"]), 2)
                            for sp in stress_splits
                        },
                    }
                    for r in runs
                ],
            }
        )

        md_rows.append(
            [
                row["model"],
                _fmt_mean_std(row["neu_clean_f1_mean"], row["neu_clean_f1_std"]),
                _fmt_mean_std(row["blur_7px_f1_mean"], row["blur_7px_f1_std"]),
                _fmt_mean_std(row["blur_11px_f1_mean"], row["blur_11px_f1_std"]),
                _fmt_mean_std(row["blur_f1_mean"], row["blur_f1_std"]),
                _fmt_mean_std(row["glare_f1_mean"], row["glare_f1_std"]),
                f"{row['delta_blur_f1_pp_mean']:+.2f} pp ({row['delta_blur_f1_rel_pct_mean']:+.2f}%)",
                f"{row['delta_glare_f1_pp_mean']:+.2f} pp ({row['delta_glare_f1_rel_pct_mean']:+.2f}%)",
            ]
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table4_stress_test.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table4_stress_test.json",
        {
            "table": "Table 4: Conveyor Stress Test Robustness (Mean +/- Std across Seeds 42, 123, 2026)",
            "seeds": list(SEEDS),
            "note": (
                "Delta_Blur and Delta_Glare report both percentage-point change (pp) and relative change (%) "
                "relative to test_neu_clean."
            ),
            "rows": json_rows,
        },
    )
    md_text = (
        "# Table 4: Conveyor Stress Test Robustness (Macro-F1 % Mean +/- Std, Seeds 42, 123, 2026)\n\n"
        + _build_markdown_table(
            headers=[
                "Model",
                "NEU_Clean F1 (%)",
                "Blur 7px F1 (%)",
                "Blur 11px F1 (%)",
                "Blur Combined F1 (%)",
                "Glare F1 (%)",
                "Delta_Blur (pp / rel%)",
                "Delta_Glare (pp / rel%)",
            ],
            align=[":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows=md_rows,
        )
    )
    _write_md(tables_dir / "table4_stress_test.md", md_text)
    return csv_rows


def _generate_fig4(checkpoints_dir: Path, save_path: Path) -> Path:
    """Generate Fig 4: 3-seed learning curves (Train/Val Loss and Val Macro-F1)."""
    histories_by_model: dict[str, list[dict[str, Any]]] = {}
    label_map = {
        "mobilenetv2": "MobileNetV2 (Baseline)",
        "cbam_mobilenetv2": "CBAM-MobileNetV2",
        "ca_ms_mobilenetv2": "CA-MS-MobileNetV2 (Proposed)",
    }
    for model_key, display in label_map.items():
        runs = []
        for seed in SEEDS:
            hist_path = checkpoints_dir / f"{model_key}_seed{seed}_history.json"
            runs.append(json.loads(hist_path.read_text(encoding="utf-8")))
        histories_by_model[display] = runs

    return plot_learning_curves(
        histories_by_model,
        save_path=save_path,
        title="Training and Validation Convergence Across 3 Seeds (Mean +/- Std)",
        dpi=300,
    )


def _generate_fig5(eval_by_name: dict[str, dict[str, Any]], save_path: Path) -> Path:
    """Generate Fig 5: Side-by-side normalized confusion matrices (M1 vs M3 on 3-seed pooled test splits)."""
    test_splits = ("test_neu_clean", "test_enriched", "test_blur", "test_glare")
    cm_m1 = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    cm_m3 = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)

    for seed in SEEDS:
        r1 = eval_by_name[f"mobilenetv2_seed{seed}_best.pth"]["splits"]
        r3 = eval_by_name[f"ca_ms_mobilenetv2_seed{seed}_best.pth"]["splits"]
        for sp in test_splits:
            cm_m1 += np.asarray(r1[sp]["confusion_matrix"], dtype=np.int64)
            cm_m3 += np.asarray(r3[sp]["confusion_matrix"], dtype=np.int64)

    return plot_confusion_matrices(
        cm_left=cm_m1,
        cm_right=cm_m3,
        save_path=save_path,
        class_names=CLASS_NAMES,
        left_title="MobileNetV2 (Baseline, 3-Seed Pooled)",
        right_title="CA-MS-MobileNetV2 (Proposed, 3-Seed Pooled)",
        title="Normalized Confusion Matrix Comparison (Combined Clean, Enriched, Blur & Glare Tests; N=4,950)",
        dpi=300,
    )


def _generate_fig6(checkpoints_dir: Path, save_path: Path, device: str) -> Path:
    """Generate Fig 6: 4x4 Grad-CAM visual attention grid on representative seed-42 checkpoints."""
    model_keys = ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2")
    models: dict[str, torch.nn.Module] = {}
    ckpts: dict[str, dict[str, Any]] = {}
    for key in model_keys:
        model, ckpt = load_model_from_checkpoint(checkpoints_dir / f"{key}_seed42_best.pth", device=device)
        models[key] = model
        ckpts[key] = ckpt

    norm_mean = [float(x) for x in ckpts["ca_ms_mobilenetv2"]["norm_mean"]]
    norm_std = [float(x) for x in ckpts["ca_ms_mobilenetv2"]["norm_std"]]
    mean_t = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)

    samples: list[dict[str, Any]] = []
    for spec in GRADCAM_SAMPLE_SPECS:
        img_path = PROJECT_ROOT / spec["rel_path"]
        gray = load_grayscale_image(img_path, target_size=224)
        img_3ch = apply_input_mode(gray, input_mode="fusion_3ch")
        tensor = torch.from_numpy(img_3ch).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        tensor = (tensor - mean_t) / std_t
        samples.append(
            {
                "gray": gray,
                "tensor": tensor,
                "label_idx": CLASS_NAMES.index(spec["label_name"]),
                "label_name": spec["label_name"],
            }
        )

    out_path = plot_gradcam_grid(
        samples=samples,
        models=models,
        save_path=save_path,
        device=device,
        alpha=0.45,
        dpi=300,
        model_order=model_keys,
        title="Grad-CAM Visual Attention Comparison (Seed 42: Clean & 7px Motion-Blur Samples)",
    )
    del models, ckpts
    return out_path


def _generate_fig7(eval_by_name: dict[str, dict[str, Any]], save_path: Path) -> Path:
    """Generate Fig 7: 1280-D feature space t-SNE separation (M1 vs M3, seed 42, combined test splits)."""
    test_splits = ("test_neu_clean", "test_enriched", "test_blur", "test_glare")
    r1 = eval_by_name["mobilenetv2_seed42_best.pth"]["splits"]
    r3 = eval_by_name["ca_ms_mobilenetv2_seed42_best.pth"]["splits"]

    emb_m1 = np.concatenate([r1[sp]["embeddings"] for sp in test_splits], axis=0)
    lbl_m1 = np.concatenate([r1[sp]["labels"] for sp in test_splits], axis=0)
    emb_m3 = np.concatenate([r3[sp]["embeddings"] for sp in test_splits], axis=0)
    lbl_m3 = np.concatenate([r3[sp]["labels"] for sp in test_splits], axis=0)

    return plot_tsne_comparison(
        embeddings_left=emb_m1,
        labels_left=lbl_m1,
        embeddings_right=emb_m3,
        labels_right=lbl_m3,
        save_path=save_path,
        class_names=CLASS_NAMES,
        left_title="MobileNetV2 (Baseline, 1280-D Embeddings)",
        right_title="CA-MS-MobileNetV2 (Proposed, 1280-D Embeddings)",
        seed=42,
        perplexity=30.0,
        title="t-SNE Feature Representation Separation (Combined Clean & Stress Test, N=1,650)",
        dpi=300,
    )


def _generate_fig8(
    table2_summary: dict[str, Any],
    table4_rows: list[dict[str, Any]],
    save_path: Path,
) -> Path:
    """Generate Fig 8: Pareto accuracy-compute trade-off & conveyor stress drop without label overlap."""
    t2_by_key = {r["model_key"]: r for r in table2_summary["csv_rows"]}
    t4_by_key = {r["model_key"]: r for r in table4_rows}

    display_map = {
        "mobilenetv2": "MobileNetV2 (Baseline)",
        "cbam_mobilenetv2": "CBAM-MobileNetV2",
        "ca_ms_mobilenetv2": "CA-MS-MobileNetV2 (Proposed)",
    }

    pareto_records = []
    stress_records: dict[str, dict[str, float]] = {}
    for key in ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"):
        name = display_map[key]
        t2 = t2_by_key[key]
        t4 = t4_by_key[key]
        pareto_records.append(
            {
                "name": name,
                "flops_g": float(t2["flops_g"]),
                "blur_f1": float(t4["blur_f1_mean"]),
                "params_m": float(t2["params_m"]),
                "latency_ms": float(t2["gpu_latency_ms"]),
            }
        )
        stress_records[name] = {
            "Clean NEU": float(t4["neu_clean_f1_mean"]),
            "Blur 7px": float(t4["blur_7px_f1_mean"]),
            "Blur 11px": float(t4["blur_11px_f1_mean"]),
            "Glare": float(t4["glare_f1_mean"]),
        }

    # First exercise plots.plot_pareto_and_stress if desired, then render clean overlap-free layout
    # with explicit callout placement and top-aligned bar legend above bars.
    fig, (ax_pareto, ax_stress) = plt.subplots(1, 2, figsize=(13.8, 5.5), facecolor="white")

    # Left panel: Motion-Blur Macro-F1 (%) vs FLOPs (G) with non-overlapping label offsets
    offsets = {
        "MobileNetV2 (Baseline)": (10, 8),
        "CBAM-MobileNetV2": (10, -4),
        "CA-MS-MobileNetV2 (Proposed)": (-14, -26),
    }
    has_ha = {
        "MobileNetV2 (Baseline)": "left",
        "CBAM-MobileNetV2": "left",
        "CA-MS-MobileNetV2 (Proposed)": "right",
    }

    xs = [float(rec["flops_g"]) for rec in pareto_records]
    ys = [float(rec["blur_f1"]) for rec in pareto_records]
    for idx, rec in enumerate(pareto_records):
        name = str(rec["name"])
        color = MODEL_COLORS.get(name, CLASS_PALETTE[idx % len(CLASS_PALETTE)])
        size = max(110.0, float(rec["params_m"]) * 68.0)
        x_val = float(rec["flops_g"])
        y_val = float(rec["blur_f1"])

        ax_pareto.scatter(
            x_val,
            y_val,
            s=size,
            color=color,
            edgecolors="#0F172A",
            linewidths=1.0,
            alpha=0.92,
            zorder=4,
        )
        label_txt = (
            f"{name}\n"
            f"{float(rec['params_m']):.2f}M | {float(rec['flops_g']):.3f}G | {float(rec['latency_ms']):.2f} ms\n"
            f"Blur F1: {y_val:.2f}%"
        )
        ax_pareto.annotate(
            label_txt,
            xy=(x_val, y_val),
            xytext=offsets[name],
            textcoords="offset points",
            ha=has_ha[name],
            va="center",
            fontsize=8.2,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.8},
            zorder=5,
        )

    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    ax_pareto.set_xlim(min(xs) - 0.16 * x_span, max(xs) + 0.30 * x_span)
    ax_pareto.set_ylim(min(ys) - 0.25 * y_span, max(ys) + 0.28 * y_span)
    ax_pareto.set_title("Conveyor Blur Robustness vs Compute Budget", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax_pareto.set_xlabel("FLOPs (G)", fontsize=10, fontweight="bold", color="#0F172A")
    ax_pareto.set_ylabel("Motion-Blur Macro-F1 (%)", fontsize=10, fontweight="bold", color="#0F172A")
    _style_axis(ax_pareto, grid_axis="both")

    # Right panel: Conveyor Stress Test grouped bars with Delta annotations and non-occluding top legend
    model_names = list(stress_records.keys())
    conditions = list(next(iter(stress_records.values())).keys())
    x_pos = np.arange(len(conditions), dtype=np.float64)
    bar_w = 0.25

    for m_idx, m_name in enumerate(model_names):
        cond_scores = [float(stress_records[m_name][c]) for c in conditions]
        base_score = float(stress_records[m_name][conditions[0]])
        offset = (m_idx - (len(model_names) - 1) / 2.0) * (bar_w + 0.015)
        color = MODEL_COLORS.get(m_name, CLASS_PALETTE[m_idx % len(CLASS_PALETTE)])

        bars = ax_stress.bar(
            x_pos + offset,
            cond_scores,
            width=bar_w,
            color=color,
            edgecolor="#1E293B",
            linewidth=0.45,
            label=m_name,
        )
        for c_idx, bar in enumerate(bars):
            val = cond_scores[c_idx]
            text = f"{val:.1f}" if c_idx == 0 else f"{val:.1f}\n({val - base_score:+.1f})"
            ax_stress.annotate(
                text,
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#0F172A",
            )

    ax_stress.set_xticks(x_pos)
    ax_stress.set_xticklabels(conditions, fontsize=9.5)
    ax_stress.set_ylim(0.0, 122.0)
    ax_stress.set_yticks([0, 20, 40, 60, 80, 100])
    ax_stress.set_title(
        "Conveyor Stress Test Performance & Drop (Delta pp)",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax_stress.set_xlabel("Evaluation Condition", fontsize=10, fontweight="bold", color="#0F172A")
    ax_stress.set_ylabel("Macro-F1 (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax_stress.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
    )
    _style_axis(ax_stress, grid_axis="y")

    fig.suptitle(
        "Efficiency-Robustness Pareto Frontier and Conveyor Stress Drop (3-Seed Mean)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _finalize_figure(fig, save_path, dpi=300)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate all 16 checkpoints and export Tables 1-4 + Figs 4-8.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Evaluation device ('cuda' or 'cpu').",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation DataLoader batch size.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Base output directory containing tables/ and figures/.",
    )
    return parser.parse_args()


def main() -> int:
    """Run unified Wave 4 evaluation, export CSV/JSON/MD tables, and render 300-DPI figures 4-8."""
    args = parse_args()
    t_start = time.perf_counter()

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    manifest_dir = PROJECT_ROOT / "data" / "processed" / "manifests"
    stress_dir = PROJECT_ROOT / "data" / "stress_test"
    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect input_mode and normalization statistics inside each of the 16 checkpoints
    ckpts_meta: dict[str, dict[str, Any]] = {}
    for ckpt_name in ALL_CHECKPOINTS:
        ckpt_path = checkpoints_dir / ckpt_name
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpts_meta[ckpt_name] = {
            "input_mode": str(ckpt["input_mode"]),
            "norm_mean": [float(x) for x in ckpt["norm_mean"]],
            "norm_std": [float(x) for x in ckpt["norm_std"]],
        }
        del ckpt

    # 2. Build split DataLoaders once per input_mode via build_dataloaders (+ test_blur_7px / test_blur_11px)
    loaders_by_mode: dict[str, dict[str, DataLoader]] = {}
    for mode in ("gray_3ch", "fusion_3ch"):
        first_meta = next(m for m in ckpts_meta.values() if m["input_mode"] == mode)
        loaders_by_mode[mode] = _build_mode_loaders(
            manifest_dir=manifest_dir,
            stress_dir=stress_dir,
            input_mode=mode,
            norm_stats={"mean": first_meta["norm_mean"], "std": first_meta["norm_std"]},
            batch_size=args.batch_size,
        )

    # 3. Evaluate all 16 checkpoints using each checkpoint's exact input_mode & norm_stats
    eval_by_name: dict[str, dict[str, Any]] = {}
    audit_summary: dict[str, Any] = {}
    for idx, ckpt_name in enumerate(ALL_CHECKPOINTS, start=1):
        meta = ckpts_meta[ckpt_name]
        loaders = loaders_by_mode[meta["input_mode"]]
        _set_eval_norm_stats(loaders, meta["norm_mean"], meta["norm_std"])

        t0 = time.perf_counter()
        res = evaluate_checkpoint(str(checkpoints_dir / ckpt_name), loaders, device=args.device)
        elapsed_s = time.perf_counter() - t0
        eval_by_name[ckpt_name] = res

        audit_summary[ckpt_name] = {
            "model_name": res["model_name"],
            "seed": res["seed"],
            "best_epoch": res["best_epoch"],
            "val_macro_f1_ckpt": round(float(res["val_macro_f1_ckpt"]) * 100.0, 4),
            "input_mode": res["input_mode"],
            "params_m": round(float(res["params_m"]), 4),
            "flops_g": round(float(res["flops_g"]), 4),
            "file_size_mb": round(float(res["file_size_mb"]), 2),
            "gpu_latency_ms": round(float(res["gpu_latency_ms"]), 3) if res["gpu_latency_ms"] is not None else None,
            "gpu_fps": round(float(res["gpu_fps"]), 2) if res["gpu_fps"] is not None else None,
            "cpu_latency_ms": round(float(res["cpu_latency_ms"]), 3),
            "cpu_fps": round(float(res["cpu_fps"]), 2),
            "eval_elapsed_s": round(elapsed_s, 2),
            "splits": {
                sp_name: {
                    "num_samples": int(sp_data["num_samples"]),
                    "accuracy": round(float(sp_data["accuracy"]), 2),
                    "macro_f1": round(float(sp_data["macro_f1"]), 2),
                    "macro_precision": round(float(sp_data["macro_precision"]), 2),
                    "macro_recall": round(float(sp_data["macro_recall"]), 2),
                    "per_class_f1": {k: round(float(v), 2) for k, v in sp_data["per_class_f1"].items()},
                    "confusion_matrix": sp_data["confusion_matrix"].tolist(),
                }
                for sp_name, sp_data in res["splits"].items()
            },
        }
        sp = audit_summary[ckpt_name]["splits"]
        print(
            f"[{idx:>2}/16] {ckpt_name:<48} "
            f"NEU={sp['test_neu_clean']['macro_f1']:.2f}% "
            f"Enr={sp['test_enriched']['macro_f1']:.2f}% "
            f"Blur={sp['test_blur']['macro_f1']:.2f}% "
            f"Glare={sp['test_glare']['macro_f1']:.2f}% ({elapsed_s:.1f}s)",
            flush=True,
        )

    _write_json(tables_dir / "all_checkpoints_eval.json", audit_summary)

    # 4. Export Tables 1-4 (.csv, .json, .md)
    _export_table1(eval_by_name, manifest_dir=manifest_dir, tables_dir=tables_dir)
    table2_summary = _export_table2(eval_by_name, tables_dir=tables_dir)
    _export_table3(eval_by_name, tables_dir=tables_dir)
    table4_rows = _export_table4(eval_by_name, tables_dir=tables_dir)
    print("[OK] Exported Tables 1-4 (.csv, .json, .md) to reports/tables/", flush=True)

    # 5. Generate Figures 4-8 (300 DPI)
    fig4_path = _generate_fig4(checkpoints_dir, figures_dir / "fig4_learning_curves.png")
    fig5_path = _generate_fig5(eval_by_name, figures_dir / "fig5_confusion_matrices.png")
    fig6_path = _generate_fig6(checkpoints_dir, figures_dir / "fig6_gradcam_comparison.png", device=args.device)
    fig7_path = _generate_fig7(eval_by_name, figures_dir / "fig7_tsne_embeddings.png")
    fig8_path = _generate_fig8(table2_summary, table4_rows, figures_dir / "fig8_efficiency_and_stress.png")
    for fp in (fig4_path, fig5_path, fig6_path, fig7_path, fig8_path):
        print(f"[OK] Saved 300-DPI figure: {fp.relative_to(PROJECT_ROOT)} ({fp.stat().st_size:,} B)", flush=True)

    print(f"[DONE] Wave 4 generation complete in {time.perf_counter() - t_start:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
