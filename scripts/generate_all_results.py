"""Wave 3 unified IEEE evaluation script: 22 checkpoints, 5 tables, and 12 dual PNG/PDF figures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("STEEL_CACHE_DIR", r"C:\Users\kien1\AppData\Local\Temp\steel_3ch_cache")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    davies_bouldin_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.steel_dataset import SteelDefectDataset, _batch_collate, build_dataloaders
from src.datasets.transforms import CLASS_NAMES, apply_input_mode, load_grayscale_image
from src.engine.stress_generator import (
    make_progressive_blur_arrays,
    make_progressive_glare_arrays,
)
from src.evaluation.gradcam import extract_ca_directional_profiles
from src.evaluation.metrics import (
    aggregate_seed_results,
    evaluate_checkpoint,
    load_model_from_checkpoint,
)
from src.evaluation.plots import (
    plot_architecture_overview,
    plot_confusion_matrices_triple,
    plot_data_ablation_progression,
    plot_dataset_distribution_enrichment,
    plot_gradcam_and_ca_profiles,
    plot_learning_curves,
    plot_pareto_efficiency_and_stress,
    plot_per_class_f1_radar_bar,
    plot_preprocessing_grid,
    plot_progressive_degradation,
    plot_roc_pr_curves,
    plot_tsne_three_models,
)

SEEDS: tuple[int, ...] = (42, 123, 2026)
PROGRESSIVE_BLUR_LENGTHS: tuple[int, ...] = (0, 3, 5, 7, 9, 11, 15)
PROGRESSIVE_GLARE_AMPLITUDES: tuple[float, ...] = (0.0, 0.20, 0.35, 0.50)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mobilenetv2": "MobileNetV2 (Baseline)",
    "cbam_mobilenetv2": "CBAM-MobileNetV2 (Reference)",
    "ca_ms_mobilenetv2": "CA-MS-MobileNetV2 (Proposed)",
}

MODEL_SHORT_NAMES: dict[str, str] = {
    "mobilenetv2": "MobileNetV2",
    "cbam_mobilenetv2": "CBAM-MobileNetV2",
    "ca_ms_mobilenetv2": "CA-MS-MobileNetV2",
}

ALL_CHECKPOINTS: tuple[str, ...] = (
    # Table 1 Data Ablation (Configs A, B, C x 3 seeds; Config D is mobilenetv2 below)
    "t1_cfgA_mobilenetv2_seed42_best.pth",
    "t1_cfgA_mobilenetv2_seed123_best.pth",
    "t1_cfgA_mobilenetv2_seed2026_best.pth",
    "t1_cfgB_mobilenetv2_seed42_best.pth",
    "t1_cfgB_mobilenetv2_seed123_best.pth",
    "t1_cfgB_mobilenetv2_seed2026_best.pth",
    "t1_cfgC_mobilenetv2_seed42_best.pth",
    "t1_cfgC_mobilenetv2_seed123_best.pth",
    "t1_cfgC_mobilenetv2_seed2026_best.pth",
    # Main 3-Model x 3-Seed Runs (9 runs)
    "mobilenetv2_seed42_best.pth",
    "mobilenetv2_seed123_best.pth",
    "mobilenetv2_seed2026_best.pth",
    "cbam_mobilenetv2_seed42_best.pth",
    "cbam_mobilenetv2_seed123_best.pth",
    "cbam_mobilenetv2_seed2026_best.pth",
    "ca_ms_mobilenetv2_seed42_best.pth",
    "ca_ms_mobilenetv2_seed123_best.pth",
    "ca_ms_mobilenetv2_seed2026_best.pth",
    # Table 3 Architectural Ablation (4 seed-42 runs; Row 1 & Row 6 are m1_s42 & m3_s42)
    "t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_stage7_ca_ms_mobilenetv2_seed42_best.pth",
    "t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth",
)

MAIN_MODEL_KEYS: tuple[str, ...] = (
    "mobilenetv2",
    "cbam_mobilenetv2",
    "ca_ms_mobilenetv2",
)

TABLE1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "config_id": "A",
        "config": "Config A: NEU Raw (Gray 3ch)",
        "tag": "t1_cfgA",
        "train_manifest": "train_neu_raw.csv",
    },
    {
        "config_id": "B",
        "config": "Config B: NEU + Reflect-101 Aug (Gray 3ch)",
        "tag": "t1_cfgB",
        "train_manifest": "train_neu_aug.csv",
    },
    {
        "config_id": "C",
        "config": "Config C: NEU + Severstal + X-SDD + Aug (Gray 3ch)",
        "tag": "t1_cfgC",
        "train_manifest": "train_aug.csv",
    },
    {
        "config_id": "D",
        "config": "Config D: Config C + 3-Ch Fusion (Gray+CLAHE+Sobel)",
        "tag": None,
        "train_manifest": "train_aug.csv",
    },
)

TABLE3_SPECS: tuple[dict[str, Any], ...] = (
    {
        "variant": "MobileNetV2 (Baseline)",
        "short_name": "MobileNetV2",
        "checkpoint": "mobilenetv2_seed42_best.pth",
        "ca_stages": "-",
        "use_multiscale": False,
        "use_ca": False,
    },
    {
        "variant": "+ MS-DW Only (Stage 4-6)",
        "short_name": "+ MS-DW Only",
        "checkpoint": "t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": True,
        "use_ca": False,
    },
    {
        "variant": "+ Coordinate Attention Only (Stage 4-6)",
        "short_name": "+ CA Only",
        "checkpoint": "t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": False,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Stage 7)",
        "short_name": "CA-MS (Stage 7)",
        "checkpoint": "t3_stage7_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[7]",
        "use_multiscale": True,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Stage 2-7)",
        "short_name": "CA-MS (Stage 2-7)",
        "checkpoint": "t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[2, 3, 4, 5, 6, 7]",
        "use_multiscale": True,
        "use_ca": True,
    },
    {
        "variant": "CA-MS-MobileNetV2 (Proposed, Stage 4-6)",
        "short_name": "CA-MS (Stage 4-6)",
        "checkpoint": "ca_ms_mobilenetv2_seed42_best.pth",
        "ca_stages": "[4, 5, 6]",
        "use_multiscale": True,
        "use_ca": True,
    },
)

GRADCAM_SAMPLE_SPECS: tuple[dict[str, str], ...] = (
    {
        "label_name": "scratches",
        "display_label": "Scratches\n(Blur 7px)",
        "rel_path": "data/stress_test/motion_blur_7px/0333_neu_scratches_0169.png",
    },
    {
        "label_name": "crazing",
        "display_label": "Crazing\n(Clean)",
        "rel_path": "data/processed/roi_224/neu_det/crazing/neu_crazing_0299.png",
    },
    {
        "label_name": "pitted_surface",
        "display_label": "Pitted Surface\n(Clean)",
        "rel_path": "data/processed/roi_224/neu_det/pitted_surface/neu_pitted_surface_0012.png",
    },
    {
        "label_name": "patches",
        "display_label": "Patches\n(Blur 7px)",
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


def _table1_ckpt_names(tag: str | None) -> list[str]:
    """Return the 3 checkpoint filenames for a Table 1 configuration."""
    prefix = f"{tag}_" if tag else ""
    return [f"{prefix}mobilenetv2_seed{seed}_best.pth" for seed in SEEDS]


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
            collate_fn=_batch_collate,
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


def _evaluate_progressive_stress(
    checkpoints_dir: Path,
    test_neu_csv: Path,
    device: str,
    batch_size: int = 32,
) -> dict[str, dict[str, Any]]:
    """Run progressive blur (0..15px) and glare (0..0.50) across 3 seeds of Models 1, 2, 3."""
    blur_raw = make_progressive_blur_arrays(test_neu_csv, lengths=PROGRESSIVE_BLUR_LENGTHS)
    glare_raw = make_progressive_glare_arrays(
        test_neu_csv,
        amplitudes=PROGRESSIVE_GLARE_AMPLITUDES,
        sigma=45.0,
        seed=42,
    )

    def _to_3ch_uint8(gray_list: list[np.ndarray]) -> np.ndarray:
        buf = np.empty((len(gray_list), 224, 224, 3), dtype=np.uint8)
        for idx, g in enumerate(gray_list):
            buf[idx] = apply_input_mode(g, input_mode="fusion_3ch")
        return buf

    blur_3ch: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for length in PROGRESSIVE_BLUR_LENGTHS:
        imgs, lbls = blur_raw[length]
        blur_3ch[length] = (_to_3ch_uint8(imgs), np.asarray(lbls, dtype=np.int64))

    glare_3ch: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for amp in PROGRESSIVE_GLARE_AMPLITUDES:
        if amp == 0.0 and 0 in blur_3ch:
            glare_3ch[amp] = blur_3ch[0]
        else:
            imgs, lbls = glare_raw[amp]
            glare_3ch[amp] = (_to_3ch_uint8(imgs), np.asarray(lbls, dtype=np.int64))

    dev_obj = torch.device("cpu") if (device == "cuda" and not torch.cuda.is_available()) else torch.device(device)
    label_indices = list(range(len(CLASS_NAMES)))

    def _eval_3ch_array(
        model: torch.nn.Module,
        arr_u8: np.ndarray,
        labels_np: np.ndarray,
        mean_t: torch.Tensor,
        std_t: torch.Tensor,
    ) -> tuple[float, float]:
        preds_all: list[np.ndarray] = []
        n_total = arr_u8.shape[0]
        with torch.inference_mode():
            for start in range(0, n_total, batch_size):
                chunk = arr_u8[start : start + batch_size]
                t = (
                    torch.from_numpy(chunk)
                    .permute(0, 3, 1, 2)
                    .to(device=dev_obj, dtype=torch.float32)
                    .div_(255.0)
                )
                t = (t - mean_t) / std_t
                logits = model(t)
                preds_all.append(logits.argmax(dim=1).detach().cpu().numpy())
        preds_np = np.concatenate(preds_all, axis=0)
        acc = float(accuracy_score(labels_np, preds_np) * 100.0)
        f1 = float(f1_score(labels_np, preds_np, labels=label_indices, average="macro", zero_division=0) * 100.0)
        return acc, f1

    results: dict[str, dict[str, Any]] = {}
    for model_key in MAIN_MODEL_KEYS:
        blur_seeds: dict[int, list[dict[str, float]]] = {length: [] for length in PROGRESSIVE_BLUR_LENGTHS}
        glare_seeds: dict[float, list[dict[str, float]]] = {amp: [] for amp in PROGRESSIVE_GLARE_AMPLITUDES}

        for seed in SEEDS:
            ckpt_path = checkpoints_dir / f"{model_key}_seed{seed}_best.pth"
            model, ckpt = load_model_from_checkpoint(ckpt_path, device=dev_obj)
            mean_t = torch.tensor([float(x) for x in ckpt["norm_mean"]], dtype=torch.float32, device=dev_obj).view(1, 3, 1, 1)
            std_t = torch.tensor([float(x) for x in ckpt["norm_std"]], dtype=torch.float32, device=dev_obj).view(1, 3, 1, 1)

            for length in PROGRESSIVE_BLUR_LENGTHS:
                arr_u8, labels_np = blur_3ch[length]
                acc, f1 = _eval_3ch_array(model, arr_u8, labels_np, mean_t, std_t)
                blur_seeds[length].append({"seed": seed, "accuracy": acc, "macro_f1": f1})

            for amp in PROGRESSIVE_GLARE_AMPLITUDES:
                if amp == 0.0:
                    glare_seeds[amp].append(dict(blur_seeds[0][-1]))
                else:
                    arr_u8, labels_np = glare_3ch[amp]
                    acc, f1 = _eval_3ch_array(model, arr_u8, labels_np, mean_t, std_t)
                    glare_seeds[amp].append({"seed": seed, "accuracy": acc, "macro_f1": f1})

            del model, ckpt

        blur_summary: dict[int, dict[str, Any]] = {}
        for length in PROGRESSIVE_BLUR_LENGTHS:
            accs = [item["accuracy"] for item in blur_seeds[length]]
            f1s = [item["macro_f1"] for item in blur_seeds[length]]
            am, as_ = _mean_std(accs)
            fm, fs = _mean_std(f1s)
            blur_summary[length] = {
                "acc_mean": round(am, 2),
                "acc_std": round(as_, 2),
                "f1_mean": round(fm, 2),
                "f1_std": round(fs, 2),
                "per_seed": [
                    {"seed": item["seed"], "accuracy": round(item["accuracy"], 2), "macro_f1": round(item["macro_f1"], 2)}
                    for item in blur_seeds[length]
                ],
            }

        glare_summary: dict[float, dict[str, Any]] = {}
        for amp in PROGRESSIVE_GLARE_AMPLITUDES:
            accs = [item["accuracy"] for item in glare_seeds[amp]]
            f1s = [item["macro_f1"] for item in glare_seeds[amp]]
            am, as_ = _mean_std(accs)
            fm, fs = _mean_std(f1s)
            glare_summary[amp] = {
                "acc_mean": round(am, 2),
                "acc_std": round(as_, 2),
                "f1_mean": round(fm, 2),
                "f1_std": round(fs, 2),
                "per_seed": [
                    {"seed": item["seed"], "accuracy": round(item["accuracy"], 2), "macro_f1": round(item["macro_f1"], 2)}
                    for item in glare_seeds[amp]
                ],
            }

        results[model_key] = {"blur": blur_summary, "glare": glare_summary}
    return results


def _export_table1(
    eval_by_name: dict[str, dict[str, Any]],
    manifest_dir: Path,
    tables_dir: Path,
) -> dict[str, Any]:
    """Build and save Table 1: 3-seed Data Enrichment & Preprocessing Ablation (Configs A-D)."""
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    splits_map = (
        ("val", "val"),
        ("test_neu_clean", "neu_clean"),
        ("test_enriched", "enriched"),
        ("test_blur_7px", "blur_7px"),
        ("test_blur_11px", "blur_11px"),
        ("test_blur", "blur"),
        ("test_glare", "glare"),
    )

    for spec in TABLE1_SPECS:
        ckpt_names = _table1_ckpt_names(spec["tag"])
        runs = [eval_by_name[name] for name in ckpt_names]
        train_samples = _count_csv_rows(manifest_dir / spec["train_manifest"])

        row: dict[str, Any] = {
            "config_id": spec["config_id"],
            "config": spec["config"],
            "checkpoint_seed42": ckpt_names[0],
            "input_mode": runs[0]["input_mode"],
            "train_samples": int(train_samples),
            "num_seeds": len(runs),
        }

        for split_key, short_key in splits_map:
            agg = aggregate_seed_results(runs, split_name=split_key)
            row[f"{short_key}_acc_mean"] = round(float(agg["accuracy_mean"]), 2)
            row[f"{short_key}_acc_std"] = round(float(agg["accuracy_std"]), 2)
            row[f"{short_key}_f1_mean"] = round(float(agg["macro_f1_mean"]), 2)
            row[f"{short_key}_f1_std"] = round(float(agg["macro_f1_std"]), 2)

        csv_rows.append(row)
        per_seed = [
            {
                "seed": int(r["seed"]),
                "checkpoint": ckpt_names[idx],
                "best_epoch": int(r["best_epoch"]),
                **{
                    f"{short_key}_acc": round(float(r["splits"][split_key]["accuracy"]), 2)
                    for split_key, short_key in splits_map
                },
                **{
                    f"{short_key}_f1": round(float(r["splits"][split_key]["macro_f1"]), 2)
                    for split_key, short_key in splits_map
                },
            }
            for idx, r in enumerate(runs)
        ]
        json_rows.append({**row, "checkpoints": ckpt_names, "per_seed": per_seed})

        md_rows.append(
            [
                row["config"],
                row["input_mode"],
                f"{row['train_samples']:,}",
                _fmt_mean_std(row["val_f1_mean"], row["val_f1_std"]),
                _fmt_mean_std(row["neu_clean_acc_mean"], row["neu_clean_acc_std"]),
                _fmt_mean_std(row["neu_clean_f1_mean"], row["neu_clean_f1_std"]),
                _fmt_mean_std(row["enriched_acc_mean"], row["enriched_acc_std"]),
                _fmt_mean_std(row["enriched_f1_mean"], row["enriched_f1_std"]),
                _fmt_mean_std(row["blur_f1_mean"], row["blur_f1_std"]),
                _fmt_mean_std(row["glare_f1_mean"], row["glare_f1_std"]),
            ]
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table1_data_ablation.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table1_data_ablation.json",
        {
            "table": "Table 1: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, 3 Seeds)",
            "seeds": list(SEEDS),
            "evaluation_note": (
                "Each checkpoint is evaluated using its exact checkpoint input_mode and train-only norm_mean/norm_std."
            ),
            "rows": json_rows,
        },
    )
    md_text = (
        "# Table 1: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, Mean +/- Std over Seeds 42, 123, 2026)\n\n"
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
    return {"csv_rows": csv_rows, "json_rows": json_rows}


def _export_table2(
    eval_by_name: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> dict[str, Any]:
    """Build and save Table 2: Main 3-Model x 3-Seed Comparison across all 5 evaluation splits."""
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_rows_perf: list[list[str]] = []
    md_rows_splits: list[list[str]] = []

    eval_splits = (
        ("val", "val"),
        ("test_neu_clean", "neu_clean"),
        ("test_enriched", "enriched"),
        ("test_blur", "blur"),
        ("test_glare", "glare"),
    )

    for model_key in MAIN_MODEL_KEYS:
        runs = [eval_by_name[f"{model_key}_seed{s}_best.pth"] for s in SEEDS]
        aggs = {sp: aggregate_seed_results(runs, split_name=sp) for sp, _ in eval_splits}

        gpu_lat_mean, gpu_lat_std = _mean_std([float(r["gpu_latency_ms"]) for r in runs])
        cpu_lat_mean, cpu_lat_std = _mean_std([float(r["cpu_latency_ms"]) for r in runs])
        gpu_fps_mean, gpu_fps_std = _mean_std([float(r["gpu_fps"]) for r in runs])
        cpu_fps_mean, cpu_fps_std = _mean_std([float(r["cpu_fps"]) for r in runs])

        ref_agg = aggs["test_neu_clean"]
        row: dict[str, Any] = {
            "model": MODEL_DISPLAY_NAMES[model_key],
            "model_key": model_key,
            "num_seeds": int(ref_agg["num_seeds"]),
            "params_m": round(float(ref_agg["params_m"]), 4),
            "flops_g": round(float(ref_agg["flops_g"]), 4),
            "file_size_mb": round(float(ref_agg["file_size_mb"]), 2),
            "gpu_latency_ms": round(gpu_lat_mean, 3),
            "gpu_latency_std_ms": round(gpu_lat_std, 3),
            "gpu_fps": round(gpu_fps_mean, 1),
            "gpu_fps_std": round(gpu_fps_std, 1),
            "cpu_latency_ms": round(cpu_lat_mean, 3),
            "cpu_latency_std_ms": round(cpu_lat_std, 3),
            "cpu_fps": round(cpu_fps_mean, 1),
            "cpu_fps_std": round(cpu_fps_std, 1),
        }
        for split_key, short_key in eval_splits:
            agg = aggs[split_key]
            row[f"{short_key}_acc_mean"] = round(float(agg["accuracy_mean"]), 2)
            row[f"{short_key}_acc_std"] = round(float(agg["accuracy_std"]), 2)
            row[f"{short_key}_f1_mean"] = round(float(agg["macro_f1_mean"]), 2)
            row[f"{short_key}_f1_std"] = round(float(agg["macro_f1_std"]), 2)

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
                "gpu_latency_ms": round(float(r["gpu_latency_ms"]), 3),
                "gpu_fps": round(float(r["gpu_fps"]), 1),
                "cpu_latency_ms": round(float(r["cpu_latency_ms"]), 3),
                "cpu_fps": round(float(r["cpu_fps"]), 1),
                **{
                    f"{short_key}_acc": round(float(r["splits"][split_key]["accuracy"]), 2)
                    for split_key, short_key in eval_splits
                },
                **{
                    f"{short_key}_f1": round(float(r["splits"][split_key]["macro_f1"]), 2)
                    for split_key, short_key in eval_splits
                },
            }
            for r in runs
        ]

        json_rows.append({**row, "per_seed": per_seed, "per_class_f1": per_class_f1})

        md_rows_perf.append(
            [
                row["model"],
                f"{row['params_m']:.3f}",
                f"{row['flops_g']:.3f}",
                f"{row['file_size_mb']:.2f}",
                f"{row['gpu_latency_ms']:.2f} ({row['gpu_fps']:.1f})",
                f"{row['cpu_latency_ms']:.2f} ({row['cpu_fps']:.1f})",
                _fmt_mean_std(row["val_f1_mean"], row["val_f1_std"]),
                _fmt_mean_std(row["neu_clean_f1_mean"], row["neu_clean_f1_std"]),
                _fmt_mean_std(row["enriched_f1_mean"], row["enriched_f1_std"]),
                _fmt_mean_std(row["blur_f1_mean"], row["blur_f1_std"]),
                _fmt_mean_std(row["glare_f1_mean"], row["glare_f1_std"]),
            ]
        )

        md_rows_splits.append(
            [
                row["model"],
                _fmt_mean_std(row["val_acc_mean"], row["val_acc_std"]),
                _fmt_mean_std(row["val_f1_mean"], row["val_f1_std"]),
                _fmt_mean_std(row["neu_clean_acc_mean"], row["neu_clean_acc_std"]),
                _fmt_mean_std(row["neu_clean_f1_mean"], row["neu_clean_f1_std"]),
                _fmt_mean_std(row["enriched_acc_mean"], row["enriched_acc_std"]),
                _fmt_mean_std(row["enriched_f1_mean"], row["enriched_f1_std"]),
                _fmt_mean_std(row["blur_acc_mean"], row["blur_acc_std"]),
                _fmt_mean_std(row["blur_f1_mean"], row["blur_f1_std"]),
                _fmt_mean_std(row["glare_acc_mean"], row["glare_acc_std"]),
                _fmt_mean_std(row["glare_f1_mean"], row["glare_f1_std"]),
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
                "GPU ms (FPS)",
                "CPU ms (FPS)",
                "Val F1 (%)",
                "NEU_Clean F1 (%)",
                "Enriched F1 (%)",
                "Blur F1 (%)",
                "Glare F1 (%)",
            ],
            align=[":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows=md_rows_perf,
        )
        + "\n\n## Accuracy and Macro-F1 Across All 5 Evaluation Splits (% Mean +/- Std)\n\n"
        + _build_markdown_table(
            headers=[
                "Model",
                "Val Acc",
                "Val F1",
                "NEU_Clean Acc",
                "NEU_Clean F1",
                "Enriched Acc",
                "Enriched F1",
                "Blur Acc",
                "Blur F1",
                "Glare Acc",
                "Glare F1",
            ],
            align=[":---"] + ["---:"] * 10,
            rows=md_rows_splits,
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
            "short_name": spec["short_name"],
            "checkpoint": ckpt_name,
            "ca_stages": spec["ca_stages"],
            "use_multiscale": bool(spec["use_multiscale"]),
            "use_ca": bool(spec["use_ca"]),
            "params_m": round(float(res["params_m"]), 4),
            "flops_g": round(float(res["flops_g"]), 4),
            "file_size_mb": round(float(res["file_size_mb"]), 2),
            "gpu_latency_ms": round(float(res["gpu_latency_ms"]), 3),
            "gpu_fps": round(float(res["gpu_fps"]), 1),
            "cpu_latency_ms": round(float(res["cpu_latency_ms"]), 3),
            "cpu_fps": round(float(res["cpu_fps"]), 1),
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
                f"{row['val_f1']:.2f}",
                f"{row['neu_clean_acc']:.2f}",
                f"{row['neu_clean_f1']:.2f}",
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
                "Val F1 (%)",
                "NEU_Clean Acc (%)",
                "NEU_Clean F1 (%)",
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
    progressive_stress: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> list[dict[str, Any]]:
    """Build and save Table 4: Fixed Stress & Progressive Blur/Glare Degradation across 3 seeds."""
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_rows_fixed: list[list[str]] = []
    md_rows_prog_blur: list[list[str]] = []
    md_rows_prog_glare: list[list[str]] = []

    stress_splits = ("test_neu_clean", "test_blur_7px", "test_blur_11px", "test_blur", "test_glare")

    for model_key in MAIN_MODEL_KEYS:
        runs = [eval_by_name[f"{model_key}_seed{s}_best.pth"] for s in SEEDS]
        aggs = {sp: aggregate_seed_results(runs, split_name=sp) for sp in stress_splits}
        prog = progressive_stress[model_key]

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

        for length in PROGRESSIVE_BLUR_LENGTHS:
            b_entry = prog["blur"][length]
            row[f"prog_blur_{length}px_acc_mean"] = b_entry["acc_mean"]
            row[f"prog_blur_{length}px_acc_std"] = b_entry["acc_std"]
            row[f"prog_blur_{length}px_f1_mean"] = b_entry["f1_mean"]
            row[f"prog_blur_{length}px_f1_std"] = b_entry["f1_std"]

        for amp in PROGRESSIVE_GLARE_AMPLITUDES:
            amp_tag = f"{amp:.2f}".replace(".", "p")
            g_entry = prog["glare"][amp]
            row[f"prog_glare_{amp_tag}_acc_mean"] = g_entry["acc_mean"]
            row[f"prog_glare_{amp_tag}_acc_std"] = g_entry["acc_std"]
            row[f"prog_glare_{amp_tag}_f1_mean"] = g_entry["f1_mean"]
            row[f"prog_glare_{amp_tag}_f1_std"] = g_entry["f1_std"]

        csv_rows.append(row)
        json_rows.append(
            {
                **row,
                "progressive_blur": {f"{k}px": v for k, v in prog["blur"].items()},
                "progressive_glare": {f"{k:.2f}": v for k, v in prog["glare"].items()},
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

        md_rows_fixed.append(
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

        md_rows_prog_blur.append(
            [row["model"]]
            + [
                _fmt_mean_std(prog["blur"][length]["f1_mean"], prog["blur"][length]["f1_std"])
                for length in PROGRESSIVE_BLUR_LENGTHS
            ]
        )
        md_rows_prog_glare.append(
            [row["model"]]
            + [
                _fmt_mean_std(prog["glare"][amp]["f1_mean"], prog["glare"][amp]["f1_std"])
                for amp in PROGRESSIVE_GLARE_AMPLITUDES
            ]
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table4_stress_test.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table4_stress_test.json",
        {
            "table": "Table 4: Conveyor Stress Test & Progressive Degradation (Mean +/- Std across Seeds 42, 123, 2026)",
            "seeds": list(SEEDS),
            "progressive_blur_lengths": list(PROGRESSIVE_BLUR_LENGTHS),
            "progressive_glare_amplitudes": list(PROGRESSIVE_GLARE_AMPLITUDES),
            "note": (
                "Delta_Blur and Delta_Glare report percentage-point change (pp) and relative change (%) "
                "relative to test_neu_clean. Progressive curves generated via stress_generator.py."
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
            rows=md_rows_fixed,
        )
        + "\n\n## Progressive Motion Blur Degradation (Macro-F1 % Mean +/- Std)\n\n"
        + _build_markdown_table(
            headers=["Model"] + [f"Length {length}px" for length in PROGRESSIVE_BLUR_LENGTHS],
            align=[":---"] + ["---:"] * len(PROGRESSIVE_BLUR_LENGTHS),
            rows=md_rows_prog_blur,
        )
        + "\n\n## Progressive Specular Glare Degradation (Macro-F1 % Mean +/- Std)\n\n"
        + _build_markdown_table(
            headers=["Model"] + [f"Amplitude {amp:.2f}" for amp in PROGRESSIVE_GLARE_AMPLITUDES],
            align=[":---"] + ["---:"] * len(PROGRESSIVE_GLARE_AMPLITUDES),
            rows=md_rows_prog_glare,
        )
    )
    _write_md(tables_dir / "table4_stress_test.md", md_text)
    return csv_rows


def _export_table5(
    eval_by_name: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> dict[str, Any]:
    """Build and save Table 5: Per-Class Precision/Recall/F1/Support across Clean, Enriched, and Blur."""
    split_specs = (
        ("test_neu_clean", "Test_NEU_Clean"),
        ("test_enriched", "Test_Enriched"),
        ("test_blur", "Test_Blur"),
    )
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    md_sections: list[str] = [
        "# Table 5: Per-Class Precision, Recall, F1-Score, and Support (Mean +/- Std over Seeds 42, 123, 2026)"
    ]

    nested_summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model_key in MAIN_MODEL_KEYS:
        nested_summary[model_key] = {}
        for sp_key, _ in split_specs:
            nested_summary[model_key][sp_key] = {}

    for sp_key, sp_label in split_specs:
        md_rows: list[list[str]] = []
        for model_key in MAIN_MODEL_KEYS:
            runs = [eval_by_name[f"{model_key}_seed{s}_best.pth"] for s in SEEDS]
            cm0 = np.asarray(runs[0]["splits"][sp_key]["confusion_matrix"], dtype=np.int64)
            supports = cm0.sum(axis=1).tolist()

            for c_idx, cname in enumerate(CLASS_NAMES):
                precs = [float(r["splits"][sp_key]["per_class_precision"][cname]) for r in runs]
                recs = [float(r["splits"][sp_key]["per_class_recall"][cname]) for r in runs]
                f1s = [float(r["splits"][sp_key]["per_class_f1"][cname]) for r in runs]

                pm, ps = _mean_std(precs)
                rm, rs = _mean_std(recs)
                fm, fs = _mean_std(f1s)
                supp = int(supports[c_idx])

                row = {
                    "model": MODEL_DISPLAY_NAMES[model_key],
                    "model_key": model_key,
                    "split": sp_key,
                    "split_label": sp_label,
                    "class_name": cname,
                    "class_display": cname.replace("_", " ").replace("-", " ").title(),
                    "support": supp,
                    "precision_mean": round(pm, 2),
                    "precision_std": round(ps, 2),
                    "recall_mean": round(rm, 2),
                    "recall_std": round(rs, 2),
                    "f1_mean": round(fm, 2),
                    "f1_std": round(fs, 2),
                }
                csv_rows.append(row)
                json_rows.append(
                    {
                        **row,
                        "per_seed": [
                            {
                                "seed": int(r["seed"]),
                                "precision": round(float(r["splits"][sp_key]["per_class_precision"][cname]), 2),
                                "recall": round(float(r["splits"][sp_key]["per_class_recall"][cname]), 2),
                                "f1": round(float(r["splits"][sp_key]["per_class_f1"][cname]), 2),
                            }
                            for r in runs
                        ],
                    }
                )
                nested_summary[model_key][sp_key][cname] = {
                    "precision_mean": row["precision_mean"],
                    "precision_std": row["precision_std"],
                    "recall_mean": row["recall_mean"],
                    "recall_std": row["recall_std"],
                    "mean": row["f1_mean"],
                    "std": row["f1_std"],
                    "support": supp,
                }
                md_rows.append(
                    [
                        row["model"],
                        row["class_display"],
                        f"{supp}",
                        _fmt_mean_std(row["precision_mean"], row["precision_std"]),
                        _fmt_mean_std(row["recall_mean"], row["recall_std"]),
                        _fmt_mean_std(row["f1_mean"], row["f1_std"]),
                    ]
                )

        md_sections.append(
            f"\n## {sp_label}\n\n"
            + _build_markdown_table(
                headers=["Model", "Defect Class", "Support", "Precision (%)", "Recall (%)", "F1-Score (%)"],
                align=[":---", ":---", "---:", "---:", "---:", "---:"],
                rows=md_rows,
            )
        )

    fieldnames = list(csv_rows[0].keys())
    _write_csv(tables_dir / "table5_per_class_metrics.csv", csv_rows, fieldnames)
    _write_json(
        tables_dir / "table5_per_class_metrics.json",
        {
            "table": "Table 5: Per-Class Precision, Recall, F1-Score, and Support (3-Seed Mean +/- Std)",
            "seeds": list(SEEDS),
            "splits": [s[0] for s in split_specs],
            "classes": list(CLASS_NAMES),
            "rows": json_rows,
        },
    )
    _write_md(tables_dir / "table5_per_class_metrics.md", "\n".join(md_sections))
    return nested_summary


def _compute_roc_pr_data(eval_by_name: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute real Macro-Averaged OvR ROC and Precision-Recall curves across 3-seed pooled tests."""
    test_splits = ("test_neu_clean", "test_enriched", "test_blur", "test_glare")
    n_classes = len(CLASS_NAMES)
    fpr_grid = np.linspace(0.0, 1.0, 400)
    rec_grid = np.linspace(0.0, 1.0, 400)
    out: dict[str, dict[str, Any]] = {}

    for model_key in MAIN_MODEL_KEYS:
        logits_parts: list[np.ndarray] = []
        label_parts: list[np.ndarray] = []
        for seed in SEEDS:
            splits = eval_by_name[f"{model_key}_seed{seed}_best.pth"]["splits"]
            for sp in test_splits:
                logits_parts.append(np.asarray(splits[sp]["logits"], dtype=np.float64))
                label_parts.append(np.asarray(splits[sp]["labels"], dtype=np.int64))

        logits_all = np.concatenate(logits_parts, axis=0)
        labels_all = np.concatenate(label_parts, axis=0)

        shifted = logits_all - np.max(logits_all, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        y_onehot = np.eye(n_classes, dtype=np.int64)[labels_all]

        tprs_interp: list[np.ndarray] = []
        precs_interp: list[np.ndarray] = []
        for cls_idx in range(n_classes):
            y_true_c = y_onehot[:, cls_idx]
            y_score_c = probs[:, cls_idx]

            fpr_c, tpr_c, _ = roc_curve(y_true_c, y_score_c)
            tpr_i = np.interp(fpr_grid, fpr_c, tpr_c)
            tpr_i[0] = 0.0
            tprs_interp.append(tpr_i)

            prec_c, rec_c, _ = precision_recall_curve(y_true_c, y_score_c)
            # Flip so recall is monotonically ascending for interpolation.
            prec_i = np.interp(rec_grid, rec_c[::-1], prec_c[::-1])
            precs_interp.append(prec_i)

        mean_tpr = np.mean(np.stack(tprs_interp, axis=0), axis=0)
        mean_tpr[-1] = 1.0
        mean_prec = np.mean(np.stack(precs_interp, axis=0), axis=0)

        macro_roc_auc = float(roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr"))
        macro_pr_auc = float(average_precision_score(y_onehot, probs, average="macro"))

        out[MODEL_SHORT_NAMES[model_key]] = {
            "fpr": fpr_grid,
            "tpr": mean_tpr,
            "roc_auc": macro_roc_auc,
            "recall": rec_grid,
            "precision": mean_prec,
            "pr_auc": macro_pr_auc,
        }
    return out


def _build_dataset_counts(manifest_dir: Path, stress_dir: Path) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Read exact source-by-class and source-by-split counts from locked CSV manifests."""
    lock_path = manifest_dir / "MANIFEST_LOCK.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        raw_src = lock["raw_source_counts"]
    else:
        raw_src = {"neu_det": {}, "severstal": {}, "xsdd": {}}

    train_aug_df = pd.read_csv(manifest_dir / "train_aug.csv")
    aug_counter = Counter(train_aug_df["class_name"].astype(str).tolist())
    class_source_counts = {
        "neu_det": {c: int(raw_src["neu_det"].get(c, 0)) for c in CLASS_NAMES},
        "severstal": {c: int(raw_src["severstal"].get(c, 0)) for c in CLASS_NAMES},
        "xsdd": {c: int(raw_src["xsdd"].get(c, 0)) for c in CLASS_NAMES},
        "train_aug": {c: int(aug_counter.get(c, 0)) for c in CLASS_NAMES},
    }

    split_specs = (
        ("Train Aug (Reflect-101)", manifest_dir / "train_aug.csv"),
        ("Train Raw", manifest_dir / "train_raw.csv"),
        ("Test Blur (7px+11px)", stress_dir / "test_blur.csv"),
        ("Test Glare (Amp 0.35)", stress_dir / "test_glare.csv"),
        ("Test NEU Clean", manifest_dir / "test_neu_clean.csv"),
        ("Validation", manifest_dir / "val.csv"),
        ("Test Enriched", manifest_dir / "test_enriched.csv"),
    )
    split_source_counts: dict[str, dict[str, int]] = {}
    for label, csv_path in split_specs:
        df = pd.read_csv(csv_path)
        src_counts = Counter(df["source"].astype(str).tolist())
        split_source_counts[label] = {
            "neu_det": int(src_counts.get("neu_det", 0)),
            "severstal": int(src_counts.get("severstal", 0)),
            "xsdd": int(src_counts.get("xsdd", 0)),
        }
    return class_source_counts, split_source_counts


def _generate_all_12_figures(
    eval_by_name: dict[str, dict[str, Any]],
    table1_summary: dict[str, Any],
    table2_summary: dict[str, Any],
    table3_rows: list[dict[str, Any]],
    table4_rows: list[dict[str, Any]],
    table5_nested: dict[str, dict[str, dict[str, dict[str, float]]]],
    progressive_stress: dict[str, dict[str, Any]],
    checkpoints_dir: Path,
    manifest_dir: Path,
    stress_dir: Path,
    figures_dir: Path,
    device: str,
) -> tuple[list[tuple[Path, Path]], dict[str, Any]]:
    """Render all 12 IEEE publication figures at 600-DPI PNG + vector PDF."""
    pdf_dir = figures_dir / "ieee_pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[Path, Path]] = []

    def _paths(stem: str) -> tuple[Path, Path]:
        return figures_dir / f"{stem}.png", pdf_dir / f"{stem}.pdf"

    # Fig 01: Architecture Overview
    m3_ref = eval_by_name["ca_ms_mobilenetv2_seed42_best.pth"]
    p01, pdf01 = _paths("fig01_architecture_overview")
    plot_architecture_overview(
        save_path=p01,
        pdf_path=pdf01,
        params_m=float(m3_ref["params_m"]),
        flops_g=float(m3_ref["flops_g"]),
        dpi=600,
    )
    outputs.append((p01, pdf01))

    # Fig 02: Preprocessing Fusion Grid
    test_neu_df = pd.read_csv(manifest_dir / "test_neu_clean.csv")
    fig02_samples: list[dict[str, Any]] = []
    for cls_name in ("scratches", "crazing", "pitted_surface"):
        cls_sub = test_neu_df[test_neu_df["class_name"] == cls_name]
        pick_row = cls_sub.iloc[min(5, len(cls_sub) - 1)]
        gray = load_grayscale_image(PROJECT_ROOT / str(pick_row["filepath"]), target_size=224)
        fig02_samples.append({"image": gray, "class_name": cls_name})
    p02, pdf02 = _paths("fig02_preprocessing_fusion_grid")
    plot_preprocessing_grid(
        samples=fig02_samples,
        save_path=p02,
        pdf_path=pdf02,
        angle=30.0,
        dpi=600,
    )
    outputs.append((p02, pdf02))

    # Fig 03: Dataset Distribution & Enrichment
    class_src, split_src = _build_dataset_counts(manifest_dir, stress_dir)
    p03, pdf03 = _paths("fig03_dataset_distribution_enrichment")
    plot_dataset_distribution_enrichment(
        class_source_counts=class_src,
        split_source_counts=split_src,
        save_path=p03,
        pdf_path=pdf03,
        class_names=CLASS_NAMES,
        dpi=600,
    )
    outputs.append((p03, pdf03))

    # Fig 04: Training Dynamics (80 epochs, 3 seeds)
    histories_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_key in MAIN_MODEL_KEYS:
        runs = [
            json.loads((checkpoints_dir / f"{model_key}_seed{seed}_history.json").read_text(encoding="utf-8"))
            for seed in SEEDS
        ]
        histories_by_model[MODEL_SHORT_NAMES[model_key]] = runs
    p04, pdf04 = _paths("fig04_training_dynamics_80ep")
    plot_learning_curves(
        histories_by_model,
        save_path=p04,
        pdf_path=pdf04,
        title="80-Epoch Training and Validation Convergence Across 3 Seeds (Mean +/- Std)",
        dpi=600,
    )
    outputs.append((p04, pdf04))

    # Fig 05: Data Ablation Progression (Configs A-D)
    p05, pdf05 = _paths("fig05_data_ablation_progression")
    plot_data_ablation_progression(
        table1_rows=table1_summary["csv_rows"],
        save_path=p05,
        pdf_path=pdf05,
        dpi=600,
    )
    outputs.append((p05, pdf05))

    # Fig 06: Normalized Confusion Matrices (3 Models, 3-seed pooled)
    test_splits = ("test_neu_clean", "test_enriched", "test_blur", "test_glare")
    cms_by_model: list[tuple[str, np.ndarray]] = []
    for model_key in MAIN_MODEL_KEYS:
        cm_sum = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
        for seed in SEEDS:
            splits = eval_by_name[f"{model_key}_seed{seed}_best.pth"]["splits"]
            for sp in test_splits:
                cm_sum += np.asarray(splits[sp]["confusion_matrix"], dtype=np.int64)
        cms_by_model.append((MODEL_SHORT_NAMES[model_key], cm_sum))
    p06, pdf06 = _paths("fig06_confusion_matrices_comparison")
    plot_confusion_matrices_triple(
        cms_by_model=cms_by_model,
        save_path=p06,
        pdf_path=pdf06,
        class_names=CLASS_NAMES,
        title="Normalized Confusion Matrix Comparison (3-Seed Pooled Tests, N=4,950)",
        dpi=600,
    )
    outputs.append((p06, pdf06))

    # Fig 07: ROC & PR Curves
    roc_pr_data = _compute_roc_pr_data(eval_by_name)
    p07, pdf07 = _paths("fig07_roc_pr_curves")
    plot_roc_pr_curves(
        curves_by_model=roc_pr_data,
        save_path=p07,
        pdf_path=pdf07,
        dpi=600,
    )
    outputs.append((p07, pdf07))

    # Fig 08: Per-Class F1 Radar + Grouped Bar
    radar_scores = {
        MODEL_SHORT_NAMES[k]: {
            c: float(table5_nested[k]["test_blur"][c]["mean"]) for c in CLASS_NAMES
        }
        for k in MAIN_MODEL_KEYS
    }
    bar_scores = {
        MODEL_SHORT_NAMES[k]: {
            c: {
                "mean": float(table5_nested[k]["test_enriched"][c]["mean"]),
                "std": float(table5_nested[k]["test_enriched"][c]["std"]),
            }
            for c in CLASS_NAMES
        }
        for k in MAIN_MODEL_KEYS
    }
    p08, pdf08 = _paths("fig08_per_class_f1_radar_bar")
    plot_per_class_f1_radar_bar(
        radar_scores=radar_scores,
        bar_scores=bar_scores,
        save_path=p08,
        pdf_path=pdf08,
        class_names=CLASS_NAMES,
        dpi=600,
    )
    outputs.append((p08, pdf08))

    # Fig 09: Progressive Stress Degradation
    blur_curve_data = {
        MODEL_SHORT_NAMES[k]: {
            length: [item["macro_f1"] for item in progressive_stress[k]["blur"][length]["per_seed"]]
            for length in PROGRESSIVE_BLUR_LENGTHS
        }
        for k in MAIN_MODEL_KEYS
    }
    glare_curve_data = {
        MODEL_SHORT_NAMES[k]: {
            amp: [item["macro_f1"] for item in progressive_stress[k]["glare"][amp]["per_seed"]]
            for amp in PROGRESSIVE_GLARE_AMPLITUDES
        }
        for k in MAIN_MODEL_KEYS
    }
    p09, pdf09 = _paths("fig09_progressive_stress_degradation")
    plot_progressive_degradation(
        blur_results=blur_curve_data,
        glare_results=glare_curve_data,
        save_path=p09,
        pdf_path=pdf09,
        metric_label="Macro-F1 (%)",
        title="Progressive Conveyor Motion Blur and Specular Glare Degradation (3-Seed Mean +/- Std)",
        dpi=600,
    )
    outputs.append((p09, pdf09))

    # Fig 10: Grad-CAM + Stage-5 CA Directional Profiles
    models_s42: dict[str, torch.nn.Module] = {}
    ckpts_s42: dict[str, dict[str, Any]] = {}
    for k in MAIN_MODEL_KEYS:
        m, ck = load_model_from_checkpoint(checkpoints_dir / f"{k}_seed42_best.pth", device=device)
        models_s42[k] = m
        ckpts_s42[k] = ck

    norm_mean = [float(x) for x in ckpts_s42["ca_ms_mobilenetv2"]["norm_mean"]]
    norm_std = [float(x) for x in ckpts_s42["ca_ms_mobilenetv2"]["norm_std"]]
    mean_t = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)

    fig10_samples: list[dict[str, Any]] = []
    ca_profiles: list[dict[str, Any]] = []
    for spec in GRADCAM_SAMPLE_SPECS:
        gray = load_grayscale_image(PROJECT_ROOT / spec["rel_path"], target_size=224)
        img_3ch = apply_input_mode(gray, input_mode="fusion_3ch")
        tensor = torch.from_numpy(img_3ch).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        tensor = (tensor - mean_t) / std_t
        fig10_samples.append(
            {
                "gray": gray,
                "tensor": tensor,
                "label_idx": CLASS_NAMES.index(spec["label_name"]),
                "label_name": spec["label_name"],
                "display_label": spec["display_label"],
            }
        )
        prof = extract_ca_directional_profiles(models_s42["ca_ms_mobilenetv2"], tensor, stage_idx=5)
        ca_profiles.append(prof)

    p10, pdf10 = _paths("fig10_gradcam_ca_directional_profiles")
    plot_gradcam_and_ca_profiles(
        samples=fig10_samples,
        models=models_s42,
        ca_profiles=ca_profiles,
        save_path=p10,
        pdf_path=pdf10,
        device=device,
        alpha=0.45,
        model_order=MAIN_MODEL_KEYS,
        class_names=CLASS_NAMES,
        dpi=600,
    )
    outputs.append((p10, pdf10))
    del models_s42, ckpts_s42

    # Fig 11: 3-Model t-SNE + Real Silhouette & Davies-Bouldin Scores (1280-D Embeddings)
    tsne_payload: list[tuple[str, np.ndarray, np.ndarray, float, float]] = []
    cluster_metrics: dict[str, dict[str, float]] = {}
    for k in MAIN_MODEL_KEYS:
        splits = eval_by_name[f"{k}_seed42_best.pth"]["splits"]
        emb = np.concatenate([splits[sp]["embeddings"] for sp in test_splits], axis=0)
        lbl = np.concatenate([splits[sp]["labels"] for sp in test_splits], axis=0)
        sil = float(silhouette_score(emb, lbl))
        dbi = float(davies_bouldin_score(emb, lbl))
        disp = MODEL_SHORT_NAMES[k]
        tsne_payload.append((disp, emb, lbl, sil, dbi))
        cluster_metrics[k] = {"silhouette_score": round(sil, 4), "davies_bouldin_score": round(dbi, 4)}

    p11, pdf11 = _paths("fig11_tsne_feature_space")
    plot_tsne_three_models(
        embeddings_by_model=tsne_payload,
        save_path=p11,
        pdf_path=pdf11,
        class_names=CLASS_NAMES,
        seed=42,
        perplexity=30.0,
        title="t-SNE Feature Separation and 1280-D Cluster Quality (Seed 42 Combined Tests, N=1,650)",
        dpi=600,
    )
    outputs.append((p11, pdf11))

    # Fig 12: Pareto Efficiency (Latency / Params / Accuracy) + Multi-Condition Stress Bars
    t2_by_key = {r["model_key"]: r for r in table2_summary["csv_rows"]}
    t4_by_key = {r["model_key"]: r for r in table4_rows}
    t3_by_ckpt = {r["checkpoint"]: r for r in table3_rows}

    cbam_s42 = eval_by_name["cbam_mobilenetv2_seed42_best.pth"]
    pareto_records: list[dict[str, Any]] = [
        {
            "name": "MobileNetV2 (Baseline)",
            "short_name": "M1: MobileNetV2",
            "gpu_latency_ms": float(t3_by_ckpt["mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#0072B2",
            "marker": "o",
            "offset": (10, 14),
            "ha": "left",
            "va": "bottom",
        },
        {
            "name": "+ MS-DW Only",
            "short_name": "+ MS-DW Only",
            "gpu_latency_ms": float(t3_by_ckpt["t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["t3_ms_only_ca_ms_mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#475569",
            "marker": "D",
            "offset": (12, 2),
            "ha": "left",
            "va": "center",
        },
        {
            "name": "+ CA Only",
            "short_name": "+ CA Only",
            "gpu_latency_ms": float(t3_by_ckpt["t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["t3_ca_only_ca_ms_mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#009E73",
            "marker": "P",
            "offset": (-10, 6),
            "ha": "right",
            "va": "bottom",
        },
        {
            "name": "CA-MS (Stage 7)",
            "short_name": "CA-MS (Stage 7)",
            "gpu_latency_ms": float(t3_by_ckpt["t3_stage7_ca_ms_mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["t3_stage7_ca_ms_mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["t3_stage7_ca_ms_mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#64748B",
            "marker": "v",
            "offset": (10, -14),
            "ha": "left",
            "va": "top",
        },
        {
            "name": "CA-MS (Stage 2-7)",
            "short_name": "CA-MS (Stage 2-7)",
            "gpu_latency_ms": float(t3_by_ckpt["t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["t3_stage2to7_ca_ms_mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#CC79A7",
            "marker": "X",
            "offset": (-10, 8),
            "ha": "right",
            "va": "bottom",
        },
        {
            "name": "CBAM-MobileNetV2",
            "short_name": "M2: CBAM-MobileNetV2",
            "gpu_latency_ms": float(cbam_s42["gpu_latency_ms"]),
            "blur_f1": float(cbam_s42["splits"]["test_blur"]["macro_f1"]),
            "params_m": float(cbam_s42["params_m"]),
            "color": "#D55E00",
            "marker": "s",
            "offset": (12, 10),
            "ha": "left",
            "va": "bottom",
        },
        {
            "name": "CA-MS-MobileNetV2",
            "short_name": "M3: CA-MS Stage 4-6",
            "gpu_latency_ms": float(t3_by_ckpt["ca_ms_mobilenetv2_seed42_best.pth"]["gpu_latency_ms"]),
            "blur_f1": float(t3_by_ckpt["ca_ms_mobilenetv2_seed42_best.pth"]["blur_f1"]),
            "params_m": float(t3_by_ckpt["ca_ms_mobilenetv2_seed42_best.pth"]["params_m"]),
            "color": "#B91C1C",
            "marker": "^",
            "highlight": True,
            "offset": (12, -16),
            "ha": "left",
            "va": "top",
        },
    ]

    stress_records: dict[str, dict[str, dict[str, float]]] = {}
    for k in MAIN_MODEL_KEYS:
        disp = MODEL_SHORT_NAMES[k]
        r2 = t2_by_key[k]
        r4 = t4_by_key[k]
        stress_records[disp] = {
            "Clean NEU": {"mean": float(r4["neu_clean_f1_mean"]), "std": float(r4["neu_clean_f1_std"])},
            "Enriched": {"mean": float(r2["enriched_f1_mean"]), "std": float(r2["enriched_f1_std"])},
            "Blur 7px": {"mean": float(r4["blur_7px_f1_mean"]), "std": float(r4["blur_7px_f1_std"])},
            "Blur 11px": {"mean": float(r4["blur_11px_f1_mean"]), "std": float(r4["blur_11px_f1_std"])},
            "Glare": {"mean": float(r4["glare_f1_mean"]), "std": float(r4["glare_f1_std"])},
        }

    p12, pdf12 = _paths("fig12_pareto_accuracy_latency_params")
    plot_pareto_efficiency_and_stress(
        pareto_records=pareto_records,
        stress_records=stress_records,
        save_path=p12,
        pdf_path=pdf12,
        dpi=600,
    )
    outputs.append((p12, pdf12))

    analytics_meta = {
        "roc_auc_ovr": {k: round(float(v["roc_auc"]), 4) for k, v in roc_pr_data.items()},
        "pr_auc_ovr": {k: round(float(v["pr_auc"]), 4) for k, v in roc_pr_data.items()},
        "cluster_1280d": cluster_metrics,
    }
    return outputs, analytics_meta


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate all 22 80-epoch checkpoints and export Tables 1-5 + 12 IEEE Figures."
    )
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
    parser.add_argument(
        "--remove-legacy-figs",
        action="store_true",
        help="Remove legacy fig1_*.png..fig8_*.png after verifying all 12 new figures succeed.",
    )
    return parser.parse_args()


def main() -> int:
    """Run unified Wave 3 evaluation, export Tables 1-5, and render 12 IEEE 600-DPI PNG/PDF figures."""
    args = parse_args()
    t_start = time.perf_counter()

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    manifest_dir = PROJECT_ROOT / "data" / "processed" / "manifests"
    stress_dir = PROJECT_ROOT / "data" / "stress_test"
    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect input_mode and normalization statistics inside all 22 checkpoints
    ckpts_meta: dict[str, dict[str, Any]] = {}
    for ckpt_name in ALL_CHECKPOINTS:
        ckpt_path = checkpoints_dir / ckpt_name
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpts_meta[ckpt_name] = {
            "input_mode": str(ckpt["input_mode"]),
            "norm_mean": [float(x) for x in ckpt["norm_mean"]],
            "norm_std": [float(x) for x in ckpt["norm_std"]],
        }
        del ckpt

    # 2. Build split DataLoaders once per input_mode via build_dataloaders (+ test_blur_7px / test_blur_11px with _batch_collate)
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

    # 3. Evaluate all 22 checkpoints with exact checkpoint input_mode & train-only norm stats
    keep_tensors_prefixes = ("mobilenetv2_seed", "cbam_mobilenetv2_seed", "ca_ms_mobilenetv2_seed")
    eval_by_name: dict[str, dict[str, Any]] = {}
    audit_summary: dict[str, Any] = {}

    for idx, ckpt_name in enumerate(ALL_CHECKPOINTS, start=1):
        meta = ckpts_meta[ckpt_name]
        loaders = loaders_by_mode[meta["input_mode"]]
        _set_eval_norm_stats(loaders, meta["norm_mean"], meta["norm_std"])

        t0 = time.perf_counter()
        res = evaluate_checkpoint(str(checkpoints_dir / ckpt_name), loaders, device=args.device)
        elapsed_s = time.perf_counter() - t0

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
                    "per_class_precision": {
                        k: round(float(v), 2) for k, v in sp_data["per_class_precision"].items()
                    },
                    "per_class_recall": {k: round(float(v), 2) for k, v in sp_data["per_class_recall"].items()},
                    "confusion_matrix": sp_data["confusion_matrix"].tolist(),
                }
                for sp_name, sp_data in res["splits"].items()
            },
        }

        if not ckpt_name.startswith(keep_tensors_prefixes):
            for sp_data in res["splits"].values():
                for tensor_key in ("logits", "preds", "labels", "embeddings"):
                    sp_data.pop(tensor_key, None)

        eval_by_name[ckpt_name] = res
        sp = audit_summary[ckpt_name]["splits"]
        print(
            f"[{idx:>2}/22] {ckpt_name:<48} "
            f"Val={sp['val']['macro_f1']:.2f}% "
            f"NEU={sp['test_neu_clean']['macro_f1']:.2f}% "
            f"Enr={sp['test_enriched']['macro_f1']:.2f}% "
            f"Blur={sp['test_blur']['macro_f1']:.2f}% "
            f"Glare={sp['test_glare']['macro_f1']:.2f}% ({elapsed_s:.1f}s)",
            flush=True,
        )

    _write_json(tables_dir / "all_checkpoints_eval.json", audit_summary)

    # 4. Run progressive blur (0..15px) & glare (0..0.50) across 3 seeds of Models 1, 2, 3
    t_prog = time.perf_counter()
    progressive_stress = _evaluate_progressive_stress(
        checkpoints_dir=checkpoints_dir,
        test_neu_csv=manifest_dir / "test_neu_clean.csv",
        device=args.device,
        batch_size=args.batch_size,
    )
    print(f"[OK] Progressive stress sweep complete in {time.perf_counter() - t_prog:.2f}s", flush=True)

    # 5. Export Tables 1-5 (.csv, .json, .md)
    table1_summary = _export_table1(eval_by_name, manifest_dir=manifest_dir, tables_dir=tables_dir)
    table2_summary = _export_table2(eval_by_name, tables_dir=tables_dir)
    table3_rows = _export_table3(eval_by_name, tables_dir=tables_dir)
    table4_rows = _export_table4(eval_by_name, progressive_stress=progressive_stress, tables_dir=tables_dir)
    table5_nested = _export_table5(eval_by_name, tables_dir=tables_dir)
    print("[OK] Exported Tables 1-5 (.csv, .json, .md) + all_checkpoints_eval.json", flush=True)

    # 6. Render all 12 IEEE 600-DPI PNG + Vector PDF figures
    fig_pairs, analytics_meta = _generate_all_12_figures(
        eval_by_name=eval_by_name,
        table1_summary=table1_summary,
        table2_summary=table2_summary,
        table3_rows=table3_rows,
        table4_rows=table4_rows,
        table5_nested=table5_nested,
        progressive_stress=progressive_stress,
        checkpoints_dir=checkpoints_dir,
        manifest_dir=manifest_dir,
        stress_dir=stress_dir,
        figures_dir=figures_dir,
        device=args.device,
    )
    for png_p, pdf_p in fig_pairs:
        if not png_p.is_file() or png_p.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty PNG figure: {png_p}")
        if not pdf_p.is_file() or pdf_p.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty PDF figure: {pdf_p}")
        print(
            f"[OK] Saved 600-DPI PNG + PDF: {png_p.name} ({png_p.stat().st_size:,} B) | "
            f"{pdf_p.name} ({pdf_p.stat().st_size:,} B)",
            flush=True,
        )

    print(f"[ANALYTICS] {json.dumps(analytics_meta)}", flush=True)

    if args.remove_legacy_figs:
        removed = 0
        for legacy_path in sorted(figures_dir.glob("fig[1-8]_*.png")):
            legacy_path.unlink()
            removed += 1
        print(f"[CLEAN] Removed {removed} legacy fig1..fig8 PNG files.", flush=True)

    print(f"[DONE] Wave 3 generation complete in {time.perf_counter() - t_start:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
